"""Stack-Large as a module of the SL model that trains (SL protocol §21;
src/experiments/sl/live_encoder.py), on the synthetic world of the embedding tests
with a small encoder in Stack's place. No test needs Stack's weights."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from scipy import sparse
from torch import nn

from src.experiments.sl import embedding
from src.experiments.sl.live_encoder import LiveCells, read_counts
from tests.experiments.sl.test_embedding import CONFIG, world

LIVE = CONFIG | {
    "encoder": {"learning_rate": 1.0e-2},
    "stage_one": CONFIG["stage_one"] | {"max_epochs": 2},
    "stage_two": CONFIG["stage_two"] | {"max_epochs": 2, "steps_per_epoch": 4},
}
ARMS = {"lora": ("lora", 8), "full": ("full", None)}


class CellEncoder(nn.Module):
    """Stack's place in shape: counts (sets, 256, 5) to embeddings (sets, 256, 8). A
    cell's embedding is its own map plus ``set_weight`` times the mean of its set."""

    def __init__(self, set_weight: float = 0.5) -> None:
        super().__init__()
        self.map = nn.Linear(5, 8)
        self.set_weight = set_weight
        self.trained = list(self.parameters())

    def forward(self, counts):
        x = self.map(torch.log1p(counts))
        return x + self.set_weight * x.mean(dim=1, keepdim=True)


def live_world(each: bool = False) -> tuple[embedding.Data, CellEncoder]:
    """The world of the embedding tests with one row of cells for each of its 56
    lines with cells (a line of 300 cells, one of 256, the others of 5 to 12), written
    by the encoder from random counts: the frozen cache of this world. ``each``: a
    row for each cell."""
    data, _, _ = world()
    rng = np.random.default_rng(1)
    cells = (data.offsets[1:] - data.offsets[:-1]).numpy()
    sizes = [300, 256, *cells[2:56].tolist()]
    ends = np.cumsum([0, *sizes]) if each else np.arange(57)
    data.cells = torch.zeros(int(ends[-1]), 8, dtype=torch.float16)
    data.offsets = torch.tensor(np.concatenate([ends, np.full(40, ends[-1])]))
    encoder = CellEncoder()
    data.live = LiveCells(
        counts=[sparse.csr_matrix(rng.poisson(2.0, size=(n, 5)).astype(np.float32))
                for n in sizes],
        names=data.lines[:56],
        centres=0.1 * torch.randn(56, 8, generator=torch.Generator().manual_seed(1)),
        cache=data.cells.clone(),
        each=each,
    )  # fmt: skip
    data.live.refresh(encoder, data, range(56))
    data.live.cache = data.cells.clone()
    return data, encoder


def same(a: dict, b: dict) -> bool:
    return all(torch.equal(a[k], b[k]) for k in a)


def test_a_refreshed_row_is_the_mean_cell_of_the_line_in_the_sets_of_the_cache():
    data, encoder = live_world()
    live = data.live
    own = encoder.map(torch.log1p(torch.tensor(live.counts[0].toarray()))).detach()
    # 300 cells: the first 256 are one set, the rest is read in the last 256
    cells = torch.cat([own[:256] + 0.5 * own[:256].mean(0),
                       own[256:] + 0.5 * own[44:].mean(0)])  # fmt: skip
    expected = cells.mean(0) - live.centres[0]
    assert torch.allclose(data.cells[0].float(), expected, atol=2e-3)
    assert np.allclose(live.cache_cosine(data, range(56)), 1.0)


def test_with_a_row_for_each_cell_the_cells_of_a_line_are_its_mean_row_apart():
    data, encoder = live_world(each=True)
    one, live = live_world()[0], data.live
    one.live.refresh(encoder, one, range(56))  # the rows of the lines, this encoder
    means = one.cells
    first = data.offsets.long()
    for line in (0, 1, 5):
        mine = data.cells[first[line] : first[line + 1]].float()
        assert len(mine) == live.counts[line].shape[0]
        assert torch.allclose(mine.mean(0), means[line].float(), atol=2e-3)
    assert np.allclose(live.cache_cosine(data, range(56)), 1.0)
    encoder = CellEncoder(set_weight=0.0)  # a cell's row is the same in every set
    live.refresh(encoder, data, [5])
    cells, mask = live.cells(
        encoder, torch.tensor([0, 5]), torch.Generator().manual_seed(0)
    )
    assert cells.shape == (2, 256, 8) and cells.requires_grad
    n = live.counts[5].shape[0]
    assert mask.sum(1).tolist() == [256, n]
    # a line smaller than a set: its cells in the stored order, as the cache has them
    own = data.cells[first[5] : first[6]].float()
    assert torch.allclose(cells[1, :n], own, atol=2e-3)


def test_a_training_row_is_one_set_of_the_line_with_gradient():
    data, _ = live_world()
    live, encoder = data.live, CellEncoder(set_weight=0.0)
    lines = torch.tensor([0, 5])
    rows = live.rows(encoder, lines, torch.Generator().manual_seed(0))
    assert rows.shape == (2, 8) and rows.requires_grad
    own = [encoder.map(torch.log1p(torch.tensor(live.counts[i].toarray())))
           for i in (0, 5)]  # fmt: skip
    # a line smaller than a set: the mean over its cells, the copies do not weigh
    assert torch.allclose(rows[1], own[1].mean(0) - live.centres[5], atol=1e-5)
    # a larger line: 256 of its 300 cells, the same ones from the same generator
    assert not torch.allclose(rows[0], own[0].mean(0) - live.centres[0], atol=1e-5)
    again = live.rows(encoder, lines, torch.Generator().manual_seed(0))
    assert torch.equal(rows, again)
    rows.sum().backward()
    assert encoder.map.weight.grad.abs().sum() > 0


def test_the_encoder_trains_in_the_whole_model_phase_alone(monkeypatch):
    data, encoder = live_world()
    torch.manual_seed(0)
    model = embedding.build_model(CONFIG, data)
    model.encoder = encoder
    assert not {id(p) for p in model.backbone()} & {id(p) for p in encoder.trained}
    pairs = embedding.pair_rows(data, LIVE)
    first = copy.deepcopy(encoder.state_dict())
    calls, rows = [], LiveCells.rows
    monkeypatch.setattr(
        LiveCells, "rows", lambda self, *a: calls.append(1) or rows(self, *a)
    )
    generator = torch.Generator().manual_seed(0)
    frozen, _, _ = embedding.fit_pairs(model, data, pairs, LIVE, generator, None)
    # the pair-head phase reads the frozen cache and leaves the encoder
    assert not calls and same(encoder.state_dict(), first)
    assert torch.equal(data.cells, data.live.cache)
    embedding.fit_pairs(model, data, pairs, LIVE, generator, 1.0)
    assert calls and not data.live.active
    assert not same(encoder.state_dict(), first)
    val = sorted(set(data.rows.loc[data.rows["split"] == "val", "line"]))
    other = [i for i in range(56) if i not in val]
    # the validation lines were scored on the encoder's present weights
    scored = data.cells.clone()
    data.live.refresh(encoder, data, val)
    assert torch.equal(data.cells, scored)
    assert not torch.equal(data.cells[val], data.live.cache[val])
    assert torch.equal(data.cells[other], data.live.cache[other])
    # the state of the pair-head phase holds the first encoder
    model.load_state_dict(frozen)
    assert same(encoder.state_dict(), first)


def test_train_checks_the_encoder_and_scores_every_line_on_the_chosen_one():
    data, encoder = live_world()
    torch.manual_seed(0)
    model = embedding.build_model(CONFIG, data)
    model.encoder = encoder
    result = embedding.train(model, data, LIVE)
    record = result["encoder"]
    assert record["pretrained"]["lines"] == 16
    assert record["pretrained"]["least_cosine"] > 0.999
    assert set(record["chosen"]) == set(record["pretrained"])
    scored = data.cells.clone()
    data.live.refresh(encoder, data, range(56))
    assert torch.equal(data.cells, scored)
    # a cache that the pretrained encoder does not give: another input, refused
    data, encoder = live_world()
    model = embedding.build_model(CONFIG, data)
    model.encoder = encoder
    data.live.cache = -data.live.cache
    with pytest.raises(ValueError, match="frozen cache"):
        embedding.live_record(model, data)


@pytest.mark.parametrize("name", ARMS)
def test_each_live_encoder_arm_is_the_base_with_the_encoder_alone(name: str):
    base = embedding.load_config(
        Path("configs/sl/objective_soft_target_full_same_line.yaml")
    )
    arm = embedding.load_config(Path(f"configs/sl/encoder_stack_live_{name}.yaml"))
    assert base["encoder"] is None
    assert (arm["encoder"]["train"], arm["encoder"]["rank"]) == ARMS[name]
    assert {k: v for k, v in arm.items() if k != "encoder"} == {
        k: v for k, v in base.items() if k != "encoder"
    }


def test_an_encoder_needs_one_mean_cell_embedding_of_each_line(tmp_path: Path):
    config = yaml.safe_load(Path("configs/sl/encoder_stack_live_lora.yaml").read_text())

    def load(change) -> dict:
        changed = copy.deepcopy(config)
        change(changed)
        (tmp_path / "config.yaml").write_text(yaml.safe_dump(changed))
        return embedding.load_config(tmp_path / "config.yaml")

    with pytest.raises(ValueError, match="one mean cell embedding"):
        load(lambda c: c["cells"]["subgroups"].update(count=2))
    with pytest.raises(ValueError, match="one mean cell embedding"):
        load(lambda c: c.update(bulk_cell_embeddings=None))
    with pytest.raises(ValueError, match="encoder.train"):
        load(lambda c: c["encoder"].update(train="adapter"))
    with pytest.raises(ValueError, match="learning_rate"):
        load(lambda c: c["encoder"].pop("learning_rate"))


def test_the_counts_of_a_line_hold_the_cells_of_its_embedding_cache(tmp_path: Path):
    for name, cells in (("L1", 3), ("L2", 2)):
        (tmp_path / name).mkdir()
        sparse.save_npz(tmp_path / name / "counts.npz",
                        sparse.csr_matrix(np.ones((cells, 5), np.float32)))  # fmt: skip
    counts = read_counts(tmp_path, ["L1", "L2"], np.array([3, 2]))
    assert [x.shape for x in counts] == [(3, 5), (2, 5)]
    with pytest.raises(ValueError, match="L2: 2 cells of counts"):
        read_counts(tmp_path, ["L1", "L2"], np.array([3, 4]))
    with pytest.raises(FileNotFoundError, match="L3"):
        read_counts(tmp_path, ["L1", "L3"], np.array([3, 1]))


def test_the_dense_counts_on_the_device_are_those_of_toarray():
    data, _ = live_world()
    live = data.live
    ids = torch.tensor([4, 0, 4, 299, 17])
    dense = live.dense(live.first[0] + ids)
    assert torch.equal(dense, torch.tensor(live.counts[0][ids.numpy()].toarray()))
    # a later line starts after the cells of the lines before it
    assert torch.equal(
        live.dense(live.first[7] + torch.tensor([1, 0])),
        torch.tensor(live.counts[7][[1, 0]].toarray()),
    )
