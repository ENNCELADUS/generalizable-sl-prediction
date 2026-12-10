"""Second-order GI pretraining, Wave 1 (design
``docs/specs/2026-12-08-sl-second-order-pretraining-design.md``, plan
``docs/specs/2026-12-09-sl-second-order-pretraining-plan.md``; both local): the config,
the manifest that every cache and checkpoint writes, and the command line.

Steps, in order (``hpc/run.sh sl-gi-pretrain CONFIG --steps STEP``):
  sources     the GI tables of every source (``gi_sources``)
  s1_tables   two more tables of Head S1 from the written one: without HAP1, and
              HAP1 with the study's own GI calls (``gi_sources.s1_tables``)
  labels      a label table beside the benchmark's with the HAP1 screens of Billmann
              2026 as one more training study (``gi_sources.billmann_labels``)
  relations   the pair relations and local neighbourhoods (``pair_relations``)
  node_tables the gene-level line inputs of one seed's stage one (``gi_node_tables``)
  static      the static pair encoder; ``--holdout`` (seed 0) finds the epoch count,
              else the full refit writes the pair table (``gi_static``)
  context     the local-network context encoder (``gi_context``)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.data.io import read_json, write_json
from src.experiments.config import read_yaml, require_keys

STEPS = (
    "sources", "s1_tables", "labels", "relations", "node_tables", "static", "context"
)  # fmt: skip
#: Steps that read one seed's stage one or write one seed's encoder.
SEEDED = ("node_tables", "static", "context")
HEADS = ("S1", "S2a", "S2b", "S3", "S4")
CONTEXT_VARIANTS = ("stage1b_only", "no_static", "s1", "max")
PATH_KEYS = {
    "out",
    "raw",
    "model",
    "hgnc",
    "gene_effect",
    "rules",
    "studies",
    "reference",
    "string_edges",
    "string_info",
    "reporter_keys",
    "wide_expression",
    "reporters",
    "stack_residuals",
    "second_order_manifest",
    "billmann",
    "slkb",
    "sga_cerevisiae",
    "sga_pombe",
    "orthologs_human",
    "orthologs_cerevisiae",
    "orthologs_pombe",
    "biogrid",
    "synlethdb",
    "norman",
}
LOSS_KEYS = {
    "delta",
    "tau_static",
    "tau_context",
    "sigma",
    "alpha_neg",
    "alpha_pos",
    "w_max",
    "margin",
    "lambda_xline",
    "lambda_s2",
    "lambda_s3",
    "lambda_s4",
}
TRAIN_KEYS = {
    "head_ratio",
    "batch",
    "learning_rate",
    "weight_decay",
    "max_epochs",
    "patience",
    "dropout",
    "s4_dropout",
    "width",
    "context_width",
    "k_max",
    "string_min_score",
    "z_clip",
    "gene_holdout_share",
    "pair_holdout_share",
    "line_holdout_share",
}

log = logging.getLogger(__name__)


def load_config(path: Path) -> dict[str, Any]:
    """A ``sl_gi_pretrain`` config, every key explicit."""
    config = read_yaml(path)
    require_keys(
        config,
        {
            "kind",
            "embedding",
            "split",
            "identities",
            "labels",
            "paths",
            "static_variants",
            "s1_tables",
            "context_variants",
            "loss",
            "train",
        },
        "config",
    )
    if config["kind"] != "sl_gi_pretrain":
        raise ValueError(f"{path} is a {config['kind']} config")
    require_keys(config["paths"], PATH_KEYS, "paths")
    require_keys(config["loss"], LOSS_KEYS, "loss")
    require_keys(config["train"], TRAIN_KEYS, "train")
    require_keys(config["train"]["head_ratio"], {"S1", "S2", "S3", "S4"}, "head_ratio")
    static = config["static_variants"]
    if not {"s1", "max"} <= static.keys():
        raise ValueError("static_variants: s1 and max (the context variants read them)")
    for name, heads in static.items():
        if not isinstance(heads, list) or "S1" not in heads or set(heads) - set(HEADS):
            raise ValueError(f"static_variants.{name}: a list of {HEADS} with S1")
    # Head S1's table of each variant, a file of gi_sources without ".parquet"
    require_keys(config["s1_tables"], set(static), "s1_tables")
    context = config["context_variants"]
    require_keys(context, set(CONTEXT_VARIANTS), "context_variants")
    for name, variant in context.items():
        require_keys(variant, {"static", "stage1a_inputs"}, f"context_variants.{name}")
        if variant["static"] is not None and variant["static"] not in static:
            raise ValueError(f"context_variants.{name}.static: s1, max or null")
        if not isinstance(variant["stage1a_inputs"], bool):
            raise ValueError(f"context_variants.{name}.stage1a_inputs: a boolean")
    # the context manifest records it: Task 12 reloads this config from the manifest
    config["path"] = str(path)
    return config


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def base_payload(config: Mapping[str, Any], seed: int | None) -> dict[str, Any]:
    """The fields every manifest of this pipeline starts with: the split's SHA-256,
    the held-out (validation and test) lines it keeps out, and the seed (None for a
    step without one)."""
    split = json.loads(Path(config["split"]).read_text())
    return {
        "split_sha256": file_sha256(Path(config["split"])),
        "excluded_lines": sorted([*split["val"], *split["test"]]),
        "seed": seed,
    }


def write_manifest(root: Path, payload: Mapping[str, Any]) -> None:
    """``root/manifest.json``; ``payload`` holds ``base_payload``'s fields and the
    step's telemetry."""
    missing = {"split_sha256", "excluded_lines", "seed"} - payload.keys()
    if missing:
        raise ValueError(f"manifest payload: missing {sorted(missing)}")
    Path(root).mkdir(parents=True, exist_ok=True)
    write_json(Path(root) / "manifest.json", dict(payload))


def read_manifest(root: Path, expected: Mapping[str, Any]) -> dict[str, Any]:
    """``root/manifest.json``; raises unless its split SHA-256, excluded lines and
    seed equal those of ``expected`` (``base_payload(config, seed)``)."""
    path = Path(root) / "manifest.json"
    if not path.is_file():
        raise ValueError(f"{root}: no manifest.json")
    manifest = read_json(path)
    for key in ("split_sha256", "excluded_lines", "seed"):
        if key not in manifest:
            raise ValueError(f"{path}: no {key}")
        if manifest[key] != expected[key]:
            raise ValueError(
                f"{root} was written under another {key}: {str(manifest[key])[:80]}, "
                f"not {str(expected[key])[:80]}"
            )
    return manifest


def check_second_order(config: Mapping[str, Any]) -> None:
    """Raise unless the second-order caches this pipeline reuses (the reporter sets and
    the stack residuals, ``hpc/run.sh sl-second-order``) were built under this split:
    a cache of another split can hold a held-out line's GeneEffect."""
    path = Path(config["paths"]["second_order_manifest"])
    manifest = read_json(path)
    if "settings" not in manifest or "split_sha256" not in manifest["settings"]:
        raise ValueError(f"{path}: no settings.split_sha256")
    if manifest["settings"]["split_sha256"] != file_sha256(Path(config["split"])):
        raise ValueError(f"{path.parent} was built under another split")


def run_step(
    config: dict[str, Any],
    step: str,
    *,
    seed: int | None,
    variant: str | None,
    holdout: bool,
    device: str,
) -> None:
    """Run one step; each step's module is imported here so that a step runs without
    the others' code."""
    if (step in SEEDED) != (seed is not None):
        raise ValueError(f"--seed is required for {SEEDED} and only for them")
    if (step in ("static", "context")) != (variant is not None):
        raise ValueError("--variant is required for static and context, only for them")
    if holdout and step != "static":
        raise ValueError("--holdout is for the static step only")
    if step == "sources":
        from src.experiments.sl.gi_sources import build

        build(config)
    elif step == "s1_tables":
        from src.experiments.sl.gi_sources import s1_tables

        s1_tables(config)
    elif step == "labels":
        from src.experiments.sl.gi_sources import billmann_labels

        print(f"wrote {billmann_labels(config)}")
    elif step == "relations":
        from src.experiments.sl.pair_relations import build

        build(config)
    elif step == "node_tables":
        from src.experiments.sl.gi_node_tables import build

        build(config, seed, device)
    elif step == "static":
        if variant not in config["static_variants"]:
            raise ValueError(f"static variants: {sorted(config['static_variants'])}")
        if holdout and seed != 0:
            raise ValueError("the static holdout run is seed 0")
        from src.experiments.sl.gi_static import run

        run(config, seed, variant, device, holdout=holdout)
    else:
        if variant not in config["context_variants"]:
            raise ValueError(f"context variants: {sorted(config['context_variants'])}")
        from src.experiments.sl.gi_context import run

        run(config, seed, variant, device)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config", type=Path)
    parser.add_argument("--steps", choices=STEPS, required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--variant", default=None)
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    run_step(
        load_config(args.config),
        args.steps,
        seed=args.seed,
        variant=args.variant,
        holdout=args.holdout,
        device=args.device,
    )
    log.info("%s: done", args.steps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
