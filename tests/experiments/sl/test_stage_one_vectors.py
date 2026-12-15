import numpy as np
import torch

from src.experiments.sl import embedding
from src.experiments.sl.stage_one_vectors import gene_vectors
from tests.experiments.sl.test_embedding import CONFIG, world


def test_the_vectors_of_a_line_sum_to_its_geneeffect_prediction():
    data, _, _ = world()
    torch.manual_seed(0)
    model = embedding.build_model(CONFIG, data)
    lines = [0, 5, 60]  # two lines with cells and a bulk-only line
    vectors = gene_vectors(model, data, lines, CONFIG)
    assert vectors.shape == (3, len(data.genes), model.width)
    predicted = embedding.predict_dependency(model, data, torch.tensor(lines), CONFIG)
    np.testing.assert_allclose(
        vectors.astype(np.float32).sum(-1), predicted.numpy(), atol=2e-2
    )
