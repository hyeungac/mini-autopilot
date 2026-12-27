import numpy as np

from src.model import get_model


def test_classifier_contract():
    model = get_model()
    assert model.input_shape == (None, 5, 240, 320, 1)
    assert model.output_shape == (None, 3)
    assert model.count_params() == 7_457_475 < 10_000_000
    scores = model(np.zeros((1, 5, 240, 320, 1), dtype=np.uint8), training=False).numpy()
    assert np.all(scores >= 0)
    np.testing.assert_allclose(scores.sum(axis=1), 1, atol=1e-6)
