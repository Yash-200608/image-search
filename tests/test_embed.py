import numpy as np

from imagesearch.embed import normalise


def test_vectors_unit_norm():
    vectors = normalise(np.random.default_rng(0).normal(size=(5, 16)))
    assert vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6)


def test_zero_vector_does_not_become_nan():
    assert not np.isnan(normalise(np.zeros((1, 4)))).any()
