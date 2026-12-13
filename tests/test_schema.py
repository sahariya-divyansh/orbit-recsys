import numpy as np

from orbit.data.schema import cosine_sim, cosine_sim_matrix


def test_cosine_sim_identical_vectors_is_one():
    v = np.array([1.0, 2.0, 3.0])
    assert abs(cosine_sim(v, v) - 1.0) < 1e-6


def test_cosine_sim_orthogonal_is_zero():
    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])
    assert abs(cosine_sim(a, b)) < 1e-6


def test_cosine_sim_matrix_matches_pairwise():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(5, 8))
    b = rng.normal(size=(3, 8))
    matrix = cosine_sim_matrix(a, b)
    assert matrix.shape == (5, 3)
    for i in range(5):
        for j in range(3):
            assert abs(matrix[i, j] - cosine_sim(a[i], b[j])) < 1e-5
