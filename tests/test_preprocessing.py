import numpy as np

from src.data.integrity import preprocessed_inputs_finite
from src.data.preprocessing import acc_dl_input, official_dl_input


def test_official_dl_input_shape_and_zscore():
    X = np.random.default_rng(0).standard_normal((4, 800)) * 50 + 1000
    Y = official_dl_input(X)
    assert Y.shape == (4, 200) and Y.dtype == np.float32
    assert np.allclose(Y.mean(1), 0, atol=1e-4) and np.allclose(Y.std(1), 1, atol=1e-3)
    assert preprocessed_inputs_finite(Y, "t")["passed"]


def test_dl_input_independent_of_other_windows():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((5, 800))
    assert np.allclose(official_dl_input(X)[2], official_dl_input(X[2:3])[0])


def test_acc_channels():
    a = np.random.default_rng(2).standard_normal((3, 800))
    assert acc_dl_input(a, a, a).shape == (3, 200, 3)
