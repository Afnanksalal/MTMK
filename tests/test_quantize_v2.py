"""PTQ helpers stay independent of TensorFlow until convert is called."""

import numpy as np

from mtmk import quantize_v2


def test_metrics_classification():
    class T:
        kind = "cls"

    pred = np.array([[0.1, 0.9], [0.8, 0.2], [0.3, 0.7]])
    y = np.array([1, 0, 0])
    assert quantize_v2._metrics(T(), pred, y) == {"acc": 2 / 3, "n": 3}


def test_metrics_regression():
    class T:
        kind = "reg"

    pred = np.array([[1.0, 2.0], [3.0, 4.0]])
    y = np.array([[1.0, 2.5], [np.nan, 4.0]])
    out = quantize_v2._metrics(T(), pred, y)
    assert out["n"] == 2
    assert abs(out["mae"] - (0.0 + 0.5 + 0.0) / 3) < 1e-9
