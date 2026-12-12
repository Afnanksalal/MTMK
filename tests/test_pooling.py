"""Pooled-vs-base comparison: configuration and metric arithmetic."""

import numpy as np
import pytest

from mtmk import config, pooling


def test_pairs_are_classification_tasks_sharing_datasets():
    assert pooling.pairs()
    for base, pooled in pooling.pairs():
        b, p = config.load(base), config.load(pooled)
        assert b.kind == p.kind == "cls"
        assert b.input == p.input
        assert set(b.datasets) <= set(p.datasets)


def test_seed_mean_averages_accuracy_and_aurc_over_seeds():
    y = np.array([0, 1, 1, 0])
    good = (np.eye(2)[y].astype(float), np.ones(4))
    bad = (np.eye(2)[1 - y].astype(float), np.ones(4))
    v = pooling._seed_mean({0: good, 1: bad}, y, np.arange(4))
    assert v[0] == pytest.approx(0.5)
    assert v[1] == pytest.approx(0.5)


def test_metric_ranks_confident_errors_into_aurc():
    y = np.array([0, 0, 1, 1])
    prob = np.array([[1, 0], [1, 0], [1, 0], [0, 1]], float)  # third window wrong
    low = pooling._metric(prob, np.array([0.9, 0.8, 0.1, 0.7]), y, np.arange(4))
    high = pooling._metric(prob, np.array([0.9, 0.8, 0.95, 0.7]), y, np.arange(4))
    assert low[0] == high[0] == pytest.approx(0.75)
    assert low[1] < high[1]
