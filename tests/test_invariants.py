import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from mtmk import missingness, splits  # noqa: E402
from mtmk.models import MAX_PARAMS, Net, n_params  # noqa: E402
from mtmk.schema import HEADS, SCHEMA  # noqa: E402


class Invariants(unittest.TestCase):
    def test_no_thyroid_head_and_shapes(self):
        self.assertNotIn("thyroid", SCHEMA["heads"])
        self.assertEqual({k: v["shape"] for k, v in HEADS.items()},
                         {"E1": [120, 8], "E2": [24, 7], "E3": [30, 1], "E4": [168, 6]})

    def test_splits_subject_disjoint_and_seeded(self):
        ids = [f"s{i}" for i in range(40)]
        a, b = splits.assign(ids), splits.assign(ids)
        self.assertEqual(a, b)
        self.assertEqual(set(a.values()), {"train", "val", "test"})
        counts = [list(a.values()).count(s) for s in ("train", "val", "test")]
        self.assertEqual(sum(counts), 40)

    def test_missingness_only_removes(self):
        rng = np.random.RandomState(0)
        M = rng.rand(20, 30, 4) > 0.2
        for sc in missingness.SCENARIOS:
            M2 = missingness.apply(M, sc, np.random.RandomState(1))
            self.assertTrue((M2 <= M).all(), sc)           # never adds an observation
        keep = missingness.apply(M, "chan50", np.random.RandomState(1)).any(axis=1).sum(1)
        self.assertTrue((keep <= np.ceil(0.5 * M.any(axis=1).sum(1))).all())

    def test_models_under_budget(self):
        for head, h in HEADS.items():
            C = h["shape"][1]
            for v in ("A", "B", "C", "CCD"):
                self.assertLess(n_params(Net(v, C, 6)), MAX_PARAMS, (head, v))

    def test_seed_scenarios_reproducible(self):
        M = np.random.RandomState(0).rand(10, 30, 3) > 0.1
        a = missingness.apply(M, "block", np.random.RandomState(5))
        b = missingness.apply(M, "block", np.random.RandomState(5))
        self.assertTrue((a == b).all())


if __name__ == "__main__":
    unittest.main()
