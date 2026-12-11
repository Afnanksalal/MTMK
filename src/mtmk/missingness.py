"""Named, seeded missingness scenarios. They only change the mask; values stay put.

Presence levels are applied to the channels a window actually has (a dataset that
never measures spo2 cannot lose spo2). k = ceil(level * n_available), so with 3
available channels 25 percent keeps 1, 50 percent keeps 2, 75 percent keeps 3.
"""
import numpy as np

SCENARIOS = ["full", "chan75", "chan50", "chan25", "block"]
BLOCK_FRAC = 0.4


def _available(M):
    return M.any(axis=1)                      # [N, C]


def apply(M, name, rng):
    M = M.copy()
    N, T, C = M.shape
    av = _available(M)
    if name == "full":
        return M
    if name.startswith("chan"):
        level = int(name[4:]) / 100.0
        for i in range(N):
            idx = np.flatnonzero(av[i])
            if len(idx) == 0:
                continue
            k = int(np.ceil(level * len(idx)))
            drop = rng.permutation(idx)[k:]
            M[i][:, drop] = False
        return M
    if name == "block":
        L = max(1, int(BLOCK_FRAC * T))
        for i in range(N):
            for c in np.flatnonzero(av[i]):
                s = rng.randint(0, T - L + 1)
                M[i, s:s + L, c] = False
        return M
    raise ValueError(name)


def mixed(M, rng):
    """Training augmentation: each sample gets one scenario at random."""
    out = M.copy()
    pick = rng.randint(0, len(SCENARIOS), size=len(M))
    for j, name in enumerate(SCENARIOS):
        sel = np.flatnonzero(pick == j)
        if len(sel):
            out[sel] = apply(M[sel], name, rng)
    return out
