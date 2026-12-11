"""Small binning helpers. All return NaN for bins without enough data."""
import numpy as np


def bin_index(t, t0, width, nbins):
    idx = np.floor((np.asarray(t) - t0) / width).astype(np.int64)
    ok = (idx >= 0) & (idx < nbins)
    return idx, ok


def bin_mean(t, v, t0, width, nbins, min_count=1):
    idx, ok = bin_index(t, t0, width, nbins)
    v = np.asarray(v, dtype=np.float64)
    ok &= np.isfinite(v)
    cnt = np.bincount(idx[ok], minlength=nbins)
    s = np.bincount(idx[ok], weights=v[ok], minlength=nbins)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = s / cnt
    m[cnt < min_count] = np.nan
    return m


def bin_var(t, v, t0, width, nbins, min_count=2):
    idx, ok = bin_index(t, t0, width, nbins)
    v = np.asarray(v, dtype=np.float64)
    ok &= np.isfinite(v)
    cnt = np.bincount(idx[ok], minlength=nbins)
    s = np.bincount(idx[ok], weights=v[ok], minlength=nbins)
    s2 = np.bincount(idx[ok], weights=v[ok] ** 2, minlength=nbins)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s / cnt
        var = s2 / cnt - mean ** 2
    var[cnt < min_count] = np.nan
    return np.maximum(var, 0)


def majority(labels, valid_classes):
    """Majority of labels restricted to valid_classes. Returns (class, share_of_all) or (None, 0)."""
    labels = np.asarray(labels)
    if len(labels) == 0:
        return None, 0.0
    best, share = None, 0.0
    for c in valid_classes:
        s = float(np.mean(labels == c))
        if s > share:
            best, share = c, s
    return best, share
