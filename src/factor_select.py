import numpy as np


def _ranks(a, m):
    """rank across valid stocks only, centred; invalid stocks get 0"""
    a = np.where(m, a, np.inf)
    r = a.argsort(1).argsort(1).astype("float32")
    n = m.sum(1, keepdims=True)
    return (r - (n - 1) / 2) * m


def select_factors(X, Y, a, b, k):
    """Top-k factors by |ICIR| using ONLY training days [a, b). Returns column indices."""
    m = ~np.isnan(Y[a:b])
    xr = _ranks(X[a:b], m[:, :, None])
    yr = _ranks(Y[a:b], m)
    num = (xr * yr[:, :, None]).sum(1)
    den = np.sqrt((xr ** 2).sum(1)) * np.sqrt((yr ** 2).sum(1))[:, None] + 1e-8
    fic = num / den                                   # [days, 360]
    icir = fic.mean(0) / (fic.std(0) + 1e-8)
    return np.argsort(-np.abs(icir))[:k]