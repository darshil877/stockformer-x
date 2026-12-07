import numpy as np
import pandas as pd


def laplacian_pe(ret, k=16):
    """Turn a [days, stocks] return table into one vector per stock that
    describes where the stock sits in the correlation graph.
    Use ONLY training-period returns here (no peeking at the future)."""
    corr = pd.DataFrame(ret).rank().corr().fillna(0).values   # Spearman correlation
    A = np.abs(corr)
    np.fill_diagonal(A, 0)
    deg = A.sum(1) + 1e-8
    Dm = np.diag(deg ** -0.5)
    lap = np.eye(len(A)) - Dm @ A @ Dm                         # normalised graph Laplacian
    _, vecs = np.linalg.eigh(lap)
    pe = vecs[:, 1:k + 1]                                      # skip the trivial first vector
    if pe.shape[1] < k:                                        # pad if very few stocks
        pe = np.pad(pe, ((0, 0), (0, k - pe.shape[1])))
    return pe.astype("float32")                                # [stocks, k]