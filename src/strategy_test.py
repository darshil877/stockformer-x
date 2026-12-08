import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

COST = 0.0015
CONFIGS = [(20, 2, 1), (30, 6, 5)]     # (stocks held, replaced per rebalance, rebalance every N days)

d = np.load("data/dataset.npz")
X, names, VALID = d["X"], list(d["factor_names"]), d["valid"]
Y = d["y_ret"][:, :, 0]
T, N = Y.shape

scores = {
    "IC-filter composite": np.load("results/icf_pred.npy"),
    "LightGBM": np.load("results/lgbm_pred.npy"),
    "Ridge": np.load("results/ridge_pred.npy"),
    "Stockformer-X (k=20)": np.load("results/sx_k20_pred.npy"),
}
mask = ~np.isnan(scores["IC-filter composite"]).all(axis=1)
scores["CLOSE1 (hindsight)"] = np.where(mask[:, None], X[:, :, names.index("CLOSE1")], np.nan)


def run(score, k, n_drop, every, cost):
    """daily net return of the TopK-Dropout strategy, as a Series indexed by day number"""
    out, hold, since = {}, [], 0
    for t in range(T):
        s = score[t]
        if np.isnan(s).all() or np.isnan(Y[t]).all():
            hold, since = [], 0
            continue
        s = np.where(VALID[t], np.nan_to_num(s, nan=-1e9), -1e9)
        c = 0.0
        if not hold or since >= every:
            order = list(np.argsort(-s))
            if not hold:
                new, nb, ns = order[:k], k, 0
            else:
                ranked = sorted(hold, key=lambda i: -s[i])
                new = ranked[:k - n_drop] + [i for i in order if i not in hold][:n_drop]
                nb, ns = len(set(new) - set(hold)), len(set(hold) - set(new))
            c = (nb + ns) / k * cost
            hold, since = new, 0
        out[t] = np.nanmean(Y[t, hold]) - c
        since += 1
    return pd.Series(out)


def nw_t(x, lags=5):
    x = np.asarray(x, dtype=float)
    n, e = len(x), x - x.mean()
    var = e @ e / n
    for l in range(1, lags + 1):
        var += 2 * (1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / n
    return x.mean() / np.sqrt(var / n)


eq = pd.Series(np.nanmean(Y, axis=1))          # equal-weight benchmark, no costs
print(f"Net of {COST * 100:.2f}% cost per side. 'Excess' = strategy minus equal-weight (approx. % per year)\n")
print(f"{'model':24s} {'rule':22s} {'excess%/yr':>10s} {'t-stat':>7s}")
for name, sc in scores.items():
    for k, nd, ev in CONFIGS:
        r = run(sc, k, nd, ev, COST)
        diff = r - eq.loc[r.index]
        print(f"{name:24s} hold{k}/drop{nd}/every{ev}d".ljust(47) +
              f"{diff.mean() * 252 * 100:+10.1f} {nw_t(diff):+7.1f}")