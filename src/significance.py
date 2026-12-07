import numpy as np
import pandas as pd

d = np.load("data/dataset.npz")
Y = d["y_ret"][:, :, 0]
X, names = d["X"], list(d["factor_names"])

preds = {
    "IC-filter composite": np.load("results/icf_pred.npy"),
    "LightGBM": np.load("results/lgbm_pred.npy"),
    "Ridge": np.load("results/ridge_pred.npy"),
    "Stockformer-X (k=20)": np.load("results/sx_k20_pred.npy"),
}
mask = ~np.isnan(preds["IC-filter composite"]).all(axis=1)
preds["CLOSE1 (hindsight)"] = X[:, :, names.index("CLOSE1")]


def daily_rank_ic(p):
    a = pd.DataFrame(p[mask]).rank(axis=1)
    b = pd.DataFrame(Y[mask]).rank(axis=1)
    return a.corrwith(b, axis=1).dropna()


def nw_t(x, lags=5):
    """t-stat of the mean, with Newey-West correction for day-to-day correlation"""
    x = np.asarray(x, dtype=float)
    n, e = len(x), x - x.mean()
    var = e @ e / n
    for l in range(1, lags + 1):
        var += 2 * (1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / n
    return x.mean() / np.sqrt(var / n)


ic = {k: daily_rank_ic(v) for k, v in preds.items()}
common = ic["LightGBM"].index
for k in ic:
    common = common.intersection(ic[k].index)
ic = {k: v.loc[common] for k, v in ic.items()}

print(f"Test days: {len(common)}\n")
print("Daily RankIC per model:\n")
for k, v in ic.items():
    print(f"  {k:24s} mean={v.mean():+.4f}   t={nw_t(v):+.1f}   days positive={(v > 0).mean() * 100:.0f}%")

print("\nPaired differences (positive = first model is better):\n")
pairs = [("Stockformer-X (k=20)", "LightGBM"),
         ("Stockformer-X (k=20)", "IC-filter composite"),
         ("IC-filter composite", "LightGBM"),
         ("IC-filter composite", "Ridge"),
         ("CLOSE1 (hindsight)", "IC-filter composite")]
for a, b in pairs:
    diff = ic[a] - ic[b]
    print(f"  {a:24s} - {b:22s} diff={diff.mean():+.4f}   t={nw_t(diff):+.1f}")