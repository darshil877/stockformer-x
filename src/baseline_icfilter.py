import warnings
from collections import Counter
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

d = np.load("data/dataset.npz")
X, names = d["X"], list(d["factor_names"])
T, N, FD = X.shape
dates = d["dates"]
Y = d["y_ret"][:, :, 0]
Y = Y - np.nanmean(Y, axis=1, keepdims=True)     # market-neutral target
Yn = np.nan_to_num(Y)
c1 = X[:, :, names.index("CLOSE1")]

TRAIN, VAL, TEST, GAP = 486, 81, 81, 3
KS = [1, 5, 10, 20, 50]

M = ~np.isnan(Y)                     # stock has a valid label that day


def ranks(a, m):
    """rank across valid stocks only, centred; invalid stocks get 0"""
    a = np.where(m, a, np.inf)
    r = a.argsort(1).argsort(1).astype("float32")
    n = m.sum(1, keepdims=True)
    return (r - (n - 1) / 2) * m


def factor_ic(a, b):
    """RankIC of every factor on each training day [a, b) -> [days, 360]"""
    m = M[a:b]
    xr = ranks(X[a:b], m[:, :, None])
    yr = ranks(Y[a:b], m)
    num = (xr * yr[:, :, None]).sum(1)
    den = np.sqrt((xr ** 2).sum(1)) * np.sqrt((yr ** 2).sum(1))[:, None] + 1e-8
    return num / den

def ic(pred, y, rank=False):
    a, b = pd.DataFrame(pred), pd.DataFrame(y)
    if rank:
        a, b = a.rank(axis=1), b.rank(axis=1)
    return a.corrwith(b, axis=1).dropna()


def stats(score, y):
    i, r = ic(score, y), ic(score, y, rank=True)
    return dict(IC=i.mean(), RankIC=r.mean(), ICIR=i.mean() / i.std(), RankICIR=r.mean() / r.std())


rows, c1_rows, daily_m, daily_c = [], [], [], []
picked = Counter()
all_pred = np.full((T, N), np.nan, dtype="float32")
start = 0

while start + TRAIN + GAP + VAL + GAP + TEST <= T:
    tr = (start, start + TRAIN)
    va = (tr[1] + GAP, tr[1] + GAP + VAL)
    te = (va[1] + GAP, va[1] + GAP + TEST)

    fic = factor_ic(*tr)                                   # training days ONLY
    mean_ic = fic.mean(0)
    icir = mean_ic / (fic.std(0) + 1e-8)
    order = np.argsort(-np.abs(icir))                      # best factors first
    w = np.sign(mean_ic) * np.abs(icir)                    # signed ICIR weights

    def composite(a, b, k):
        sel = order[:k]
        return X[a:b][:, :, sel] @ w[sel]                  # [days, stocks]

    best_k = max(KS, key=lambda k: ic(composite(*va, k), Y[va[0]:va[1]]).mean())   # chosen on VALIDATION
    pred = composite(*te, best_k)
    all_pred[te[0]:te[1]] = pred
    for j in order[:10]:
        picked[names[j]] += 1

    ytest = Y[te[0]:te[1]]
    rows.append(stats(pred, ytest))
    c1_rows.append(stats(c1[te[0]:te[1]], ytest))
    daily_m.append(ic(pred, ytest, rank=True))
    daily_c.append(ic(c1[te[0]:te[1]], ytest, rank=True))
    print(f"window {len(rows):2d} {dates[te[0]]}->{dates[te[1]-1]}  K={best_k:2d}  "
          f"composite RankIC={rows[-1]['RankIC']:+.4f}  CLOSE1 RankIC={c1_rows[-1]['RankIC']:+.4f}")
    start += TEST

np.save("results/icf_pred.npy", all_pred)
n = len(rows)
cols = ["IC", "RankIC", "ICIR", "RankICIR"]
table = pd.DataFrame({
    "IC-filter composite": pd.DataFrame(rows).mean(),
    "CLOSE1 only": pd.DataFrame(c1_rows).mean(),
    "LightGBM": pd.read_csv("results/lgbm_windows.csv").head(n)[cols].mean(),
})
print(f"\n=== Average over {n} windows (97 stocks) ===")
print(table.round(4))

for label, ser in [("IC-filter composite", daily_m), ("CLOSE1 only", daily_c)]:
    s = pd.concat(ser)
    print(f"{label}: daily RankIC mean={s.mean():+.4f}  t-stat={s.mean() / (s.std() / np.sqrt(len(s))):+.1f}"
          f"  windows positive={np.mean([x.mean() > 0 for x in ser]) * 100:.0f}%")

print("\nFactors most often in the top 10 (count out of", n, "windows):")
print(", ".join(f"{k}:{v}" for k, v in picked.most_common(12)))