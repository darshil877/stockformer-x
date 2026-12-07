import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

warnings.filterwarnings("ignore")

d = np.load("data/dataset.npz")
X, names = d["X"], list(d["factor_names"])
T, N, FD = X.shape
dates = d["dates"]
Y = d["y_ret"][:, :, 0]
Y = Y - np.nanmean(Y, axis=1, keepdims=True)      # market-neutral target
c1 = X[:, :, names.index("CLOSE1")]               # the single reversal factor

TRAIN, VAL, TEST, GAP = 486, 81, 81, 3
ALPHAS = [1e2, 1e3, 1e4, 1e5]


def ic(pred, y, rank=False):
    a, b = pd.DataFrame(pred), pd.DataFrame(y)
    if rank:
        a, b = a.rank(axis=1), b.rank(axis=1)
    return a.corrwith(b, axis=1).dropna()


def stats(score, y):
    i, r = ic(score, y), ic(score, y, rank=True)
    return dict(IC=i.mean(), RankIC=r.mean(), ICIR=i.mean() / i.std(), RankICIR=r.mean() / r.std())


rows, c1_rows = [], []
all_pred = np.full((T, N), np.nan, dtype="float32")
start = 0
while start + TRAIN + GAP + VAL + GAP + TEST <= T:
    tr = (start, start + TRAIN)
    va = (tr[1] + GAP, tr[1] + GAP + VAL)
    te = (va[1] + GAP, va[1] + GAP + TEST)

    x = X[tr[0]:tr[1]].reshape(-1, FD)
    y = Y[tr[0]:tr[1]].reshape(-1)
    m = ~np.isnan(y)
    x, y = x[m], np.clip(y[m], -0.1, 0.1)
    xva = X[va[0]:va[1]].reshape(-1, FD)

    # choose the regularisation strength on VALIDATION days only
    best_a, best_s = None, -9
    for a in ALPHAS:
        s = ic(Ridge(alpha=a).fit(x, y).predict(xva).reshape(VAL, N), Y[va[0]:va[1]]).mean()
        if s > best_s:
            best_a, best_s = a, s

    model = Ridge(alpha=best_a).fit(x, y)
    pred = model.predict(X[te[0]:te[1]].reshape(-1, FD)).reshape(TEST, N)
    all_pred[te[0]:te[1]] = pred
    rows.append(stats(pred, Y[te[0]:te[1]]))
    c1_rows.append(stats(c1[te[0]:te[1]], Y[te[0]:te[1]]))
    print(f"window {len(rows):2d} {dates[te[0]]}->{dates[te[1]-1]}  "
          f"alpha={best_a:g}  Ridge RankIC={rows[-1]['RankIC']:+.4f}  CLOSE1 RankIC={c1_rows[-1]['RankIC']:+.4f}")
    start += TEST

np.save("results/ridge_pred.npy", all_pred)
cols = ["IC", "RankIC", "ICIR", "RankICIR"]
n = len(rows)
table = pd.DataFrame({
    "Ridge": pd.DataFrame(rows).mean(),
    "CLOSE1 only": pd.DataFrame(c1_rows).mean(),
    "LightGBM": pd.read_csv("results/lgbm_windows.csv").head(n)[cols].mean(),
})
print(f"\n=== Average over {n} windows ===")
print(table.round(4))