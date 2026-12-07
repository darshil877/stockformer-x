import numpy as np
import pandas as pd
import lightgbm as lgb
import warnings
warnings.filterwarnings("ignore")

d = np.load("data/dataset.npz")
X = d["X"]                     # [days, stocks, 360]
Y = d["y_ret"][:, :, 0]        # next-day return label (step 1)
Y = Y - np.nanmean(Y, axis=1, keepdims=True)   # market-neutral target, same as the other models
dates = d["dates"]
T, N, FD = X.shape

TRAIN, VAL, TEST, GAP = 486, 81, 81, 3

def flat(a, b):
    """rows = (day, stock) pairs from day a to b; drop rows with no label."""
    x = X[a:b].reshape(-1, FD)
    y = Y[a:b].reshape(-1)
    m = ~np.isnan(y)
    return x[m], np.clip(y[m], -0.1, 0.1)   # clip crazy returns for training only

def daily_ic(pred, y, rank=False):
    """correlation across stocks on each day -> one number per day"""
    a, b = pd.DataFrame(pred), pd.DataFrame(y)
    if rank:
        a, b = a.rank(axis=1), b.rank(axis=1)
    return a.corrwith(b, axis=1).dropna()

all_pred = np.full((T, N), np.nan, dtype="float32")   # saved for the backtest later
rows = []
start, w = 0, 0

while start + TRAIN + GAP + VAL + GAP + TEST <= T:
    tr = (start, start + TRAIN)
    va = (tr[1] + GAP, tr[1] + GAP + VAL)
    te = (va[1] + GAP, va[1] + GAP + TEST)

    xtr, ytr = flat(*tr)
    xva, yva = flat(*va)

    model = lgb.LGBMRegressor(
        n_estimators=500, learning_rate=0.03, num_leaves=31,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
        min_child_samples=100, verbose=-1,
    )
    model.fit(xtr, ytr, eval_set=[(xva, yva)],
              callbacks=[lgb.early_stopping(30, verbose=False)])

    pred = model.predict(X[te[0]:te[1]].reshape(-1, FD)).reshape(TEST, N)
    ytest = Y[te[0]:te[1]]
    all_pred[te[0]:te[1]] = pred

    ic, ric = daily_ic(pred, ytest), daily_ic(pred, ytest, rank=True)
    ok = ~np.isnan(ytest)
    acc = (np.sign(pred[ok]) == np.sign(ytest[ok])).mean() * 100

    rows.append(dict(window=w + 1, test_start=dates[te[0]], test_end=dates[te[1] - 1],
                     IC=ic.mean(), RankIC=ric.mean(),
                     ICIR=ic.mean() / ic.std(), RankICIR=ric.mean() / ric.std(),
                     DirAcc=acc))
    print(f"window {w+1:2d}  {dates[te[0]]} -> {dates[te[1]-1]}  "
          f"IC={ic.mean():+.4f}  RankIC={ric.mean():+.4f}  Acc={acc:.1f}%")
    start += TEST
    w += 1

res = pd.DataFrame(rows)
res.to_csv("results/lgbm_windows.csv", index=False)
np.save("results/lgbm_pred.npy", all_pred)

print("\n=== LightGBM average over", len(res), "windows ===")
print(res[["IC", "RankIC", "ICIR", "RankICIR", "DirAcc"]].mean().round(4))