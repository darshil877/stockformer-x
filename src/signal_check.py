import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

d = np.load("data/dataset.npz")
X, names = d["X"], list(d["factor_names"])
tickers = list(d["tickers"])
dates = pd.to_datetime(d["dates"])
T = len(dates)

px = pd.read_parquet("data/prices.parquet")
px["Date"] = pd.to_datetime(px["Date"])
C = px.pivot(index="Date", columns="ticker", values="Close").sort_index()[tickers].ffill(limit=5)


def label(h):
    """return from close(t+1) to close(t+1+h), minus the market average that day"""
    y = (C.shift(-(h + 1)) / C.shift(-1) - 1).reindex(dates).values
    return y - np.nanmean(y, axis=1, keepdims=True)


# the same test days that the models were scored on
mask = np.zeros(T, bool)
start = 0
while start + 486 + 3 + 81 + 3 + 81 <= T:
    te0 = start + 486 + 3 + 81 + 3
    mask[te0:te0 + 81] = True
    start += 81
idx = np.where(mask)[0]


def rank_ic(score, y):
    a = pd.DataFrame(score).rank(axis=1)
    b = pd.DataFrame(y).rank(axis=1)
    return a.corrwith(b, axis=1).dropna()


hs = [1, 5, 10]
Y = {h: label(h) for h in hs}
rows = []
for n in ["CLOSE1", "CLOSE2", "CLOSE5", "CLOSE10", "CLOSE20", "CLOSE40", "CLOSE59",
          "VOLUME1", "VOLUME5", "VOLUME20"]:
    i = names.index(n)
    row = {"factor": n}
    for h in hs:
        ic = rank_ic(X[idx, :, i], Y[h][idx])
        t = ic.mean() / (ic.std() / np.sqrt(len(ic) / h))   # /h because labels overlap
        row[f"h={h}"] = f"{ic.mean():+.4f} (t={t:+.1f})"
    rows.append(row)

print("Mean RankIC of single factors on the test days (t = significance):\n")
print(pd.DataFrame(rows).to_string(index=False))