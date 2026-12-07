import warnings
import numpy as np
import pandas as pd

LAGS = 60           # how many past days each factor group looks back
MIN_DAYS = 750      # keep stocks with at least ~3 years of data

df = pd.read_parquet("data/prices.parquet")
df["Date"] = pd.to_datetime(df["Date"])

def wide(col):
    # turn the long table into: rows = dates, columns = stocks
    return df.pivot(index="Date", columns="ticker", values=col).sort_index()

O, H, L, C, V = (wide(c) for c in ["Open", "High", "Low", "Close", "Volume"])

keep = C.columns[C.notna().sum() >= MIN_DAYS]
O, H, L, C, V = (x[keep].ffill(limit=5) for x in (O, H, L, C, V))
tickers = list(keep)
dates = C.index
P = (H + L + C) / 3   # VWAP proxy (yfinance has no VWAP)

# ---------- 360 factors: 6 groups x 60 lags ----------
blocks, names = [], []
groups = [("CLOSE", C, C), ("OPEN", O, C), ("HIGH", H, C),
          ("LOW", L, C), ("VWAP", P, C), ("VOLUME", V, V + 1e-12)]
for name, S, base in groups:
    for k in range(LAGS):
        blocks.append((S.shift(k) / base).values)   # value k days ago / today's base
        names.append(f"{name}{k}")

F = np.stack(blocks, axis=-1).astype("float32")      # shape [days, stocks, 360]
F[~np.isfinite(F)] = np.nan
F = np.clip(F, 0, 10)                                # tame huge volume spikes

# ---------- per-day cross-sectional z-score ----------
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    mu = np.nanmean(F, axis=1, keepdims=True)
    sd = np.nanstd(F, axis=1, keepdims=True)
Z = np.nan_to_num(np.clip((F - mu) / (sd + 1e-8), -3, 3)).astype("float32")

# ---------- inputs known on day t ----------
ret = C.pct_change().values
trend = np.where(np.isnan(ret), np.nan, (ret > 0).astype("float32"))

# ---------- labels ----------
# step 1: close(t+2)/close(t+1) - 1     step 2: close(t+3)/close(t+2) - 1
y_ret = np.stack([(C.shift(-(h + 1)) / C.shift(-h) - 1).values for h in (1, 2)], axis=-1)
y_trend = (y_ret > 0).astype("float32")
valid = (C.notna() & (C.notna().cumsum() > LAGS)).values   # stock is trading and has 60+ days of history
y_ret[~valid] = np.nan                                      # never train or score a stock before it is ready
y_trend[~valid] = 0

s = slice(LAGS, None)   # drop the first 60 days (not enough history yet)
np.savez_compressed(
    "data/dataset.npz",    valid=valid[s],
    X=Z[s], ret=ret[s], trend=trend[s], y_ret=y_ret[s], y_trend=y_trend[s],
     dates=np.array(dates[s].strftime("%Y-%m-%d").tolist(), dtype=str),
    tickers=np.array(tickers), factor_names=np.array(names),
)
print("X shape:", Z[s].shape, "(days, stocks, factors)")
print("Stocks:", len(tickers))
print("Dates:", dates[s][0].date(), "->", dates[-1].date())

# ---------- quick sanity check (just to look, NOT to pick factors) ----------
def daily_rank_ic(f, y):
    a = pd.DataFrame(f).rank(axis=1)
    b = pd.DataFrame(y).rank(axis=1)
    return a.corrwith(b, axis=1).mean()

for n in ["CLOSE1", "CLOSE5", "VOLUME1", "VWAP5"]:
    i = names.index(n)
    print(n, "mean RankIC:", round(daily_rank_ic(Z[s][:, :, i], y_ret[s][:, :, 0]), 4))
    print("valid stocks per day: min", int(valid[s].sum(1).min()), "| max", int(valid[s].sum(1).max()))