import json
import os
import warnings
from collections import Counter

import numpy as np
import pandas as pd
from factor_select import select_factors

warnings.filterwarnings("ignore")
os.makedirs("web/data", exist_ok=True)

d = np.load("data/dataset.npz")
X, names, dates, VALID = d["X"], list(d["factor_names"]), d["dates"], d["valid"]
tickers = [str(t) for t in d["tickers"]]
Y = d["y_ret"][:, :, 0]
T, N = Y.shape
TRAIN, VAL, TEST, GAP = 486, 81, 81, 3
RF = 0.065


def r4(a):
    return [round(float(x), 4) for x in a]


preds = {
    "IC-filter composite": np.load("results/icf_pred.npy"),
    "LightGBM": np.load("results/lgbm_pred.npy"),
    "Ridge": np.load("results/ridge_pred.npy"),
    "Stockformer-X (k=20)": np.load("results/sx_k20_pred.npy"),
}
mask = ~np.isnan(preds["IC-filter composite"]).all(axis=1)
preds["CLOSE1 (hindsight)"] = np.where(mask[:, None], X[:, :, names.index("CLOSE1")], np.nan)
test_idx = np.where(mask)[0]
n_test = len(test_idx)


def daily_rank_ic(p):
    a = pd.DataFrame(p[mask]).rank(axis=1)
    b = pd.DataFrame(Y[mask]).rank(axis=1)
    return a.corrwith(b, axis=1)


def nw_t(x, lags=5):
    x = np.asarray(x, dtype=float)
    n, e = len(x), x - x.mean()
    var = e @ e / n
    for l in range(1, lags + 1):
        var += 2 * (1 - l / (lags + 1)) * (e[l:] @ e[:-l]) / n
    return x.mean() / np.sqrt(var / n)


# ---------- 1. signal quality ----------
summary, cum_ic, win_ic = [], {}, {}
for name, p in preds.items():
    ic = daily_rank_ic(p)
    ok = ic.dropna()
    wins = ok.groupby(ok.index // TEST).mean()
    summary.append(dict(model=name, rank_ic=round(ok.mean(), 4), t_stat=round(nw_t(ok), 1),
                        days_positive=round((ok > 0).mean() * 100), windows_positive=round((wins > 0).mean() * 100)))
    cum_ic[name] = r4(ic.reindex(range(n_test)).fillna(0).cumsum())
    win_ic[name] = r4(wins)

windows = []
for w in range((n_test + TEST - 1) // TEST):
    windows.append(dict(n=w + 1, start=str(dates[test_idx[w * TEST]]),
                        end=str(dates[test_idx[min((w + 1) * TEST - 1, n_test - 1)]])))

# ---------- 2. backtest ----------
def run(score, k, n_drop, every, cost):
    out, hold, since, traded, days = {}, [], 0, 0.0, 0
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
            traded += (nb + ns) / k
            hold, since = new, 0
        out[t] = np.nanmean(Y[t, hold]) - c
        since += 1
        days += 1
    return pd.Series(out), traded / max(days, 1)


def stats(r):
    r = np.asarray(r, dtype=float)
    ann = (1 + r).prod() ** (252 / len(r)) - 1
    vol = r.std() * np.sqrt(252)
    cum = (1 + r).cumprod()
    mdd = (1 - cum / np.maximum.accumulate(cum)).max()
    return dict(ann=ann * 100, vol=vol * 100, sharpe=(r.mean() * 252 - RF) / vol, mdd=mdd * 100)


CONFIGS = [(10, 2, 1), (20, 2, 1), (20, 6, 5), (30, 6, 5)]
rows, curve_cols = [], {}
for name in preds:
    for k, nd, ev in CONFIGS:
        g, turn = run(preds[name], k, nd, ev, 0.0)
        n, _ = run(preds[name], k, nd, ev, 0.0015)
        sg, sn = stats(g.values), stats(n.values)
        rows.append(dict(model=name, rule=f"hold {k} / swap {nd} / every {ev}d",
                         gross=round(sg["ann"], 1), net=round(sn["ann"], 1),
                         sharpe=round(sn["sharpe"], 2), maxdd=round(sn["mdd"], 1),
                         turnover=round(turn * 100, 1)))
        if (k, nd, ev) == (30, 6, 5):
            curve_cols[f"{name} (gross)"] = g
            curve_cols[f"{name} (net 0.15%)"] = n

nifty = pd.read_parquet("data/nifty_index.parquet")
nifty["Date"] = pd.to_datetime(nifty["Date"])
nc = nifty.set_index("Date")["Close"].reindex(pd.to_datetime(dates)).ffill()
df = pd.DataFrame(curve_cols)
df["Equal-weight 105 stocks"] = pd.Series(np.nanmean(Y, axis=1))
df["Nifty 50 (price only)"] = pd.Series((nc.shift(-2) / nc.shift(-1) - 1).values)
df = df.dropna()

for b in ["Equal-weight 105 stocks", "Nifty 50 (price only)"]:
    s = stats(df[b].values)
    rows.append(dict(model=b, rule="buy and hold", gross=round(s["ann"], 1), net=round(s["ann"], 1),
                     sharpe=round(s["sharpe"], 2), maxdd=round(s["mdd"], 1), turnover=0))

equity = (1 + df).cumprod()
curves = dict(dates=[str(dates[i]) for i in df.index],
              series={c: r4(equity[c]) for c in equity.columns})

# ---------- 3. which factors the training windows picked ----------
cnt, n_win, start = Counter(), 0, 0
while start + TRAIN + GAP + VAL + GAP + TEST <= T:
    for j in select_factors(X, Y, start, start + TRAIN, 10):
        cnt[names[j]] += 1
    n_win += 1
    start += TEST
factors = [dict(factor=k, windows=v) for k, v in cnt.most_common(15)]

# ---------- 4. ablation, copied from the Kaggle logs (28-window averages, one run each) ----------
ablation = [
    dict(variant="Full model, seed 0", rank_ic=0.0056, rank_icir=0.0400),
    dict(variant="Full model, seed 1", rank_ic=-0.0014, rank_icir=-0.0093),
    dict(variant="Full model, seed 2", rank_ic=0.0059, rank_icir=0.0402),
    dict(variant="w/o wavelet (D)", rank_ic=0.0022, rank_icir=0.0133),
    dict(variant="fixed wavelet (ours)", rank_ic=0.0040, rank_icir=0.0271),
    dict(variant="w/o temporal (T)", rank_ic=0.0062, rank_icir=0.0437),
    dict(variant="w/o graph (G)", rank_ic=0.0032, rank_icir=0.0205),
    dict(variant="w/o fusion (F)", rank_ic=0.0058, rank_icir=0.0373),
    dict(variant="return head only (w/o Cla)", rank_ic=0.0046, rank_icir=0.0338),
    dict(variant="up/down head only (w/o Reg)", rank_ic=0.0054, rank_icir=0.0350),
]

meta = dict(n_stocks=N, tickers=tickers, first_day=str(dates[0]), last_day=str(dates[-1]),
            test_start=str(dates[test_idx[0]]), test_end=str(dates[test_idx[-1]]),
            test_days=int(n_test), n_windows=n_win, cost_per_side=0.15)

out = dict(meta=meta, summary=summary, windows=windows, win_ic=win_ic,
           cum_ic=dict(dates=[str(dates[i]) for i in test_idx], series=cum_ic),
           strategies=rows, curves=curves, factors=factors, ablation=ablation)
with open("web/data/results.json", "w") as f:
    json.dump(out, f, separators=(",", ":"))

print("saved web/data/results.json,", round(os.path.getsize("web/data/results.json") / 1024), "KB")
print(f"{N} stocks | {n_win} windows | {n_test} test days\n")
print(pd.DataFrame(summary).to_string(index=False))
print("\nTop factors:", ", ".join(f"{f['factor']}:{f['windows']}" for f in factors[:8]))