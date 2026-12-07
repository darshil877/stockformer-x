import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

RF = 0.065                                   # risk-free rate for Sharpe (approx. Indian T-bill)
COSTS = [0.0, 0.001, 0.0015]                 # cost per side: 0%, 0.10%, 0.15%
CONFIGS = [(10, 2, 1), (20, 2, 1), (20, 6, 5), (30, 6, 5)]   # (stocks held, replaced per rebalance, rebalance every N days)

d = np.load("data/dataset.npz")
X, names, dates = d["X"], list(d["factor_names"]), d["dates"]
VALID = d["valid"]
Y = d["y_ret"][:, :, 0]                      # return from close(t+1) to close(t+2)
T, N = Y.shape

scores = {
    "IC-filter composite": np.load("results/icf_pred.npy"),
    "LightGBM": np.load("results/lgbm_pred.npy"),
    "Ridge": np.load("results/ridge_pred.npy"),
    "Stockformer-X (k=20)": np.load("results/sx_k20_pred.npy"),
}
mask = ~np.isnan(scores["IC-filter composite"]).all(axis=1)    # out-of-sample test days
scores["CLOSE1 (hand-picked)"] = np.where(mask[:, None], X[:, :, names.index("CLOSE1")], np.nan)
for k, v in scores.items():
    assert v.shape == Y.shape, f"{k}: shape {v.shape} != {Y.shape} -> rerun that baseline"


def run(score, k, n_drop, every, cost):
    rets, traded, days = [], 0.0, 0
    hold, since = [], 0
    for t in range(T):
        s = score[t]
        if np.isnan(s).all() or np.isnan(Y[t]).all():
            hold, since = [], 0
            continue
            s = np.where(VALID[t], np.nan_to_num(s, nan=-1e9), -1e9)   # never buy a stock that isn't ready
        c = 0.0
        if not hold or since >= every:
            order = list(np.argsort(-s))
            if not hold:
                new, nb, ns = order[:k], k, 0
            else:
                ranked = sorted(hold, key=lambda i: -s[i])
                keep = ranked[:k - n_drop]                              # sell the n_drop worst holdings
                fill = [i for i in order if i not in hold][:n_drop]     # buy the best stocks not held
                new = keep + fill
                nb, ns = len(set(new) - set(hold)), len(set(hold) - set(new))
            c = (nb + ns) / k * cost
            traded += (nb + ns) / k
            hold, since = new, 0
        rets.append(np.nanmean(Y[t, hold]) - c)
        since += 1
        days += 1
    return np.array(rets), traded / days


def stats(r):
    ann = (1 + r).prod() ** (252 / len(r)) - 1
    vol = r.std() * np.sqrt(252)
    cum = (1 + r).cumprod()
    mdd = (1 - cum / np.maximum.accumulate(cum)).max()
    return ann * 100, vol * 100, (r.mean() * 252 - RF) / vol, mdd * 100


rows = []
for name, sc in scores.items():
    for k, nd, ev in CONFIGS:
        out = {c: run(sc, k, nd, ev, c) for c in COSTS}
        g, n10, n15 = (stats(out[c][0]) for c in COSTS)
        rows.append({"model": name, "rule": f"hold{k}/drop{nd}/every{ev}d",
                     "Gross%": g[0], "Net@0.10%": n10[0], "Net@0.15%": n15[0],
                     "Sharpe@0.15%": n15[2], "MaxDD@0.15%": n15[3],
                     "Traded%/day": out[0.0][1] * 100})

# ---- benchmarks, same days and same timing ----
nifty = pd.read_parquet("data/nifty_index.parquet")
nifty["Date"] = pd.to_datetime(nifty["Date"])
nc = nifty.set_index("Date")["Close"].reindex(pd.to_datetime(dates)).ffill()
bench_nifty = (nc.shift(-2) / nc.shift(-1) - 1).values
bench_eq = np.nanmean(Y, axis=1)

print(f"Test days: {mask.sum()}   (benchmarks cover the same days)\n")
print("Benchmarks:")
for label, b in [("Nifty 50 index (price only)", bench_nifty), ("Equal-weight 97 stocks (survivorship-biased)", bench_eq)]:
    b = b[mask]
    b = b[~np.isnan(b)]
    a, v, sh, dd = stats(b)
    print(f"  {label:48s} AnnRet={a:5.1f}%  Vol={v:4.1f}%  Sharpe={sh:+.2f}  MaxDD={dd:4.1f}%")

print("\nStrategies (annualised return %, gross = before costs):\n")
print(pd.DataFrame(rows).round(2).to_string(index=False))