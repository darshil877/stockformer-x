import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

K, N_DROP = 10, 2                      # hold 10 stocks, replace the 2 worst each day
RF = 0.065                             # risk-free rate for Sharpe (approx. Indian T-bill)
COSTS = [0.0, 0.0005, 0.001, 0.0015]   # cost per side: 0%, 0.05%, 0.10%, 0.15%
MAIN_COST = 0.0015

d = np.load("data/dataset.npz")
X, names = d["X"], list(d["factor_names"])
Y = d["y_ret"][:, :, 0]                # return from close(t+1) to close(t+2)

ridge = np.load("results/ridge_pred.npy")
mask = ~np.isnan(ridge).all(axis=1)    # the out-of-sample test days
scores = {
    "CLOSE1 only": np.where(mask[:, None], X[:, :, names.index("CLOSE1")], np.nan),
    "Ridge": ridge,
    "LightGBM": np.load("results/lgbm_pred.npy"),
    "Stockformer-X": np.load("results/sx_pred.npy"),
}


def run(score, k, n_drop, cost):
    rets, bought_tot, days = [], 0, 0
    hold = set()
    for t in range(len(score)):
        s = score[t]
        if np.isnan(s).all() or np.isnan(Y[t]).all():
            hold = set()               # gap between test windows: start fresh
            continue
        s = np.nan_to_num(s, nan=-1e9)
        order = list(np.argsort(-s))
        if not hold:
            new, bought, sold = set(order[:k]), k, 0
        else:
            ranked = sorted(hold, key=lambda i: -s[i])
            keep = set(ranked[:k - n_drop])                       # drop the worst n_drop holdings
            fill = [i for i in order if i not in hold][:n_drop]   # buy best stocks not already held
            new = keep | set(fill)
            bought, sold = len(new - hold), len(hold - new)
        rets.append(np.nanmean(Y[t, list(new)]) - (bought + sold) / k * cost)
        bought_tot += bought
        days += 1
        hold = new
    return np.array(rets), bought_tot / max(days, 1) / k


def stats(r):
    ann = (1 + r).prod() ** (252 / len(r)) - 1
    vol = r.std() * np.sqrt(252)
    sharpe = (r.mean() * 252 - RF) / vol
    cum = (1 + r).cumprod()
    mdd = (1 - cum / np.maximum.accumulate(cum)).max()
    return ann * 100, vol * 100, sharpe, mdd * 100


sweep, detail = {}, {}
for name, sc in scores.items():
    sweep[name] = {}
    for c in COSTS:
        r, turn = run(sc, K, N_DROP, c)
        sweep[name][f"{c*100:.2f}%/side"] = stats(r)[0]
        if c == MAIN_COST:
            detail[name] = dict(zip(["AnnRet%", "Vol%", "Sharpe", "MaxDD%"], stats(r)), Turnover=turn)

bench = np.nanmean(Y[mask], axis=1)
b = stats(bench)
sweep["Equal-weight 30 (no cost)"] = {f"{c*100:.2f}%/side": b[0] for c in COSTS}
detail["Equal-weight 30 (no cost)"] = dict(zip(["AnnRet%", "Vol%", "Sharpe", "MaxDD%"], b), Turnover=np.nan)

print(f"Test days: {mask.sum()}   |   top-{K}, drop {N_DROP}/day\n")
print("Annualised return (%) at different trading costs:\n")
print(pd.DataFrame(sweep).T.round(1))
print(f"\nFull metrics at {MAIN_COST*100:.2f}% cost per side:\n")
print(pd.DataFrame(detail).T.round(2))