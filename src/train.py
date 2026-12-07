import argparse
import time
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from graph import laplacian_pe
from model import StockformerX
from factor_select import select_factors

warnings.filterwarnings("ignore")

p = argparse.ArgumentParser()
p.add_argument("--windows", type=int, default=0)   # 0 = run all windows
p.add_argument("--epochs", type=int, default=30)
p.add_argument("--patience", type=int, default=5)
p.add_argument("--bs", type=int, default=16)
p.add_argument("--lam", type=float, default=2.0)
p.add_argument("--tag", default="sx")
p.add_argument("--k", type=int, default=20)   # how many factors to feed the model (360 = all)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--no_wavelet", action="store_true")
p.add_argument("--fixed_wavelet", action="store_true")
p.add_argument("--no_temporal", action="store_true")
p.add_argument("--no_graph", action="store_true")
p.add_argument("--no_fusion", action="store_true")
p.add_argument("--loss", default="both", choices=["both", "reg", "cla"])
args = p.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", dev)
torch.manual_seed(args.seed)
np.random.seed(args.seed)
W0 = {"both": 0.5, "reg": 1.0, "cla": 0.0}[args.loss]                       # blend weight used for early stopping
WS = {"both": [0, 0.25, 0.5, 0.75, 1], "reg": [1], "cla": [0]}[args.loss]   # blend weights allowed

d = np.load("data/dataset.npz")
T, N, FD = d["X"].shape
dates = d["dates"]
T1 = 20
Y1 = d["y_ret"][:, :, 0]  
YD = d["y_ret"] - np.nanmean(d["y_ret"], axis=1, keepdims=True)   # remove the market-wide move each day                  # raw next-day return, used for IC
X = torch.tensor(d["X"]).float().to(dev)
RET = torch.tensor(np.nan_to_num(d["ret"]) / 0.02).float().clamp(-5, 5).to(dev)
TRD = torch.tensor(np.nan_to_num(d["trend"])).float().to(dev)
M = torch.tensor(~np.isnan(d["y_ret"])).float().to(dev)
YR = torch.tensor(np.nan_to_num(YD) / 0.02).float().clamp(-5, 5).to(dev)
YT = torch.tensor((np.nan_to_num(YD) > 0).astype("float32")).to(dev)
ar = torch.arange(T1, device=dev)
SEL = torch.arange(FD, device=dev)                       # columns the model sees; updated per window
XNP, YNP = d["X"], d["y_ret"][:, :, 0]                   # numpy copies, loaded once


def batch(ts):
    ts = torch.as_tensor(np.asarray(ts), device=dev)
    idx = ts[:, None] - (T1 - 1) + ar                       # [B, T1] day indices
    return (X[idx][..., SEL], RET[idx], TRD[idx], idx % 252,
            YR[ts].permute(0, 2, 1), YT[ts].permute(0, 2, 1), M[ts].permute(0, 2, 1))


def loss_fn(o, yr, yt, m, lam):
    msum = m.sum().clamp(min=1)
    ybar = (yr * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp(min=1)
    ybt = (ybar > 0).float().expand_as(yt)
    ybar = ybar.expand_as(yr)
    reg = ((o["reg"] - yr).abs() * m).sum() / msum + ((o["reg_l"] - ybar).abs() * m).sum() / msum
    bce = lambda a, b: (F.binary_cross_entropy_with_logits(a, b, reduction="none") * m).sum() / msum
    cla = bce(o["cla"], yt) + bce(o["cla_l"], ybt)
    if args.loss == "reg":
        return reg
    if args.loss == "cla":
        return lam * cla
    return reg + lam * cla


@torch.no_grad()
def predict(model, ts, eig):
    model.eval()
    R, C = [], []
    for i in range(0, len(ts), 64):
        x, r, tr, sl, *_ = batch(ts[i:i + 64])
        o = model(x, r, tr, sl, eig)
        R.append(o["reg"][:, 0].cpu())
        C.append(o["cla"][:, 0].cpu())
    return torch.cat(R).numpy(), torch.cat(C).numpy()      # each [days, N]


def ic(pred, y, rank=False):
    a, b = pd.DataFrame(pred), pd.DataFrame(y)
    if rank:
        a, b = a.rank(axis=1), b.rank(axis=1)
    return a.corrwith(b, axis=1).dropna()


def cs(a):                                                  # per-day z-score across stocks
    return (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-8)


def blend(pr, pc, w):
    return w * cs(pr) + (1 - w) * cs(pc)


TRAIN, VAL, TEST, GAP = 486, 81, 81, 3
all_pred = np.full((T, N), np.nan, dtype="float32")
rows, start, w_i = [], 0, 0

while start + TRAIN + GAP + VAL + GAP + TEST <= T:
    if args.windows and w_i >= args.windows:
        break
    t0 = time.time()
    tr = (start, start + TRAIN)
    va = (tr[1] + GAP, tr[1] + GAP + VAL)
    te = (va[1] + GAP, va[1] + GAP + TEST)
    tr_ts = np.arange(max(tr[0], T1 - 1), tr[1])
    va_ts = np.arange(*va)
    te_ts = np.arange(*te)

    eig = torch.tensor(laplacian_pe(np.nan_to_num(d["ret"][tr[0]:tr[1]]))).to(dev)
    SEL = torch.tensor(select_factors(XNP, YNP, tr[0], tr[1], args.k), device=dev)   # training days only
    model = StockformerX(n_feat=len(SEL), eig_dim=eig.shape[1],
                         use_wavelet=not args.no_wavelet, learnable_wavelet=not args.fixed_wavelet,
                         use_temporal=not args.no_temporal, use_graph=not args.no_graph,
                         use_fusion=not args.no_fusion).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)

    best, best_state, bad = -9.0, None, 0
    for ep in range(args.epochs):
        model.train()
        perm = np.random.permutation(tr_ts)
        for i in range(0, len(perm), args.bs):
            x, r, trd, sl, yr, yt, m = batch(perm[i:i + args.bs])
            loss = loss_fn(model(x, r, trd, sl, eig), yr, yt, m, args.lam)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        pr, pc = predict(model, va_ts, eig)
        score = ic(blend(pr, pc, W0), Y1[va_ts]).mean()
        if score > best:
            best, bad = score, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)

    # choose the blend weight on VALIDATION data only
    pr, pc = predict(model, va_ts, eig)
    w_best = max(WS, key=lambda w: ic(blend(pr, pc, w), Y1[va_ts]).mean())

    pr, pc = predict(model, te_ts, eig)
    score = blend(pr, pc, w_best)
    all_pred[te[0]:te[1]] = score
    ytest = Y1[te[0]:te[1]]
    i_, r_ = ic(score, ytest), ic(score, ytest, rank=True)
    yd = YD[te[0]:te[1], :, 0]
    ok = ~np.isnan(yd)
    acc = (np.sign(pc[ok]) == np.sign(yd[ok])).mean() * 100   # "beats the market average" accuracy

    rows.append(dict(window=w_i + 1, test_start=dates[te[0]], test_end=dates[te[1] - 1],
                     IC=i_.mean(), RankIC=r_.mean(), ICIR=i_.mean() / i_.std(),
                     RankICIR=r_.mean() / r_.std(), DirAcc=acc, blend_w=w_best, epochs=ep + 1))
    print(f"window {w_i+1:2d} {dates[te[0]]}->{dates[te[1]-1]}  IC={i_.mean():+.4f}  "
          f"RankIC={r_.mean():+.4f}  Acc={acc:.1f}%  w={w_best}  ep={ep+1}  {time.time()-t0:.0f}s")
    start += TEST
    w_i += 1

res = pd.DataFrame(rows)
res.to_csv(f"results/{args.tag}_windows.csv", index=False)
np.save(f"results/{args.tag}_pred.npy", all_pred)

cols = ["IC", "RankIC", "ICIR", "RankICIR", "DirAcc"]
base = pd.read_csv("results/lgbm_windows.csv").head(len(res))
print(f"\n=== Average over the same {len(res)} windows ===")
print(pd.DataFrame({"Stockformer-X": res[cols].mean(), "LightGBM": base[cols].mean()}).round(4))