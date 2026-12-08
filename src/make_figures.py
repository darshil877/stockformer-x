import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

os.makedirs("figures", exist_ok=True)
with open("web/data/results.json", encoding="utf-8") as f:
    D = json.load(f)

plt.rcParams.update({"font.size": 7, "axes.grid": True, "grid.alpha": 0.3})
SIZE = (3.4, 2.4)          # one IEEE column

# ---- Fig 1: cumulative daily RankIC ----
fig, ax = plt.subplots(figsize=SIZE)
dates = pd.to_datetime(D["cum_ic"]["dates"])
for name, v in D["cum_ic"]["series"].items():
    ax.plot(dates, v, label=name, lw=1.0, ls="--" if name.startswith("CLOSE1") else "-")
ax.set_ylabel("Cumulative daily RankIC")
ax.legend(fontsize=5.5, loc="upper left")
fig.tight_layout()
fig.savefig("figures/fig_cum_ic.pdf")
plt.close(fig)

# ---- Fig 2: equity curves after costs (hold 30 / swap 6 / every 5 days) ----
fig, ax = plt.subplots(figsize=SIZE)
dates = pd.to_datetime(D["curves"]["dates"])
for name, v in D["curves"]["series"].items():
    if "(gross)" in name or name.startswith("CLOSE1"):
        continue
    label = name.replace(" (net 0.15%)", "")
    bench = label.startswith(("Equal-weight", "Nifty"))
    ax.plot(dates, v, label=label, lw=1.4 if bench else 0.9, ls="--" if bench else "-")
ax.set_ylabel("Growth of 1.0")
ax.legend(fontsize=5.5, loc="upper left")
fig.tight_layout()
fig.savefig("figures/fig_equity.pdf")
plt.close(fig)

# ---- Fig 3: ablation with seed spread ----
A = D["ablation"]
labels = [a["variant"] for a in A][::-1]
vals = [a["rank_ic"] for a in A][::-1]
cols = ["#d1495b" if l.startswith("Full") else "#8d99ae" for l in labels]
seeds = [a["rank_ic"] for a in A if a["variant"].startswith("Full")]
fig, ax = plt.subplots(figsize=(3.4, 2.8))
ax.barh(labels, vals, color=cols)
ax.axvspan(min(seeds), max(seeds), color="#edae49", alpha=0.25, label="seed spread")
ax.set_xlabel("Mean RankIC (28 windows)")
ax.tick_params(axis="y", labelsize=5.5)
ax.grid(axis="y", visible=False)
ax.legend(fontsize=6, loc="lower right")
fig.tight_layout()
fig.savefig("figures/fig_ablation.pdf")
plt.close(fig)

print("saved:", sorted(os.listdir("figures")))