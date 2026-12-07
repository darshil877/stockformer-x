import numpy as np
import pandas as pd

cols = ["IC", "RankIC", "ICIR", "RankICIR", "DirAcc"]
sx = pd.read_csv("results/sx_k20_windows.csv")
lg = pd.read_csv("results/lgbm_windows.csv").head(len(sx))

print(f"Windows: {len(sx)}\n")
print(pd.DataFrame({"Stockformer-X (k=20)": sx[cols].mean(), "LightGBM": lg[cols].mean()}).round(4))

r = sx["RankIC"]
print(f"\nStockformer-X RankIC: mean={r.mean():+.4f}  windows positive={(r > 0).mean() * 100:.0f}%"
      f"  t-stat across windows={r.mean() / (r.std() / np.sqrt(len(r))):+.1f}")
diff = sx["RankIC"] - lg["RankIC"]
print(f"vs LightGBM: mean diff={diff.mean():+.4f}  t-stat={diff.mean() / (diff.std() / np.sqrt(len(diff))):+.1f}")
print("\nReturn head vs up/down head chosen (w=1 means return head):")
print(sx["blend_w"].value_counts().sort_index().to_string())
print("average epochs before early stop:", round(sx["epochs"].mean(), 1))