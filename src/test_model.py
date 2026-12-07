import numpy as np
import torch
from graph import laplacian_pe
from model import StockformerX

d = np.load("data/dataset.npz")
T1 = 20

x = torch.tensor(d["X"][:T1]).float()[None]                                    # [1,20,N,360]
ret = torch.tensor(np.nan_to_num(d["ret"][:T1]) / 0.02).float().clamp(-5, 5)[None]
trend = torch.tensor(np.nan_to_num(d["trend"][:T1])).float()[None]
slot = (torch.arange(T1) % 252)[None]
eig = torch.tensor(laplacian_pe(np.nan_to_num(d["ret"][:486])))                # training days only

model = StockformerX(eig_dim=eig.shape[1])
print("parameters:", sum(p.numel() for p in model.parameters()))

out = model(x, ret, trend, slot, eig)
for k, v in out.items():
    print(k, tuple(v.shape))

loss = sum(v.abs().mean() for v in out.values())   # dummy loss, just to test backprop
loss.backward()
print("backward pass OK")