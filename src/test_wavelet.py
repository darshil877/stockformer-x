import torch
from wavelet import CausalLearnableWavelet

m = CausalLearnableWavelet()
r = torch.randn(2, 20, 5)            # 2 samples, 20 days, 5 stocks
lo, hi = m(r)
print("output shapes:", lo.shape, hi.shape)

r2 = r.clone()
r2[:, 15:, :] += 10                  # change days 15..19 (the "future")
lo2, hi2 = m(r2)

print("past unchanged (low): ", torch.allclose(lo[:, :15], lo2[:, :15]))
print("past unchanged (high):", torch.allclose(hi[:, :15], hi2[:, :15]))
print("future did change:    ", not torch.allclose(lo[:, 15:], lo2[:, 15:]))