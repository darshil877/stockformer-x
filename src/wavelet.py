import numpy as np
import pywt
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalLearnableWavelet(nn.Module):
    """Splits a return series into low and high frequency parts.
    Each output day depends ONLY on that day and earlier days (no future leakage).
    Filter weights start as a classic wavelet (db4) and are trainable."""

    def __init__(self, wavelet="db4", learnable=True):
        super().__init__()
        w = pywt.Wavelet(wavelet)
        lo = np.array(w.dec_lo[::-1], dtype="float32") / np.sqrt(2)  # smoothing filter
        hi = np.array(w.dec_hi[::-1], dtype="float32")               # detail/shock filter
        self.K = len(lo)
        weight = torch.tensor(np.stack([lo, hi]), dtype=torch.float32)[:, None, :]  # [2, 1, K]
        self.weight = nn.Parameter(weight, requires_grad=learnable)

    def forward(self, r):                      # r: [batch, days, stocks]
        B, T, N = r.shape
        x = r.permute(0, 2, 1).reshape(B * N, 1, T)
        x = F.pad(x, (self.K - 1, 0))          # pad on the LEFT only => causal
        out = F.conv1d(x, self.weight)         # [B*N, 2, T]
        out = out.reshape(B, N, 2, T).permute(2, 0, 3, 1)   # [2, B, T, N]
        return out[0], out[1]                  # low, high (same length as input)