import torch
import torch.nn as nn
import torch.nn.functional as F
from wavelet import CausalLearnableWavelet


class TemporalAttention(nn.Module):
    """Each stock attends over its own past days."""
    def __init__(self, d, heads, drop):
        super().__init__()
        self.att = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):                                  # x: [B, T, N, D]
        B, T, N, D = x.shape
        z = x.permute(0, 2, 1, 3).reshape(B * N, T, D)
        o, _ = self.att(z, z, z, need_weights=False)
        z = self.norm(z + o)
        return z.reshape(B, N, T, D).permute(0, 2, 1, 3)


class DilatedCausalConv(nn.Module):
    """Local pattern finder; each day only sees itself and earlier days."""
    def __init__(self, d, dilation, drop, kernel=2):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(d, d, kernel, dilation=dilation)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(drop)

    def forward(self, x):                                  # x: [B, T, N, D]
        B, T, N, D = x.shape
        z = x.permute(0, 2, 3, 1).reshape(B * N, D, T)
        z = F.relu(self.conv(F.pad(z, (self.pad, 0))))
        z = z.reshape(B, N, D, T).permute(0, 3, 1, 2)
        return self.norm(x + self.drop(z))


class StockAttention(nn.Module):
    """On each day, stocks attend to each other (graph attention with embeddings)."""
    def __init__(self, d, heads, drop):
        super().__init__()
        self.att = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.norm = nn.LayerNorm(d)

    def forward(self, x, emb):                             # both [B, T, N, D]
        B, T, N, D = x.shape
        z = (x + emb).reshape(B * T, N, D)
        o, _ = self.att(z, z, z, need_weights=False)
        z = self.norm(z + o)
        return z.reshape(B, T, N, D)


class EncoderLayer(nn.Module):
    def __init__(self, d, heads, drop, dilation, use_temporal=True):
        super().__init__()
        self.use_temporal = use_temporal
        self.tatt = TemporalAttention(d, heads, drop)
        self.conv = DilatedCausalConv(d, dilation, drop)
        self.gat_l = StockAttention(d, heads, drop)
        self.gat_h = StockAttention(d, heads, drop)

    def forward(self, xl, xh, emb):
        if self.use_temporal:
            xl, xh = self.tatt(xl), self.conv(xh)
        return self.gat_l(xl, emb), self.gat_h(xh, emb)

class FusionDecoder(nn.Module):
    def __init__(self, d, heads, drop, t_in, t_out, use_fusion=True):
        super().__init__()
        self.use_fusion = use_fusion
        self.pred_l = nn.Linear(t_in, t_out)
        self.pred_h = nn.Linear(t_in, t_out)
        self.att_ll = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.att_lh = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.reg = nn.Linear(d, 1)       # return head
        self.cla = nn.Linear(d, 1)       # up/down head (a logit)
        self.reg_l = nn.Linear(d, 1)     # auxiliary heads on the low-frequency stream
        self.cla_l = nn.Linear(d, 1)

    def _predict(self, lin, x):          # [B,T1,N,D] -> [B*N, T2, D]
        B, T, N, D = x.shape
        y = lin(x.permute(0, 2, 3, 1))   # [B, N, D, T2]
        return y.permute(0, 1, 3, 2).reshape(B * N, -1, D), B, N

    def forward(self, xl, xh):
        yl, B, N = self._predict(self.pred_l, xl)
        yh, _, _ = self._predict(self.pred_h, xh)
        if self.use_fusion:
            fused = self.att_ll(yl, yl, yl, need_weights=False)[0] \
                  + self.att_lh(yl, yh, yh, need_weights=False)[0]   # low stream is the query
            f = self.norm(fused + yl)
        else:
            f = self.norm(yl + yh)                                   # plain addition instead

        def out(head, z):                # [B*N, T2, D] -> [B, T2, N]
            return head(z).squeeze(-1).reshape(B, N, -1).permute(0, 2, 1)

        return {"reg": out(self.reg, f), "cla": out(self.cla, f),
                "reg_l": out(self.reg_l, yl), "cla_l": out(self.cla_l, yl)}

class StockformerX(nn.Module):
    def __init__(self, n_feat=360, d=64, heads=4, layers=2, drop=0.2,
                 t_in=20, t_out=2, n_slots=252, eig_dim=16, learnable_wavelet=True,
                 use_wavelet=True, use_temporal=True, use_graph=True, use_fusion=True):
        super().__init__()
        self.use_wavelet, self.use_graph = use_wavelet, use_graph
        self.wavelet = CausalLearnableWavelet(learnable=learnable_wavelet)
        self.in_l = nn.Linear(n_feat + 2, d)
        self.in_h = nn.Linear(n_feat + 2, d)
        self.spa = nn.Linear(eig_dim, d)
        self.tem = nn.Embedding(n_slots, d)
        self.layers = nn.ModuleList(
            [EncoderLayer(d, heads, drop, dilation=2 ** i, use_temporal=use_temporal)
             for i in range(layers)])
        self.dec = FusionDecoder(d, heads, drop, t_in, t_out, use_fusion=use_fusion)

    def forward(self, x, ret, trend, slot, eig):
        if self.use_wavelet:
            low, high = self.wavelet(ret)
        else:
            low, high = ret, ret                  # ablation: both streams see the raw return
        xl = self.in_l(torch.cat([low.unsqueeze(-1), trend.unsqueeze(-1), x], -1))
        xh = self.in_h(torch.cat([high.unsqueeze(-1), trend.unsqueeze(-1), x], -1))
        emb = self.spa(eig)[None, None] + self.tem(slot)[:, :, None, :]
        if not self.use_graph:
            emb = torch.zeros_like(emb)           # ablation: no graph / time-slot embeddings
        for layer in self.layers:
            xl, xh = layer(xl, xh, emb)
        return self.dec(xl, xh)