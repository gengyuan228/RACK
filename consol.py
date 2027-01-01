from __future__ import annotations
import math
import torch
import torch.nn as nn


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = (x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :])
    return torch.cat((-x2, x1), dim=-1)


def _rope_inv(x, cos, sin):
    if cos.dim() == 3:
        cos, sin = (cos.unsqueeze(1), sin.unsqueeze(1))
    return x * cos - _rotate_half(x) * sin


class SlotConsolidator(nn.Module):

    def __init__(
        self, n_layers: int, n_kv_heads: int, head_dim: int, rank: int = 32, attn: bool = True
    ):
        super().__init__()
        self.n_layers = int(n_layers)
        self.n_kv_heads = int(n_kv_heads)
        self.head_dim = int(head_dim)
        self.rank = int(rank)
        self.attn = bool(attn)
        self.d_slot = self.n_kv_heads * self.head_dim
        d_in = 2 * self.d_slot + 1
        self.ln = nn.ModuleList([nn.LayerNorm(d_in) for _ in range(self.n_layers)])
        self.proj = nn.ModuleList([nn.Linear(d_in, self.rank) for _ in range(self.n_layers)])
        if self.attn:
            self.q = nn.ModuleList([nn.Linear(self.rank, self.rank) for _ in range(self.n_layers)])
            self.k = nn.ModuleList([nn.Linear(self.rank, self.rank) for _ in range(self.n_layers)])
            self.v = nn.ModuleList([nn.Linear(self.rank, self.rank) for _ in range(self.n_layers)])
        else:
            self.mlp = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(self.rank, 2 * self.rank),
                        nn.GELU(),
                        nn.Linear(2 * self.rank, self.rank),
                    )
                    for _ in range(self.n_layers)
                ]
            )
        self.out = nn.ModuleList([nn.Linear(self.rank, self.d_slot) for _ in range(self.n_layers)])
        self.nu = nn.Parameter(torch.zeros(()))
        self.diag: dict = {}

    def ordinal(self, M: int, device, dtype=torch.float32) -> torch.Tensor:
        if M <= 1:
            return torch.zeros(M, 1, device=device, dtype=dtype)
        return torch.linspace(0.0, 1.0, M, device=device, dtype=dtype).unsqueeze(-1)

    def features(
        self, l: int, k_layer, v_layer, idx: torch.Tensor, cos_p, sin_p
    ) -> tuple[torch.Tensor, torch.Tensor]:
        M = int(idx.numel())
        kk = k_layer.index_select(1, idx).permute(1, 0, 2).float()
        vv = v_layer.index_select(1, idx).permute(1, 0, 2).float()
        khat = _rope_inv(kk.permute(1, 0, 2).unsqueeze(0), cos_p, sin_p)[0].permute(1, 0, 2)
        f = torch.cat(
            [khat.reshape(M, -1), vv.reshape(M, -1), self.ordinal(M, kk.device, kk.dtype)], dim=-1
        )
        return (f, vv)

    def one(
        self,
        l: int,
        k_layer,
        v_layer,
        idx: torch.Tensor,
        cos_p,
        sin_p,
        nu_scale: float = 1.0,
        diag: bool = False,
    ):
        f, v_sel = self.features(l, k_layer, v_layer, idx, cos_p, sin_p)
        h = self.proj[l](self.ln[l](f))
        if self.attn:
            q, k, v = (self.q[l](h), self.k[l](h), self.v[l](h))
            a = torch.softmax(q.matmul(k.transpose(0, 1)) * self.rank ** (-0.5), dim=-1)
            o = a.matmul(v)
        else:
            o = self.mlp[l](h)
        raw = self.out[l](o).reshape(int(idx.numel()), self.n_kv_heads, self.head_dim)
        vn = v_sel.norm(dim=(1, 2), keepdim=True)
        rn = raw.norm(dim=(1, 2), keepdim=True).clamp_min(1e-06)
        r = raw * (vn / rn) * (self.nu * nu_scale)
        if diag:
            with torch.no_grad():
                self.diag[f"rnorm{l}"] = float(r.norm() / v_sel.norm().clamp_min(1e-06))
                self.diag[f"rnormabs{l}"] = float(r.norm())
                self.diag["nu"] = float(self.nu)
        return r
