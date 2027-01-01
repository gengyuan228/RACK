from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class GistQuery(nn.Module):

    def __init__(
        self,
        n_mem: int,
        d: int,
        n_heads: int = 8,
        mlp_ratio: float = 4.0,
        qtemp: int = 0,
        qgain: float = 6.0,
        resid: int = 0,
        renorm: int = 0,
    ):
        super().__init__()
        self.n_mem, self.d, self.n_heads = (int(n_mem), int(d), int(n_heads))
        self.qtemp = int(qtemp)
        self.resid = int(resid)
        self.renorm = int(renorm)
        self.q = nn.Parameter(torch.zeros(self.n_mem, self.d))
        self.ln1 = nn.LayerNorm(self.d)
        self.ln2 = nn.LayerNorm(self.d)
        self.mha = nn.MultiheadAttention(self.d, self.n_heads, batch_first=True)
        nn.init.zeros_(self.mha.out_proj.weight)
        nn.init.zeros_(self.mha.out_proj.bias)
        hid = max(int(self.d * float(mlp_ratio)), 1)
        self.mlp = nn.Sequential(nn.Linear(self.d, hid), nn.GELU(), nn.Linear(hid, self.d))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.out_proj = nn.Linear(self.d, self.d)
        with torch.no_grad():
            self.out_proj.weight.copy_(torch.eye(self.d))
            self.out_proj.bias.zero_()
        self.ready = False
        self.zchecked = False
        self.zdiff = float("nan")
        self.aux_loss = None
        self.q_gain = nn.Parameter(torch.tensor(float(qgain))) if self.qtemp else None
        if self.resid:
            self.gamma = nn.Parameter(torch.zeros(self.n_mem))
            self.ln_delta = nn.LayerNorm(self.d)
            g = torch.Generator().manual_seed(1234)
            self.register_buffer(
                "seed",
                torch.randn(self.n_mem, self.d, generator=g) / math.sqrt(self.d),
                persistent=False,
            )
        self.diag = {}

    def init_queries(self, h_fps: torch.Tensor):
        with torch.no_grad():
            if h_fps.shape != self.q.shape:
                raise ValueError(f"gist: h_fps {tuple(h_fps.shape)} != q {tuple(self.q.shape)}")
            self.q.copy_(h_fps.detach().to(device=self.q.device, dtype=self.q.dtype))
        self.ready = True

    def forward(self, h: torch.Tensor, h_fps: torch.Tensor | None = None) -> torch.Tensor:
        if not self.ready:
            if h_fps is None:
                raise ValueError("GistQuery needs h_fps for its warm start")
            self.init_queries(h_fps)
        hf = h if h.dtype == self.q.dtype else h.to(self.q.dtype)
        base = self.q.unsqueeze(0)
        q = self.ln1(base)
        if self.qtemp:
            hs = hf.norm(dim=-1).mean().clamp_min(1e-06)
            q = q * (self.q_gain / hs)
        a, _ = self.mha(q, hf, hf, need_weights=False)
        if self.resid:
            b = a + self.mlp(self.ln2(base + a))
            b = self.out_proj(b)
            st = torch.tanh(self.ln_delta(b) + self.seed.unsqueeze(0))
            st = st / st.norm(dim=-1, keepdim=True).clamp_min(1e-06)
            z = base + self.gamma.view(1, -1, 1) * st * base.norm(dim=-1, keepdim=True)
            z = z[0]
        else:
            z = base + a
            z = z + self.mlp(self.ln2(z))
            z = self.out_proj(z)[0]
        if not self.zchecked:
            ref = h_fps if h_fps is not None else self.q
            with torch.no_grad():
                self.zdiff = float((z.float() - ref.float()).abs().max())
            self.zchecked = True
        ratio = 1.0
        if self.renorm:
            ref_n = (h_fps if h_fps is not None else self.q).norm(dim=-1).mean()
            with torch.no_grad():
                ratio = float(z.detach().norm(dim=-1).mean() / ref_n.clamp_min(1e-06))
            z = z * (ref_n / z.norm(dim=-1, keepdim=True).clamp_min(1e-06))
        zc = F.normalize(z.float(), dim=-1)
        cm = zc @ zc.T
        m = cm.shape[0]
        self.aux_loss = (cm.pow(2).sum() - cm.diagonal().pow(2).sum()) / max(m * (m - 1), 1)
        with torch.no_grad():
            self.diag["gist"] = 1.0
            self.diag["zdiff"] = self.zdiff
            self.diag["zcos"] = float((cm.sum() - cm.diagonal().sum()) / max(m * (m - 1), 1))
            self.diag["div"] = float(self.aux_loss)
            self.diag["znorm_ratio"] = ratio
            self.diag["znorm"] = float(z.detach().norm(dim=-1).mean())
        return z


def build_gist_slots(model, z: torch.Tensor, S: int) -> list[tuple]:
    from paged_kv import KVPager

    n = int(z.shape[1])
    p = KVPager(model)
    p.logical_pos = int(S)
    try:
        p.inject_memory(z, label="gist")
        slots = []
        for layer in p.cache.layers:
            k = layer.keys[0][:, :n, :].permute(1, 0, 2).float()
            v = layer.values[0][:, :n, :].permute(1, 0, 2).float()
            slots.append((k, v))
    finally:
        p.close()
    return slots
