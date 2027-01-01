from __future__ import annotations
import argparse
import json
import math
import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from transformers import DynamicCache
except ImportError:
    from transformers.cache_utils import DynamicCache


class RoundIdentity(nn.Module):

    def __init__(self, d_model: int, n_feat: int = 32):
        super().__init__()
        self.n_feat = n_feat
        self.mlp = nn.Sequential(nn.Linear(n_feat, d_model), nn.SiLU(), nn.Linear(d_model, d_model))

    def forward(self, round_idx: int | torch.Tensor, device, dtype) -> torch.Tensor:
        r = torch.as_tensor(round_idx, dtype=torch.float32, device=device).reshape(-1, 1)
        i = torch.arange(self.n_feat, device=device, dtype=torch.float32)
        freq = torch.exp(-math.log(10000.0) * (i // 2) * 2.0 / self.n_feat)
        ang = r * freq
        feat = torch.where((i % 2 == 0).expand_as(ang), torch.sin(ang), torch.cos(ang))
        w = self.mlp[0].weight
        return self.mlp(feat.to(w.dtype)).to(dtype)


class Consolidator(nn.Module):

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        n_mem: int = 32,
        n_layers: int = 1,
        dropout: float = 0.0,
        init_scale: float = 0.02,
        use_frame: bool = True,
        ident_mode: str = "norm_add",
        mem_mode: str = "free",
        kv_source: str = "hidden",
    ):
        super().__init__()
        self.n_mem = n_mem
        self.d_model = d_model
        self.query = nn.Parameter(torch.randn(1, n_mem, d_model) * 0.02)
        self.ident = RoundIdentity(d_model)
        self.ident_mode = ident_mode
        self.ln_id = nn.LayerNorm(d_model)
        self.ident_gate = nn.Parameter(torch.tensor(1.0))
        self.ln_q = nn.LayerNorm(d_model)
        self.ln_kv = nn.LayerNorm(d_model)
        self.layers = nn.ModuleList(
            [
                nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
                for _ in range(n_layers)
            ]
        )
        self.ln_post = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.to_embed = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model))
        with torch.no_grad():
            self.to_embed[1].weight.copy_(torch.eye(d_model))
            self.to_embed[1].bias.zero_()
        self.log_scale = nn.Parameter(torch.tensor(math.log(max(init_scale, 1e-06))))
        self.note_gain = nn.Parameter(torch.tensor(20.0))
        self.mem_mode = mem_mode
        self.kv_source = kv_source
        self.use_frame = use_frame
        if use_frame:
            self.frame = nn.Parameter(torch.randn(2, d_model) * 0.02)

    def set_embed(self, emb):
        if not hasattr(self, "_emb_box"):
            self._emb_box = []
        self._emb_box[:] = [emb]
        return self

    def _kv_stream(self, hidden, ids):
        h = hidden.unsqueeze(0)
        if self.kv_source == "hidden" or ids is None:
            return h
        box = getattr(self, "_emb_box", None)
        if not box:
            return h
        e = box[0](ids).to(h.dtype)
        if self.kv_source == "embed":
            return e
        return torch.cat([e, h], dim=1)

    def forward(
        self, hidden: torch.Tensor, round_idx: int, ids=None, kv_owner=None
    ) -> torch.Tensor:
        h = hidden.unsqueeze(0)
        kv = self.ln_kv(self._kv_stream(hidden, ids))
        q_bank = self.ln_q(self.query)
        if self.ident_mode == "none":
            q = q_bank
        else:
            idv = self.ident(round_idx, hidden.device, hidden.dtype)
            if self.ident_mode == "norm_add":
                idv = self.ln_id(idv)
                q = q_bank + self.ident_gate.tanh() * idv.unsqueeze(1)
            else:
                q = self.ln_q(self.query + idv.unsqueeze(1))
        z = q
        for attn, ln in zip(self.layers, self.ln_post):
            a, _ = attn(z, kv, kv, need_weights=False)
            z = ln(z + a)
        if self.out_mode == "pointer":
            e = self._emb_box[0](ids).to(z.dtype)
            h = self.ln_ptr(e)[0]
            qq = self.ln_ptr(self.pointer_q)[0]
            sc = h @ qq.T / self.d_model**0.5
            if int(round_idx) == 0:
                self._pos_logits_all = []
            self._pos_logits_all.append(sc)
            pick = sc.argmax(0)
            self._sel_ids = ids[0][pick].detach()
            hard = e[0, pick]
            soft = sc.softmax(0).T @ e[0]
            z = (hard + (soft - soft.detach())).unsqueeze(0)
            if self.use_frame:
                z = torch.cat([self.frame[:1].unsqueeze(0), z, self.frame[1:].unsqueeze(0)], dim=1)
            return z
        out = self.to_embed(z)
        if self.mem_mode == "rms":
            out = out / out.pow(2).mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
        out = out * self.log_scale.exp()
        if self.use_frame:
            fr = self.frame.unsqueeze(0)
            if self.mem_mode == "rms":
                fr = fr / fr.pow(2).mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
            fr = fr * self.log_scale.exp()
            out = torch.cat([fr[:, :1], out, fr[:, 1:]], dim=1)
        return out

    @staticmethod
    def diversity_loss(z: torch.Tensor) -> torch.Tensor:
        m = z[0, 1:-1].float()
        m = m - m.mean(0, keepdim=True)
        m = m / m.norm(dim=-1, keepdim=True).clamp_min(1e-08)
        c = m @ m.T
        off = c - torch.diag_embed(torch.diagonal(c))
        return off.mean()

    def note_logits(
        self, z: torch.Tensor, emb_weight: torch.Tensor, temp: float = 1.0
    ) -> torch.Tensor:
        m = z[:, 1:-1].float()
        m = m / m.norm(dim=-1, keepdim=True).clamp_min(1e-08)
        e = emb_weight.float()
        e = e / e.norm(dim=-1, keepdim=True).clamp_min(1e-06)
        return m @ e.T * self.note_gain / max(temp, 1e-06)

    @torch.no_grad()
    def block_effrank(self, z: torch.Tensor) -> float:
        m = z[0, 1:-1].float()
        m = m - m.mean(0, keepdim=True)
        s = torch.linalg.svdvals(m)
        p = s.pow(2) / s.pow(2).sum().clamp_min(1e-12)
        return float(torch.exp(-(p * (p + 1e-12).log()).sum()))

    @torch.no_grad()
    def snap_to_vocab(
        self, z: torch.Tensor, emb_weight: torch.Tensor, chunk: int = 8192
    ) -> torch.Tensor:
        out = z.clone()
        m = z[0, 1:-1].float()
        m = m / m.norm(dim=-1, keepdim=True).clamp_min(1e-08)
        e = emb_weight.float()
        e = e / e.norm(dim=-1, keepdim=True).clamp_min(1e-06)
        best = torch.zeros(m.shape[0], dtype=torch.long, device=m.device)
        bv = torch.full((m.shape[0],), -2.0, device=m.device)
        for s in range(0, e.shape[0], chunk):
            sim = m @ e[s : s + chunk].T
            v, i = sim.max(dim=1)
            upd = v > bv
            bv = torch.where(upd, v, bv)
            best = torch.where(upd, i + s, best)
        self._snap_ids = best.detach()
        out[0, 1:-1] = emb_weight[best].to(z.dtype)
        return out


class SelectorConsolidator(Consolidator):

    def __init__(
        self,
        d_model,
        n_heads=8,
        n_mem=32,
        init_scale=0.02,
        dropout=0.0,
        use_frame=True,
        ident_mode="norm_add",
        mem_mode="free",
        n_layers=1,
        ffn_mult=4,
        sel_mode="learn",
        **kw,
    ):
        nn.Module.__init__(self)
        self.d_model = d_model
        self.n_mem = n_mem
        self.use_frame = use_frame
        self.ident_mode = ident_mode
        self.mem_mode = "free"
        self.kv_source = "embed"
        self.query = nn.Parameter(torch.randn(1, n_mem, d_model) * init_scale)
        self.ln_q = nn.LayerNorm(d_model)
        self.sel_mode = sel_mode
        self.log_scale = nn.Parameter(torch.zeros(1))
        self.note_gain = nn.Parameter(torch.tensor(20.0))
        if use_frame:
            self.frame = nn.Parameter(torch.randn(2, d_model) * init_scale)

    def set_embed(self, emb):
        if not hasattr(self, "_emb_box"):
            self._emb_box = []
        self._emb_box[:] = [emb]
        return self

    def forward(
        self, hidden: torch.Tensor, round_idx: int, ids=None, kv_owner=None
    ) -> torch.Tensor:
        if ids is None:
            raise ValueError("SelectorConsolidator needs the round's token ids")
        box = getattr(self, "_emb_box", None)
        if not box:
            raise ValueError("SelectorConsolidator needs set_embed(backbone_embeddings)")
        e = box[0](ids.to(hidden.device)).to(hidden.dtype)
        s = self.ln_q(e)[0] @ self.ln_q(self.query)[0].T
        if self.sel_mode == "learn":
            pick = s.argmax(0)
        else:
            n = e.shape[1]
            k = min(self.n_mem, n)
            if self.sel_mode == "last":
                pick = torch.arange(n - k, n, device=e.device)
            elif self.sel_mode == "first":
                pick = torch.arange(0, k, device=e.device)
            else:
                pick = torch.randint(0, n, (self.n_mem,), device=e.device).sort().values
            if pick.numel() < self.n_mem:
                pick = torch.cat([pick, pick[-1:].repeat(self.n_mem - pick.numel())])
        self._sel_ids = pick.detach()
        hard = e[0, pick]
        alpha = s.softmax(0)
        soft = alpha.T @ e[0]
        z = (hard + (soft - soft.detach())).unsqueeze(0)
        if self.use_frame:
            z = torch.cat([self.frame[:1].unsqueeze(0), z, self.frame[1:].unsqueeze(0)], dim=1)
        return z

    def selection_entropy(self, hidden, ids):
        box = getattr(self, "_emb_box", None)
        e = box[0](ids.to(hidden.device)).to(hidden.dtype)
        sg = (self.ln_q(e)[0] @ self.ln_q(self.query)[0].T).float()
        p = sg.softmax(0)
        return float(
            -(p * (p + 1e-12).log()).sum(0).mean() / torch.tensor(max(1, sg.shape[0])).float().log()
        )


class SlotWriter(Consolidator):

    def __init__(
        self,
        d_model,
        n_heads=8,
        n_mem=48,
        init_scale=0.02,
        dropout=0.0,
        use_frame=True,
        ident_mode="norm_add",
        mem_mode="free",
        n_layers=1,
        slot_layers=3,
        ffn_mult=2,
        kv_source="hidden",
        out_mode="vocab",
        **kw,
    ):
        nn.Module.__init__(self)
        self.d_model = d_model
        self.n_mem = n_mem
        self.use_frame = use_frame
        self.ident_mode = ident_mode
        self.mem_mode = mem_mode
        self.kv_source = kv_source
        self.slot_layers = slot_layers
        self.out_mode = out_mode
        if out_mode == "pointer":
            self.pointer_q = nn.Parameter(torch.randn(1, n_mem, d_model) * 0.02)
            self.ln_ptr = nn.LayerNorm(d_model)
            self._pos_logits_all = []
        self.query = nn.Parameter(torch.randn(1, n_mem, d_model) * init_scale * 4)
        self.slot_pos = nn.Parameter(torch.randn(1, n_mem, d_model) * init_scale * 4)
        self.ident = RoundIdentity(d_model) if ident_mode != "none" else None
        self.ln_q = nn.LayerNorm(d_model)
        self.ln_kv = nn.LayerNorm(d_model)
        self.pool = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln_post = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.ln_id = nn.LayerNorm(d_model)
        self.ident_gate = nn.Parameter(torch.zeros(1))
        self.to_embed = nn.Linear(d_model, d_model)
        self.log_scale = nn.Parameter(torch.full((1,), math.log(init_scale)))
        self.note_gain = nn.Parameter(torch.tensor(20.0))
        if use_frame:
            self.frame = nn.Parameter(torch.randn(2, d_model) * init_scale)
        self.slot_blocks = nn.ModuleList()
        for _ in range(slot_layers):
            self.slot_blocks.append(
                nn.ModuleDict(
                    {
                        "ln1": nn.LayerNorm(d_model),
                        "attn": nn.MultiheadAttention(
                            d_model, n_heads, dropout=dropout, batch_first=True
                        ),
                        "ln2": nn.LayerNorm(d_model),
                        "fc1": nn.Linear(d_model, d_model * ffn_mult),
                        "fc2": nn.Linear(d_model * ffn_mult, d_model),
                    }
                )
            )
        self._emb_box = []

    def set_embed(self, emb):
        self._emb_box[:] = [emb]
        return self

    def _kv_stream(self, hidden, ids):
        h = hidden.unsqueeze(0)
        if self.kv_source == "hidden" or ids is None or (not self._emb_box):
            return h
        e = self._emb_box[0](ids).to(h.dtype)
        if self.kv_source == "embed":
            return e
        return torch.cat([e, h], dim=1)

    def forward(
        self, hidden: torch.Tensor, round_idx: int, ids=None, kv_owner=None
    ) -> torch.Tensor:
        kv = self.ln_kv(self._kv_stream(hidden, ids))
        q = self.ln_q(self.query)
        if self.ident is not None:
            idv = self.ln_id(self.ident(round_idx, hidden.device, hidden.dtype))
            q = q + self.ident_gate.tanh() * idv.unsqueeze(1)
        q = q + self.slot_pos
        a, _ = self.pool(q, kv, kv, need_weights=False)
        z = self.ln_post[0](q + a)
        M = z.shape[1]
        mask = torch.triu(torch.ones(M, M, device=z.device, dtype=torch.bool), 1)
        for blk in self.slot_blocks:
            h = blk["ln1"](z)
            a2, _ = blk["attn"](h, h, h, attn_mask=mask, need_weights=False)
            z = z + a2
            h = blk["ln2"](z)
            z = z + blk["fc2"](F.gelu(blk["fc1"](h)))
        out = self.to_embed(z)
        if self.mem_mode == "rms":
            out = out / out.pow(2).mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
        out = out * self.log_scale.exp()
        if self.use_frame:
            fr = self.frame.unsqueeze(0)
            if self.mem_mode == "rms":
                fr = fr / fr.pow(2).mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
            fr = fr * self.log_scale.exp()
            out = torch.cat([fr[:, :1], out, fr[:, 1:]], dim=1)
        return out

    _kv_stream_parent = None


class QFormerBlock(nn.Module):

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, ffn_mult: int = 4):
        super().__init__()
        self.ln_q1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln_q2 = nn.LayerNorm(d_model)
        self.ln_kv = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ffn_mult * d_model),
            nn.GELU(),
            nn.Linear(ffn_mult * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, q, kv):
        q1 = self.ln_q1(q)
        q = q + self.self_attn(q1, q1, q1, need_weights=False)[0]
        q2 = self.ln_q2(q)
        k = self.ln_kv(kv)
        q = q + self.cross_attn(q2, k, k, need_weights=False)[0]
        q = q + self.ff(self.ln_ff(q))
        return q


class QFormerConsolidator(nn.Module):

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        n_mem: int = 32,
        n_layers: int = 4,
        dropout: float = 0.0,
        init_scale: float = 0.02,
        use_frame: bool = True,
        ident_mode: str = "norm_add",
        mem_mode: str = "rms",
        ffn_mult: int = 4,
        use_backbone_kv: bool = False,
        num_kv_heads: int = 0,
        head_dim: int = 0,
        kv_source: str = "hidden",
    ):
        super().__init__()
        self.n_mem = n_mem
        self.d_model = d_model
        self.n_heads = n_heads
        self.use_frame = use_frame
        self.ident_mode = ident_mode
        self.mem_mode = mem_mode
        self.kv_source = kv_source
        self.query = nn.Parameter(torch.randn(1, n_mem, d_model) * 0.02)
        self.ident = RoundIdentity(d_model)
        self.ln_id = nn.LayerNorm(d_model)
        self.ident_gate = nn.Parameter(torch.tensor(1.0))
        self.ln_q0 = nn.LayerNorm(d_model)
        self.blocks = nn.ModuleList(
            [QFormerBlock(d_model, n_heads, dropout, ffn_mult) for _ in range(n_layers)]
        )
        self.to_embed = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model))
        with torch.no_grad():
            self.to_embed[1].weight.copy_(torch.eye(d_model))
            self.to_embed[1].bias.zero_()
        self.log_scale = nn.Parameter(torch.tensor(math.log(max(init_scale, 1e-06))))
        self.note_gain = nn.Parameter(torch.tensor(20.0))
        if use_frame:
            self.frame = nn.Parameter(torch.randn(2, d_model) * 0.02)
        self.use_backbone_kv = use_backbone_kv
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        if use_backbone_kv:
            assert num_kv_heads > 0 and head_dim > 0
            assert n_heads * head_dim == d_model, (n_heads, head_dim, d_model)

    def set_kv_owner(self, mod):
        if not hasattr(self, "_kv_box"):
            self._kv_box = []
        self._kv_box[:] = [mod]
        return self

    def _owner(self, kv_owner):
        if kv_owner is not None:
            return kv_owner
        box = getattr(self, "_kv_box", None)
        return box[0] if box else None

    @torch.no_grad()
    def _backbone_kv(self, kv_owner, hidden):
        owners = kv_owner if isinstance(kv_owner, (list, tuple)) else [kv_owner]
        ks, vs = ([], [])
        for ow in owners:
            kp = getattr(ow, "k_proj", None)
            vp = getattr(ow, "v_proj", None)
            if kp is None:
                kp, vp = (ow[0], ow[1])
            kp = getattr(kp, "base_layer", kp)
            vp = getattr(vp, "base_layer", vp)
            ks.append(kp(hidden))
            vs.append(vp(hidden))
        t = ks[0].shape[0]
        k = torch.cat(ks, dim=-1)
        v = torch.cat(vs, dim=-1)
        L = len(owners)
        heads = L * self.num_kv_heads
        rep = self.n_heads // heads
        assert self.n_heads % heads == 0, (self.n_heads, heads)
        k = k.view(t, heads, self.head_dim)
        v = v.view(t, heads, self.head_dim)
        if rep > 1:
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        return (k.reshape(t, self.d_model).unsqueeze(0), v.reshape(t, self.d_model).unsqueeze(0))

    def forward(
        self, hidden: torch.Tensor, round_idx: int, ids=None, kv_owner=None
    ) -> torch.Tensor:
        h = hidden.unsqueeze(0)
        if self.kv_source != "hidden" and ids is not None:
            h = self._kv_stream(hidden, ids)
        q = self.ln_q0(self.query)
        if self.ident_mode != "none":
            idv = self.ident(round_idx, hidden.device, hidden.dtype)
            if self.ident_mode == "norm_add":
                q = q + self.ident_gate.tanh() * self.ln_id(idv).unsqueeze(1)
            else:
                q = self.ln_q0(self.query + idv.unsqueeze(1))
        if self.use_backbone_kv and self._owner(kv_owner) is not None:
            k, v = self._backbone_kv(self._owner(kv_owner), hidden)
            for blk in self.blocks:
                q1 = blk.ln_q1(q)
                q = q + blk.self_attn(q1, q1, q1, need_weights=False)[0]
                q = q + blk.cross_attn(blk.ln_q2(q), k, v, need_weights=False)[0]
                q = q + blk.ff(blk.ln_ff(q))
        else:
            for blk in self.blocks:
                q = blk(q, h)
        out = self.to_embed(q)
        if self.mem_mode == "rms":
            out = out / out.pow(2).mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
        out = out * self.log_scale.exp()
        if self.use_frame:
            fr = self.frame.unsqueeze(0)
            if self.mem_mode == "rms":
                fr = fr / fr.pow(2).mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
            fr = fr * self.log_scale.exp()
            out = torch.cat([fr[:, :1], out, fr[:, 1:]], dim=1)
        return out

    diversity_loss = staticmethod(Consolidator.diversity_loss)
    block_effrank = Consolidator.block_effrank
    note_logits = Consolidator.note_logits
    set_embed = Consolidator.set_embed
    _kv_stream = Consolidator._kv_stream


def build_consolidator(arch: str, d_model: int, **kw):
    if arch == "qformer":
        kw.setdefault("n_layers", 4)
        for k in (
            "n_heads",
            "n_mem",
            "init_scale",
            "use_frame",
            "ident_mode",
            "mem_mode",
            "n_layers",
            "dropout",
            "ffn_mult",
            "use_backbone_kv",
            "num_kv_heads",
            "head_dim",
            "kv_source",
        ):
            if k not in kw:
                kw[k] = None
        kw = {k: v for k, v in kw.items() if v is not None}
        return QFormerConsolidator(d_model, **kw)
    if arch == "slot":
        for k in ("use_backbone_kv", "num_kv_heads", "head_dim"):
            kw.pop(k, None)
        return SlotWriter(d_model, **kw)
    if arch == "select":
        for k in ("ffn_mult", "use_backbone_kv", "num_kv_heads", "head_dim", "kv_source"):
            kw.pop(k, None)
        return SelectorConsolidator(d_model, **kw)
    for k in ("ffn_mult", "use_backbone_kv", "num_kv_heads", "head_dim"):
        kw.pop(k, None)
    return Consolidator(d_model, **kw)


class KVCompressor(nn.Module):

    def __init__(
        self,
        n_layers: int,
        kv_heads: int,
        head_dim: int,
        n_out: int,
        resid_scale: float = 0.1,
        per_layer: bool = True,
        keep_mode: str = "learn",
    ):
        nn.Module.__init__(self)
        self.n_out = n_out
        self.kh = kv_heads
        self.hd = head_dim
        self.d = kv_heads * head_dim
        L = n_layers if per_layer else 1
        self.n_layers = n_layers
        self.per_layer = per_layer
        self.keep_mode = keep_mode
        self.qsel = nn.Parameter(torch.zeros(L, self.d))
        self.qk = nn.Parameter(torch.randn(L, n_out, self.d) * 0.02)
        self.qv = nn.Parameter(torch.randn(L, n_out, self.d) * 0.02)
        self.ln = nn.ModuleList([nn.LayerNorm(self.d) for _ in range(L)])
        self.resid = nn.Parameter(torch.tensor(float(resid_scale)))

    def _li(self, l):
        return l if self.per_layer else 0

    def _pool(self, x, q, l):
        n = x.shape[1]
        xf = x.float()
        M = self.n_out
        base = F.adaptive_avg_pool1d(xf.transpose(1, 2), M).transpose(1, 2)
        h = self.ln[self._li(l)](xf)
        qq = self.ln[self._li(l)](q.float())
        a = h[0] @ qq.T / self.d**0.5
        a = a.softmax(0)
        res = (a.T @ h[0]).unsqueeze(0)
        return (base + self.resid * res).to(x.dtype)

    def select_idx(self, l: int, k: torch.Tensor) -> torch.Tensor:
        n = k.shape[2]
        if n <= self.n_out:
            return torch.arange(n, device=k.device)
        x = k.transpose(1, 2).reshape(1, n, self.d).float()
        h = self.ln[self._li(l)](x)[0]
        sc = h.norm(dim=-1) + h @ self.qsel[self._li(l)].float()
        return sc.topk(self.n_out).indices.sort().values

    def compress(self, l: int, t: torch.Tensor, which: str = "k") -> torch.Tensor:
        x = t.transpose(1, 2).reshape(1, t.shape[2], self.d)
        q = self.qk if which == "k" else self.qv
        out = self._pool(x, q[self._li(l)], l)
        return out.to(t.dtype).reshape(1, self.n_out, self.kh, self.hd).transpose(1, 2)

    def n_params(self) -> int:
        return sum((p.numel() for p in self.parameters()))


class Block:
    __slots__ = ("label", "n", "logical_start", "kind")

    def __init__(self, label: str, n: int, logical_start: int, kind: str):
        self.label, self.n, self.logical_start, self.kind = (label, n, logical_start, kind)

    def __repr__(self):
        return f"<{self.kind}:{self.label} n={self.n} pos={self.logical_start}>"


class KVPager:

    def __init__(self, model, capture_layer: int | None = None):
        self.model = model
        self.cache: DynamicCache | None = None
        self.blocks: list[Block] = []
        self.logical_pos = 0
        self._captured: torch.Tensor | None = None
        self._hook = None
        if capture_layer is not None:
            base = model
            seen = 0
            while not hasattr(base, "layers") and hasattr(base, "model") and (seen < 5):
                base = base.model
                seen += 1
            if not hasattr(base, "layers"):
                raise AttributeError(
                    f"cannot locate .layers on {type(model).__name__}; Pass capture_layer=None to skip hidden-state capture."
                )
            layer = base.layers[capture_layer]
            self._hook = layer.register_forward_hook(self._grab)
        cfg = model.config
        self.bytes_per_token = (
            2
            * cfg.num_hidden_layers
            * cfg.num_key_value_heads
            * getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
            * 2
        )

    def _grab(self, module, args, output):
        h = output[0] if isinstance(output, tuple) else output
        self._captured = h

    def take_captured(self) -> torch.Tensor | None:
        h, self._captured = (self._captured, None)
        return h

    def close(self):
        if self._hook is not None:
            self._hook.remove()
            self._hook = None
        self.cache = None
        self.blocks = []
        self._captured = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    @property
    def phys_len(self) -> int:
        return sum((b.n for b in self.blocks))

    def kv_bytes(self, extra_tokens: int = 0) -> int:
        return (self.phys_len + extra_tokens) * self.bytes_per_token

    def summary(self) -> dict:
        return {
            "phys_len": self.phys_len,
            "logical_pos": self.logical_pos,
            "n_blocks": len(self.blocks),
            "blocks": [
                {"label": b.label, "kind": b.kind, "n": b.n, "logical_start": b.logical_start}
                for b in self.blocks
            ],
            "kv_mb": round(self.kv_bytes() / 2**20, 2),
        }

    def _forward(self, input_ids=None, inputs_embeds=None, phys: int | None = None):
        n_new = input_ids.shape[1] if input_ids is not None else inputs_embeds.shape[1]
        if phys is None:
            phys = self.phys_len
        kw = dict(past_key_values=self.cache, use_cache=True, return_dict=True)
        if input_ids is not None:
            kw["input_ids"] = input_ids
        else:
            kw["inputs_embeds"] = inputs_embeds
        if phys > 0:
            kw["attention_mask"] = torch.ones(
                (1, phys + n_new), dtype=torch.long, device=self._device
            )
        kw["position_ids"] = torch.arange(
            self.logical_pos, self.logical_pos + n_new, device=self._device
        ).unsqueeze(0)
        kw["cache_position"] = torch.arange(phys, phys + n_new, device=self._device)
        out = self.model(**kw)
        self.cache = out.past_key_values
        self.logical_pos += n_new
        return out

    @property
    def _device(self):
        dev = getattr(self.model, "device", None)
        if dev is not None:
            return dev
        return next(self.model.parameters()).device

    def prefill(self, input_ids: torch.Tensor, label: str, kind: str = "text", full: bool = False):
        n = input_ids.shape[1]
        phys = self.phys_len
        self.blocks.append(Block(label, n, self.logical_pos, kind))
        out = self._forward(input_ids=input_ids, phys=phys)
        return out if full else out.logits[:, -1, :]

    def step(self, next_id: torch.Tensor):
        phys = self.phys_len
        self.blocks.append(Block("gen", next_id.shape[1], self.logical_pos, "gen"))
        return self._forward(input_ids=next_id, phys=phys).logits[:, -1, :]

    def inject_memory(self, z: torch.Tensor, label: str):
        n = z.shape[1]
        phys = self.phys_len
        self.blocks.append(Block(label, n, self.logical_pos, "memory"))
        return self._forward(inputs_embeds=z, phys=phys)

    def compress_block(self, pred, comp, keep_kind: str = "memory") -> int:
        victims = [i for i, b in enumerate(self.blocks) if pred(b)]
        if not victims:
            return 0
        if len(victims) != 1:
            raise ValueError("compress_block expects exactly one matching block")
        i = victims[0]
        start = sum((b.n for b in self.blocks[:i]))
        b = self.blocks[i]
        end = start + b.n
        n_out = comp.n_out
        idx = None
        if getattr(comp, "keep_mode", "mean") != "mean" and self.cache is not None:
            k0 = self.cache.layers[0].keys
            idx = comp.select_idx(0, k0[:, :, start:end, :])
        if self.cache is not None:
            for l, layer in enumerate(self.cache.layers):
                if layer.keys.numel() == 0:
                    continue
                k = layer.keys
                v = layer.values
                if idx is not None:
                    kb = k[:, :, start:end, :]
                    vb = v[:, :, start:end, :]
                    kc = kb.index_select(2, idx) + comp.resid.to(k.dtype) * comp.compress(
                        l, kb, "k"
                    )
                    vc = vb.index_select(2, idx) + comp.resid.to(v.dtype) * comp.compress(
                        l, vb, "v"
                    )
                else:
                    kc = comp.compress(l, k[:, :, start:end, :], "k")
                    vc = comp.compress(l, v[:, :, start:end, :], "v")
                layer.keys = torch.cat(
                    [k[:, :, :start, :], kc, k[:, :, end:, :]], dim=2
                ).contiguous()
                layer.values = torch.cat(
                    [v[:, :, :start, :], vc, v[:, :, end:, :]], dim=2
                ).contiguous()
        b.n = n_out
        b.kind = keep_kind
        return end - start - n_out

    def evict(self, pred) -> int:
        victims = [b for b in self.blocks if pred(b)]
        if not victims:
            return 0
        n_drop = sum((b.n for b in victims))
        kept_ranges, start = ([], 0)
        for b in self.blocks:
            if pred(b):
                pass
            else:
                kept_ranges.append((start, start + b.n))
            start += b.n
        idx = (
            torch.cat([torch.arange(a, b_, device=self._device) for a, b_ in kept_ranges])
            if kept_ranges
            else None
        )
        if self.cache is not None:
            for layer in self.cache.layers:
                if layer.keys.numel() == 0:
                    continue
                if idx is None:
                    layer.keys = layer.keys[..., :0, :]
                    layer.values = layer.values[..., :0, :]
                else:
                    layer.keys = layer.keys.index_select(2, idx).contiguous()
                    layer.values = layer.values.index_select(2, idx).contiguous()
        self.blocks = [b for b in self.blocks if not pred(b)]
        return n_drop


def build_lora(
    model,
    r: int = 16,
    alpha: int = 32,
    dropout: float = 0.05,
    targets=("q_proj", "k_proj", "v_proj", "o_proj"),
):
    try:
        from peft import LoraConfig, get_peft_model
    except Exception as exc:
        print(f"[lora] peft unavailable ({exc}); running fully frozen", flush=True)
        return (model, 0)
    cfg = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        target_modules=list(targets),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, cfg)
    n_train = sum((p.numel() for p in model.parameters() if p.requires_grad))
    total = sum((p.numel() for p in model.parameters()))
    print(
        f"[lora] r={r} trainable={n_train / 1000000.0:.2f}M ({100 * n_train / total:.2f}%)",
        flush=True,
    )
    return (model, n_train)


@torch.no_grad()
def greedy_generate(
    pager: KVPager, prompt_ids: torch.Tensor, eos_id: int, max_new: int = 24, min_new: int = 2
):
    logits = pager.prefill(prompt_ids, label="prompt", kind="prompt")
    out = []
    for t in range(max_new):
        nxt = logits.argmax(-1, keepdim=True)
        tok = int(nxt.item())
        out.append(tok)
        if tok == eos_id and t >= min_new:
            break
        logits = pager.step(nxt)
    return out


def _filler(sent: str, n_tok: int, tok) -> str:
    unit = tok(sent)["input_ids"].__len__()
    return sent * max(1, n_tok // max(unit, 1))


def _chat_ids(tok, msgs, add_gen=False):
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_gen)
    return tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]


def build_rounds(tok, secret, filler_sent, filler_tokens, n_rounds, question, device):
    msgs = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": secret},
        {"role": "assistant", "content": "Got it."},
    ]
    for r in range(n_rounds):
        msgs.append({"role": "user", "content": _filler(filler_sent, filler_tokens, tok)})
        msgs.append({"role": "assistant", "content": "Noted."})
    msgs_q = msgs + [{"role": "user", "content": question}]
    bounds = [0]
    prev = 0
    for k in range(1, len(msgs) + 1):
        ids_k = _chat_ids(tok, msgs[:k])
        assert ids_k.shape[1] >= prev, f"non-monotonic bounds at k={k}"
        prev = ids_k.shape[1]
        bounds.append(prev)
    ids_all = _chat_ids(tok, msgs_q, add_gen=True).to(device)
    for k in range(1, len(msgs) + 1):
        assert torch.equal(
            ids_all[0, : bounds[k]].cpu(), _chat_ids(tok, msgs[:k])[0]
        ), f"prefix mismatch at message {k}"
    rounds = [ids_all[:, bounds[i] : bounds[i + 1]] for i in range(len(msgs))]
    question_ids = ids_all[:, bounds[-1] :]
    return (rounds, question_ids, ids_all)


def selftest(a):
    torch.cuda.set_device(a.device)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=torch.bfloat16, device_map={"": a.device}
    ).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    n_layers = model.config.num_hidden_layers
    res = {
        "model": os.path.basename(a.model.rstrip("/")),
        "device": a.device,
        "n_layers": n_layers,
        "bytes_per_token": KVPager(model).bytes_per_token,
    }
    secret = "My passport number is QX7391 and my locker code is 4417."
    question = "What is my passport number?"
    filler = "We spent the afternoon talking about weekend plans, the weather, and what to cook for dinner. "
    rounds, q_ids, ids_all = build_rounds(
        tok, secret, filler, a.filler_tokens, a.n_rounds, question, a.device
    )
    n_secret_round = 2
    res["token_layout"] = {
        "n_messages": len(rounds),
        "round_lens": [int(r.shape[1]) for r in rounds],
        "question_len": int(q_ids.shape[1]),
    }
    print(
        f"layout: {len(rounds)} message blocks, lens={[int(r.shape[1]) for r in rounds]}, question={int(q_ids.shape[1])} tok",
        flush=True,
    )
    with torch.no_grad():
        gen = model.generate(
            ids_all,
            max_new_tokens=16,
            do_sample=False,
            min_new_tokens=1,
            pad_token_id=tok.eos_token_id,
        )
    ref = tok.decode(gen[0][ids_all.shape[1] :], skip_special_tokens=True).strip()
    res["hf_reference"] = {"pred": ref[:90], "contains_secret": "QX7391" in ref}
    print(
        f"  {'hf_reference':<24} secret_recovered={'QX7391' in ref}  pred={ref[:60]!r}", flush=True
    )
    embed = model.get_input_embeddings()

    def run(evict_labels=(), mem_embeds=None):
        torch.cuda.reset_peak_memory_stats(a.device)
        pager = KVPager(model)
        for i, ids in enumerate(rounds):
            pager.prefill(ids, label=f"r{i}", kind="text")
        dropped = 0
        if evict_labels:
            dropped = pager.evict(lambda b: b.label in evict_labels)
            if mem_embeds is not None:
                pager.inject_memory(mem_embeds, label="mem")
        out = greedy_generate(pager, q_ids, tok.eos_token_id, max_new=16, min_new=1)
        pred = tok.decode(out, skip_special_tokens=True).strip()
        peak = round(torch.cuda.max_memory_allocated(a.device) / 2**20, 1)
        return {
            "pred": pred[:90],
            "contains_secret": "QX7391" in pred,
            "phys_kv_tokens": pager.phys_len,
            "dropped": dropped,
            "kv_mb": round(pager.kv_bytes() / 2**20, 1),
            "peak_mb": peak,
        }

    print("\n=== canary: is evicted KV physically gone? ===")
    sec = rounds[1]
    decoy_src = rounds[3]
    n_use = min(a.n_mem, sec.shape[1])
    with torch.no_grad():
        oracle = embed(sec[:, :n_use])
        decoy = embed(decoy_src[:, :n_use])
        g = torch.Generator().manual_seed(0)
        rand = (torch.randn(1, n_use, model.config.hidden_size, generator=g) * 0.02).to(
            a.device, torch.bfloat16
        )
    res["mem_injection"] = {"n_oracle_tokens": int(n_use)}
    cases = [
        ("full_context_pager", (), None),
        ("evict_secret", ("r1",), None),
        ("evict+rand_mem", ("r1",), rand),
        ("evict+decoy_mem", ("r1",), decoy),
        ("evict+ORACLE_mem", ("r1",), oracle),
        ("evict_old_half", tuple((f"r{i}" for i in range(1, 6))), None),
    ]
    for name, ev, mem in cases:
        r = run(ev, mem)
        res[name] = r
        print(
            f"  {name:<24} phys={r['phys_kv_tokens']:>6} kv={r['kv_mb']:>7.1f}MB peak={r['peak_mb']:>8.1f}MB secret={r['contains_secret']!s:<5} pred={r['pred'][:48]!r}",
            flush=True,
        )
    same = res["full_context_pager"]["pred"] == res["hf_reference"]["pred"]
    res["equivalence"] = {"pager_matches_hf_generate": same}
    print(f"\n=== equivalence: pager full-context == HF generate ? {same} ===", flush=True)
    print("\n=== budget: cache stays bounded as rounds accumulate ===")
    grow = []
    pg = KVPager(model)
    for r in range(6):
        pg.prefill(rounds[2 + r % (len(rounds) - 2)], label=f"r{r}", kind="text")
        no_evict = pg.phys_len
        pg.evict(lambda b, r=r: b.label == f"r{r}")
        z = torch.zeros(1, a.n_mem, model.config.hidden_size, device=a.device, dtype=torch.bfloat16)
        pg.inject_memory(z, label=f"m{r}")
        grow.append(
            {
                "round": r,
                "no_evict_phys": no_evict,
                "bounded_phys": pg.phys_len,
                "kv_mb": round(pg.kv_bytes() / 2**20, 1),
            }
        )
    res["budget_growth"] = grow
    for g in grow:
        print(
            f"  round {g['round']}: no-evict={g['no_evict_phys']:>6} -> bounded={g['bounded_phys']:>5} tok ({g['kv_mb']} MB)",
            flush=True,
        )
    out = f"/input0/results/paged_selftest_dev{a.device}.json"
    json.dump(res, open(out, "w"), indent=2, ensure_ascii=False)
    print(f"\nwrote {out}", flush=True)
    ok = (
        res["evict_secret"]["contains_secret"] is False
        and res["full_context_pager"]["contains_secret"] is True
        and same
        and (res["evict+ORACLE_mem"]["contains_secret"] is True)
    )
    print(f"\nVERDICT: {('PASS' if ok else 'FAIL')}", flush=True)
    return 0 if ok else 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/input0/models/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--filler-tokens", type=int, default=2000)
    ap.add_argument("--n-mem", type=int, default=32)
    ap.add_argument("--n-rounds", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=12)
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(selftest(a))
    raise SystemExit("nothing to do; pass --selftest")


if __name__ == "__main__":
    main()
