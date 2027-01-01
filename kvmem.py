from __future__ import annotations
import math
import os
import torch
import torch.nn as nn
import configs as C
import lm as L
from gistmem import GistQuery, build_gist_slots


def score_v(ctx, S: int, layers: list[int]) -> torch.Tensor:
    s = None
    for l in layers:
        v = ctx.layers[l].values[0].permute(1, 0, 2).reshape(S, -1).float()
        n = v.norm(dim=-1)
        s = n if s is None else s + n
    return s


def fps_order(
    ctx, S: int, M: int, layers: list[int], dev, allow: torch.Tensor | None = None
) -> torch.Tensor:
    feats = []
    for l in layers:
        v = ctx.layers[l].values[0].permute(1, 0, 2).reshape(S, -1)
        feats.append(torch.nn.functional.normalize(v.float(), dim=-1))
    x = torch.cat(feats, -1)
    mu = torch.nn.functional.normalize(x.mean(0, keepdim=True), dim=-1)
    score = mu.matmul(x.T).squeeze(0)
    if allow is not None:
        score = score.masked_fill(~allow, float("-inf"))
    first = int(score.argmax())
    sel = [first]
    sim = x.matmul(x[first : first + 1].T).squeeze(1)
    if allow is not None:
        sim = sim.masked_fill(~allow, float("inf"))
    for _ in range(min(M, S) - 1):
        nxt = int(sim.argmin())
        sel.append(nxt)
        nxt_sim = x.matmul(x[nxt : nxt + 1].T).squeeze(1)
        sim = torch.maximum(sim, nxt_sim)
        if allow is not None:
            sim = sim.masked_fill(~allow, float("inf"))
    return torch.tensor(sel, device=dev, dtype=torch.long)


def mixed_indices(ctx, S: int, M: int, frac: float, layers: list[int], dev):
    M, n_real = (int(M), int(round(float(frac) * int(M))))
    w = getattr(ctx, "mg_w", None)
    if w is None:
        raise RuntimeError(
            "--vq-mixed needs the history surprisal on the cache (ctx.mg_w); attach it exactly as --merge-w surprisal does"
        )
    n = min(int(w.numel()), int(S))
    n_real = min(max(n_real, 0), n)
    wf = w[:n].float()
    sur = (
        torch.topk(wf, n_real).indices
        if n_real > 0
        else torch.zeros(0, dtype=torch.long, device=wf.device)
    )
    allow = torch.ones(int(S), dtype=torch.bool, device=wf.device)
    allow[sur] = False
    n_cov = max(M - int(sur.numel()), 0)
    cov = (
        fps_order(ctx, int(S), n_cov, layers, dev, allow=allow).sort().values
        if n_cov > 0
        else torch.zeros(0, dtype=torch.long, device=dev)
    )
    return (torch.cat([sur.sort().values, cov]), int(sur.numel()))


PLACE_RULES = ("surprise_fps", "kcenter", "dpp", "random", "stride", "stride_front")
PLACE_DIAG: dict = {}
_PLACE_LOGGED = False


def place_feats(ctx, S: int, layers: list[int]) -> torch.Tensor:
    feats = []
    for l in layers:
        v = ctx.layers[l].values[0].permute(1, 0, 2).reshape(int(S), -1)
        feats.append(torch.nn.functional.normalize(v.float(), dim=-1))
    return torch.cat(feats, -1)


def _first_centre(x: torch.Tensor, allow: torch.Tensor | None) -> int:
    mu = torch.nn.functional.normalize(x.mean(0, keepdim=True), dim=-1)
    score = mu.matmul(x.T).squeeze(0)
    if allow is not None:
        score = score.masked_fill(~allow, float("-inf"))
    return int(score.argmax())


def kcenter_order(
    ctx, S: int, M: int, layers: list[int], dev, allow: torch.Tensor | None = None, seed: int = 1234
):
    S, M = (int(S), int(M))
    xc = place_feats(ctx, S, layers)
    x = torch.nn.functional.normalize(xc, dim=-1)
    first = _first_centre(xc, allow)
    sel = [first]
    sim = x.matmul(x[first : first + 1].T).squeeze(1)
    g = torch.Generator(device=x.device).manual_seed(int(seed))
    for _ in range(M - 1):
        d2 = (2.0 - 2.0 * sim).clamp_min(0.0)
        p = d2 if allow is None else d2.masked_fill(~allow, 0.0)
        tot = float(p.sum())
        if not tot > 0.0:
            break
        nxt = int(torch.multinomial(p / tot, 1, generator=g))
        sel.append(nxt)
        sim = torch.maximum(sim, x.matmul(x[nxt : nxt + 1].T).squeeze(1))
    n_greedy = len(sel)
    return (
        _fill_to(torch.tensor(sel, device=dev, dtype=torch.long), S, M, dev, allow, sel, seed),
        n_greedy,
    )


def _fill_to(sel_t: torch.Tensor, S: int, M: int, dev, allow, sel: list, seed: int):
    if int(sel_t.numel()) >= int(M):
        return sel_t[: int(M)]
    taken = torch.zeros(int(S), dtype=torch.bool, device=dev)
    taken[sel_t] = True
    pool = torch.arange(int(S), device=dev) if allow is None else allow.nonzero().reshape(-1)
    pool = pool[~taken[pool]]
    g = torch.Generator(device=dev).manual_seed(int(seed) + 17)
    perm = torch.randperm(int(pool.numel()), generator=g, device=dev)
    return torch.cat([sel_t, pool[perm[: int(M) - int(sel_t.numel())]]])


def dpp_order(
    ctx, S: int, M: int, layers: list[int], dev, allow: torch.Tensor | None = None, seed: int = 1234
):
    S, M = (int(S), int(M))
    x = place_feats(ctx, S, layers)
    z = torch.nn.functional.normalize(x, dim=-1)
    first = _first_centre(x, allow)
    sel = [first]
    taken = torch.zeros(S, dtype=torch.bool, device=z.device)
    taken[first] = True
    kcol = z.matmul(z[first])
    c = (1.0 - kcol * kcol).clamp_min(0.0)
    c[taken] = -1.0
    for _ in range(M - 1):
        cc = c if allow is None else c.masked_fill(~allow | taken, -1.0)
        j = int(cc.argmax())
        if float(cc[j]) <= 1e-10:
            break
        sel.append(j)
        taken[j] = True
        cj = max(float(c[j]), 1e-12)
        kcol = z.matmul(z[j])
        c = (c - kcol * kcol / cj).clamp_min(0.0)
        c[taken] = -1.0
    n_greedy = len(sel)
    return (
        _fill_to(torch.tensor(sel, device=dev, dtype=torch.long), S, M, dev, allow, sel, seed),
        n_greedy,
    )


def random_order(
    ctx, S: int, M: int, layers: list[int], dev, allow: torch.Tensor | None = None, seed: int = 1234
) -> torch.Tensor:
    S = int(S)
    pool = torch.arange(S, device=dev) if allow is None else allow.nonzero().reshape(-1)
    g = torch.Generator(device=dev).manual_seed(int(seed))
    perm = torch.randperm(int(pool.numel()), generator=g, device=dev)
    return pool[perm[: min(int(M), int(pool.numel()))]]


def _even(lo: int, hi: int, n: int, dev, avail: torch.Tensor) -> torch.Tensor:
    lo, hi, n = (int(lo), int(hi), int(n))
    if n <= 0 or hi <= lo:
        return torch.zeros(0, dtype=torch.long, device=dev)
    span = hi - lo
    out, used = ([], set())
    for i in range(n):
        t = lo + i if span < n else lo + int(round((i + 0.5) * span / n))
        t = min(max(t, lo), hi - 1)
        hit = None
        for d in range(0, span + 1):
            for c in (t + d, t - d):
                if lo <= c < hi and c not in used and bool(avail[c]):
                    hit = c
                    break
            if hit is not None:
                break
        if hit is None:
            break
        out.append(hit)
        used.add(hit)
    return torch.tensor(out, dtype=torch.long, device=dev)


def stride_order(
    ctx,
    S: int,
    M: int,
    layers: list[int],
    dev,
    allow: torch.Tensor | None = None,
    seed: int = 1234,
    front: float = 0.0,
) -> torch.Tensor:
    S, M = (int(S), int(M))
    avail = torch.ones(S, dtype=torch.bool, device=dev) if allow is None else allow.clone()
    cut = max(1, int(round(0.1 * S)))
    n_f = 0
    if float(front or 0.0) > 0.0:
        n_f = min(int(round(float(front) * M)), int(avail[:cut].sum()), cut)
    parts = []
    if n_f > 0:
        parts.append(_even(0, cut, n_f, dev, avail))
        avail[parts[-1]] = False
    n_rest = M - n_f
    if n_rest > 0:
        parts.append(_even(cut if n_f > 0 else 0, S, n_rest, dev, avail))
    idx = (
        torch.cat([p for p in parts if p.numel()])
        if parts
        else torch.zeros(0, dtype=torch.long, device=dev)
    )
    return _fill_to(idx, S, M, dev, allow, idx.tolist(), seed)


def place_indices(
    ctx,
    S: int,
    M: int,
    frac: float,
    layers: list[int],
    dev,
    rule: str = "surprise_fps",
    seed: int = 1234,
    front: float = 0.0,
):
    global _PLACE_LOGGED
    S, M = (int(S), int(M))
    frac = float(frac or 0.0)
    n_sur = int(round(frac * M)) if frac > 0 else 0
    n_sur = min(max(n_sur, 0), min(M, S))
    allow = None
    if n_sur > 0:
        w = getattr(ctx, "mg_w", None)
        if w is None:
            raise RuntimeError(
                "--place with a surprisal half needs ctx.mg_w (the history surprisal); attach it as kvmem.nll_score_chunk(model, ids)"
            )
        wf = w[:S].float()
        sur = torch.topk(wf, n_sur).indices.sort().values
        allow = torch.ones(S, dtype=torch.bool, device=wf.device)
        allow[sur] = False
    else:
        sur = torch.zeros(0, dtype=torch.long, device=dev)
    n_cov = M - n_sur
    if n_cov <= 0:
        return (sur, int(n_sur))
    rule = str(rule or "surprise_fps")
    n_greedy = n_cov
    if rule == "surprise_fps":
        cov = fps_order(ctx, S, n_cov, layers, dev, allow=allow).sort().values
    elif rule == "kcenter":
        cov, n_greedy = kcenter_order(ctx, S, n_cov, layers, dev, allow=allow, seed=seed)
        cov = cov.sort().values
    elif rule == "dpp":
        cov, n_greedy = dpp_order(ctx, S, n_cov, layers, dev, allow=allow, seed=seed)
        cov = cov.sort().values
    elif rule == "random":
        cov = random_order(ctx, S, n_cov, layers, dev, allow=allow, seed=seed).sort().values
    elif rule == "stride":
        cov = (
            stride_order(ctx, S, n_cov, layers, dev, allow=allow, seed=seed, front=0.0)
            .sort()
            .values
        )
    elif rule == "stride_front":
        cov = (
            stride_order(ctx, S, n_cov, layers, dev, allow=allow, seed=seed, front=front)
            .sort()
            .values
        )
    else:
        raise SystemExit(f"unknown --place rule {rule!r}; pick one of {PLACE_RULES}")
    PLACE_DIAG.update(
        rule=rule, n_sur=int(n_sur), n_cov=int(n_cov), n_greedy=int(n_greedy), S=int(S)
    )
    if not _PLACE_LOGGED:
        _PLACE_LOGGED = True
        print(
            f"[place] rule={rule} S={S} M={M} n_sur={n_sur} n_cov={n_cov} front={float(front or 0.0):.3f} greedy_distinct={n_greedy}/{n_cov}",
            flush=True,
        )
    return (torch.cat([sur, cov]), int(n_sur))


def depth_deep_mask(M: int, n_sur: int, mode: str, dev):
    mode = str(mode or "off")
    if mode in ("off", "none", "all", ""):
        return None
    M, n_sur = (int(M), min(max(int(n_sur), 0), int(M)))
    m = torch.zeros(M, dtype=torch.bool, device=dev)
    if mode == "fwd":
        m[:n_sur] = True
    elif mode == "rev":
        m[n_sur:] = True
    else:
        raise SystemExit(f"unknown --depth-split {mode!r}; pick fwd / rev / off")
    return m


def depth_pick(acc: torch.Tensor, pref: list, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None or bool(mask.all()):
        return acc
    return torch.where(mask.unsqueeze(-1), acc, pref[0])


def depth_bits(M: int, n_sur: int, mode: str, nlev: int, ncod: int, n_layers: int) -> dict:
    bits_l1 = int(round(math.log2(int(ncod))))
    m = depth_deep_mask(M, n_sur, mode, "cpu")
    n_deep = int(M) if m is None else int(m.sum())
    n_sh = int(M) - n_deep
    deep = int(nlev) * bits_l1
    per_layer = (n_deep * deep + n_sh * bits_l1) / float(max(int(M), 1))
    return dict(
        deep=deep,
        shallow=bits_l1,
        n_deep=n_deep,
        n_shallow=n_sh,
        per_layer=per_layer,
        total=per_layer * int(n_layers),
        uniform=int(nlev) * bits_l1 * int(n_layers),
    )


def cluster_indices(
    ctx,
    S: int,
    M: int,
    code_layer: int,
    cct,
    sct,
    iters: int = 25,
    seed: int = 1234,
    dev=None,
    use_rope: bool = False,
):
    if dev is None:
        dev = ctx.layers[0].keys.device
    ic = int(code_layer) % len(ctx.layers)
    k = ctx.layers[ic].keys[0]
    if use_rope:
        kk = k.float()
    else:
        kk = L.rope_inv(k.unsqueeze(0), cct, sct)[0]
    K = torch.nn.functional.normalize(kk.permute(1, 0, 2).reshape(int(S), -1).float(), dim=-1)
    g = torch.Generator(device=dev).manual_seed(int(seed))
    perm = torch.randperm(int(S), generator=g, device=dev)
    B = K[perm[: min(int(M), int(S))]].clone()
    for _ in range(max(int(iters), 1)):
        a = (K @ B.T).argmax(1)
        cnt = torch.bincount(a, minlength=B.shape[0]).float()
        sums = torch.zeros_like(B)
        sums.index_add_(0, a, K)
        B = torch.nn.functional.normalize(sums / cnt.clamp_min(1).unsqueeze(1), dim=-1)
        empty = (cnt == 0).nonzero().reshape(-1)
        if empty.numel():
            own = (K * B[a]).sum(-1)
            nbad = min(int(empty.numel()), int(S))
            worst = own.topk(nbad, largest=False).indices
            B[empty[:nbad]] = K[worst]
    a = (K @ B.T).argmax(1)
    for _ in range(6):
        sz = torch.bincount(a, minlength=B.shape[0])
        empty = (sz == 0).nonzero().reshape(-1)
        if not empty.numel():
            break
        own = (K * B[a]).sum(-1)
        spare = (sz[a] > 1).nonzero().reshape(-1)
        take = min(int(empty.numel()), int(spare.numel()))
        if take == 0:
            break
        worst = spare[torch.argsort(own[spare])[:take]]
        a[worst] = empty[:take]
        B[empty[:take]] = K[worst]
    score = (K * B[a]).sum(-1)
    key = a.to(torch.int64) * 10000000 - (score * 1000000).round().to(torch.int64)
    order = torch.argsort(key)
    ao = a[order]
    first = torch.ones_like(ao, dtype=torch.bool)
    first[1:] = ao[1:] != ao[:-1]
    med = torch.zeros(B.shape[0], dtype=torch.long, device=dev)
    med[ao[first]] = order[first]
    return (med, a, B)


def assign_nearest(
    ctx, idx, S: int, code_layer: int, cct, sct, rand_seed: int | None = None, dev=None
):
    if dev is None:
        dev = ctx.layers[0].keys.device
    M = int(idx.numel())
    ic = int(code_layer) % len(ctx.layers)
    k = ctx.layers[ic].keys[0]
    khat = L.rope_inv(k.unsqueeze(0), cct, sct)[0]
    K = torch.nn.functional.normalize(khat.permute(1, 0, 2).reshape(int(S), -1).float(), dim=-1)
    Ks = K.index_select(0, idx)
    assign = (K @ Ks.T).argmax(1)
    assign[idx] = torch.arange(M, device=K.device)
    if rand_seed is not None:
        own = torch.zeros(int(S), dtype=torch.bool, device=K.device)
        own[idx] = True
        sub = assign[~own]
        g = torch.Generator(device=K.device).manual_seed(int(rand_seed))
        assign[~own] = sub[torch.randperm(sub.numel(), generator=g, device=K.device)]
    return assign


def fps_indices(ctx, S: int, M: int, layers: list[int], dev) -> torch.Tensor:
    return fps_order(ctx, S, M, layers, dev).sort().values


def layer_budgets(
    n_layers: int,
    n_mem: int,
    mode: str = "uniform",
    ratio: float = 4.0,
    imp=None,
    total: int = 0,
    floor: int = 8,
    quant: bool = True,
) -> list[int]:
    L = int(n_layers)
    T = int(total) if total else L * int(n_mem)
    if mode == "uniform":
        if not total:
            return [int(n_mem)] * L
        return _largest_remainder([1.0] * L, T)
    if mode == "adaptive":
        w = [max(float(x), 0.0) for x in (imp if imp is not None else [1.0] * L)]
        f = min(max(int(floor), 0), max(T // max(L, 1), 0))
        rest = T - f * L
        cont = [f + x for x in _largest_remainder(w, rest)] if rest > 0 else [f] * L
    else:
        raw = [ratio - (ratio - 1.0) * l / max(L - 1, 1) for l in range(L)]
        cont = _largest_remainder(raw, T)
    if not quant:
        return cont
    P = n_mem * 7 // 4 // 12 * 12
    tiers = [P, P // 2, P // 3, P // 4]
    if P % 4 or P % 3 or T * 12 % P:
        return cont
    counts = _tier_counts(L, T, tiers)
    if counts is None:
        return cont
    out = [0] * L
    if mode == "adaptive":
        order = sorted(range(L), key=lambda i: (-(imp[i] if imp else 0.0), i))
    else:
        order = list(range(L))
    k = 0
    for cnt, bud in zip(counts, tiers):
        for _ in range(cnt):
            out[order[k]] = int(bud)
            k += 1
    return out


def _tier_counts(L: int, T: int, tiers) -> list[int] | None:
    k = len(tiers)
    base = [T * t / sum(tiers) / t for t in tiers]
    snap = [L * t / sum(tiers) for t in tiers]
    best, bestd = (None, 1e18)
    if k != 4:
        return None
    for a in range(L + 1):
        for b in range(L + 1 - a):
            for c in range(L + 1 - a - b):
                d = L - a - b - c
                if a * tiers[0] + b * tiers[1] + c * tiers[2] + d * tiers[3] != T:
                    continue
                cand = [a, b, c, d]
                dist = sum((abs(x - y) for x, y in zip(cand, snap)))
                if dist < bestd:
                    best, bestd = (cand, dist)
    del base
    return best


def _largest_remainder(raw, T: int) -> list[int]:
    L = len(raw)
    raw = [max(float(x), 0.0) for x in raw]
    s = sum(raw)
    if s <= 0:
        raw, s = ([1.0] * L, float(L))
    tgt = [T * x / s for x in raw]
    base = [int(math.floor(x)) for x in tgt]
    rem = T - sum(base)
    if rem > 0:
        order = sorted(range(L), key=lambda i: (-(tgt[i] - base[i]), i))
        for i in order[:rem]:
            base[i] += 1
    elif rem < 0:
        order = sorted(range(L), key=lambda i: (tgt[i] - base[i], i))
        for i in order[: min(-rem, L)]:
            if base[i] > 1:
                base[i] -= 1
    return base


def lam_prefix(row: torch.Tensor, m: int) -> torch.Tensor:
    if row.numel() >= m:
        return row[:m].view(-1)
    return torch.cat([row, row.mean().expand(m - row.numel())]).view(-1)


class FilmHead(nn.Module):

    def __init__(self, n_layers, d, rank=64, slot=False, init=0.001):
        super().__init__()
        self.slot, self.d, self.rank = (bool(slot), int(d), int(rank))
        din = 2 * d if slot else d
        self.lo = nn.Parameter(torch.randn(n_layers, din, self.rank) * init)
        self.hi = nn.Parameter(torch.randn(n_layers, self.rank, d) / math.sqrt(max(self.rank, 1)))

    def forward(self, l: int, s: torch.Tensor, V: torch.Tensor | None = None) -> torch.Tensor:
        x = s
        if self.slot:
            if V is None:
                raise ValueError("--film-slot needs the slot values")
            x = torch.cat([s.unsqueeze(0).expand(V.shape[0], -1), V.reshape(V.shape[0], -1)], -1)
        return torch.tanh(x @ self.lo[l] @ self.hi[l])


def strat_indices(score: torch.Tensor, S: int, M: int) -> torch.Tensor:
    idx = []
    for k in range(M):
        a, b = (k * S // M, (k + 1) * S // M)
        if b <= a:
            b = min(a + 1, S)
        idx.append(a + int(score[a:b].argmax()))
    return torch.tensor(sorted(set(idx)), dtype=torch.long)


def _seg_mean(x: torch.Tensor, S: int, M: int, dev) -> torch.Tensor:
    seg = (torch.arange(S, device=dev) * M // S).clamp(max=M - 1)
    xs = x[0].permute(1, 0, 2).float()
    out = torch.zeros(M, xs.shape[1], xs.shape[2], device=dev)
    out.index_add_(0, seg, xs)
    cnt = torch.zeros(M, device=dev).index_add_(0, seg, torch.ones(S, device=dev))
    return out / cnt.clamp_min(1).view(-1, 1, 1)


def stratk_slots(ctx, S: int, M: int, cct, sct, score: torch.Tensor) -> list[tuple]:
    idx = strat_indices(score, S, M).to(cct.device)
    cos_sel, sin_sel = (cct[0][idx], sct[0][idx])
    slots = []
    for l in ctx.layers:
        K = l.keys[:, :, idx, :]
        V = l.values[:, :, idx, :]
        ku = L.rope_inv(l.keys.float(), cct, sct)
        km = _seg_mean(ku, S, M, cct.device).permute(1, 0, 2).unsqueeze(0)
        K2 = L.rope(km, cos_sel.unsqueeze(0), sin_sel.unsqueeze(0))
        slots.append((K2[0].permute(1, 0, 2), V[0].permute(1, 0, 2)))
    return slots


def per_head_norm(V: torch.Tensor):
    s = V.norm(dim=-1, keepdim=True).clamp_min(1e-06)
    return (V / s, s)


def rvq_encode(Vn: torch.Tensor, books, temp: float = 4.0):
    res = Vn
    acc = torch.zeros_like(Vn)
    codes, prefix, used, qs = ([], [], [], [])
    bonus = 0.0
    for B in books:
        dist = torch.cdist(res.detach().contiguous(), B.detach().contiguous())
        code = dist.argmin(-1)
        q = B[code]
        acc = acc + q
        codes.append(code)
        prefix.append(acc)
        qs.append(q)
        res = res - q.detach()
        with torch.no_grad():
            cnt = torch.bincount(code, minlength=B.shape[0])
            used.append(int((cnt > 0).sum()))
            pm = torch.softmax(-dist / max(float(temp), 1e-06), -1).mean(0)
            bonus = bonus - (pm.clamp_min(1e-09).log() * pm).sum() / math.log(B.shape[0])
    return (acc, torch.stack(codes), prefix, bonus, used, qs)


class CrossLayerLatent(nn.Module):

    def __init__(
        self,
        n_layers,
        d_in,
        d_lat,
        d_out,
        n_levels,
        n_code,
        enc_hidden=512,
        dec_hidden=256,
        emb_init=0.02,
    ):
        super().__init__()
        self.n_layers, self.d_in, self.d_lat, self.d_out = (n_layers, d_in, d_lat, d_out)
        self.n_levels, self.n_code = (n_levels, n_code)
        self.enc = nn.Sequential(
            nn.Linear(d_in, enc_hidden), nn.GELU(), nn.Linear(enc_hidden, d_lat)
        )
        self.dec = nn.Sequential(
            nn.Linear(2 * d_lat, dec_hidden), nn.GELU(), nn.Linear(dec_hidden, d_out)
        )
        nn.init.normal_(self.enc[-1].weight, std=1.0 / math.sqrt(d_lat))
        nn.init.zeros_(self.enc[-1].bias)
        self.lemb = nn.Parameter(torch.randn(n_layers, d_lat) * emb_init)
        self.book = nn.Parameter(torch.randn(n_levels, n_code, d_lat) / math.sqrt(d_lat))

    def encode(self, V_all: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.normalize(self.enc(V_all), dim=-1)

    def decode(self, zq: torch.Tensor) -> torch.Tensor:
        outs = [
            self.dec(torch.cat([zq, self.lemb[l].expand(zq.shape[0], -1)], -1))
            for l in range(self.n_layers)
        ]
        return torch.stack(outs, 1)

    def quantise(self, z: torch.Tensor, temp: float = 4.0):
        acc, codes, pref, bonus, used, qs = rvq_encode(z, list(self.book), temp=temp)
        return (acc + (z - z.detach()), acc, codes, pref, bonus, used, qs)


def quantise_bits(K: torch.Tensor, bits: int = 16, group: int = 128):
    if int(bits) >= 16:
        return K
    lev = 2 ** (int(bits) - 1) - 1
    D = int(K.shape[-1])
    g = min(int(group), D)
    Kr = K.reshape(K.shape[0], K.shape[1], D // g, g)
    scale = Kr.abs().amax(-1, keepdim=True).clamp_min(1e-08) / lev
    q = torch.round(Kr / scale).clamp(-lev - 1, lev)
    return (q * scale).reshape(K.shape)


class Writer:

    def __init__(self, path: str, n_mem: int, lm: L.LM, lam_scale: float = C.LAM_SCALE):
        sd = torch.load(path, map_location="cpu")
        st = sd.get("writer", sd.get("pooler", sd))
        self.args = sd.get("args") or {}
        self.kind = sd.get("writer_kind") or self.args.get("writer") or "vq"
        self.n_mem = n_mem
        self.lm = lm
        self.lam_scale = lam_scale
        self.step = sd.get("step")
        if self.kind == "gist":
            self._load_gist(st)
            return
        book = st["book"]
        if book.dim() == 2:
            book = book.unsqueeze(0)
        self.book = book.float()
        self.dec_w = st["dec_w"].float()
        self.dec_b = st["dec_b"].float()
        lam = st["lam"].float()
        self.trained_n_mem = lam.shape[1]
        self.lam = (
            lam if lam.shape[1] == n_mem else torch.full((lam.shape[0], n_mem), float(lam.mean()))
        )
        self.n_levels = self.book.shape[0]
        self.mix_segs = max(int(self.args.get("mix_segs", 64)), 1)
        self.n_anchor = int(self.args.get("n_anchor", 0))
        self.beta = float(st["beta"]) if "beta" in st else None
        self.replace = bool(int((self.args or {}).get("vq_replace", 0) or 0))
        self.vq_mode = str((self.args or {}).get("vq_mode", "residual") or "residual")
        self.quant = self.vq_mode == "quant"
        self.mem_mode = str((self.args or {}).get("mem_mode", "select") or "select")
        self.cluster_iters = int((self.args or {}).get("cluster_iters", 25) or 25)
        self.cluster_rope = bool(int((self.args or {}).get("cluster_rope", 0) or 0))
        self.cluster_val = str((self.args or {}).get("cluster_val", "mean") or "mean")
        self.assign_mean = bool(int((self.args or {}).get("assign_mean", 0) or 0))
        self.assign_rand = bool(int((self.args or {}).get("assign_rand", 0) or 0))
        self.assign_seed = int((self.args or {}).get("assign_seed", 7) or 7)
        self.k_bits = int((self.args or {}).get("k_bits", 16) or 16)
        self.vq_raw = bool(int((self.args or {}).get("vq_raw", 0) or 0))
        self.codec = st.get("codec") if isinstance(st, dict) else None
        self.code_temp = float((self.args or {}).get("code_temp", 4.0) or 4.0)
        self.vq_mixed = bool(int((self.args or {}).get("vq_mixed", 0) or 0))
        self.vq_mixed_frac = float((self.args or {}).get("vq_mixed_frac", 0.5) or 0.5)
        self.place = str((self.args or {}).get("place", "off") or "off")
        self.place_frac = float((self.args or {}).get("place_sur_frac", 0.0) or 0.0)
        self.place_seed = int((self.args or {}).get("place_seed", 1234) or 1234)
        self.place_front = float((self.args or {}).get("place_front", 0.166) or 0.0)
        self.place_n_sur = int(round(self.place_frac * int(n_mem))) if self.place != "off" else 0
        self.depth_split = str((self.args or {}).get("depth_split", "off") or "off")
        self.shared = bool(int((self.args or {}).get("vq_shared", 0) or 0))
        self.pq = self.vq_mode == "pq"
        self.sl = None
        self.rot = None
        self.book_pq = None
        if self.shared:
            ar = self.args or {}
            d_code = self.lm.n_kv_heads * self.lm.head_dim
            self.sl = CrossLayerLatent(
                int(self.lm.n_layers),
                int(self.lm.n_layers) * d_code,
                int(ar.get("latent_dim", 64)),
                d_code,
                int(ar.get("n_levels", 1)),
                int(ar.get("n_code", 1024)),
                enc_hidden=int(ar.get("enc_hidden", 512)),
                dec_hidden=int(ar.get("dec_hidden", 256)),
            )
            fk = {
                k[len("shared_latent.") :]: v
                for k, v in st.items()
                if k.startswith("shared_latent.")
            }
            if not fk:
                raise RuntimeError(
                    "checkpoint args say --vq-shared but carry no shared_latent.* tensors: refusing to evaluate a memory the trainer never produced"
                )
            self.sl.load_state_dict(fk)
            self.sl = self.sl.to(self.lm.device).eval()
            for p in self.sl.parameters():
                p.requires_grad_(False)
        if self.pq:
            if "rot" not in st or "book_pq" not in st:
                raise RuntimeError(
                    "checkpoint args say --vq-mode pq but carry no rot/book_pq: refusing to evaluate a memory the trainer never produced"
                )
            self.rot = st["rot"].float().to(self.lm.device)
            self.book_pq = st["book_pq"].float().to(self.lm.device)
            self.pq_sub = int(self.book_pq.shape[1])
            self.pq_bits = int(round(math.log2(int(self.book_pq.shape[2]))))
        self.book_q = None
        if self.quant and (not self.shared):
            bq = st.get("book_q")
            if bq is None:
                raise RuntimeError(
                    "checkpoint args say --vq-mode quant but carry no book_q: refusing to evaluate a memory the trainer never produced"
                )
            if int(bq.shape[1]) != int(self.lm.n_layers):
                raise RuntimeError(
                    f"book_q has {int(bq.shape[1])} layer banks, model has {self.lm.n_layers}"
                )
            self.book_q = bq.float().to(self.lm.device)
            ar = self.args or {}
            self.pl_cfg = [(int(ar.get("n_levels", 1)), int(ar.get("n_code", 1024)))] * int(
                self.lm.n_layers
            )
            if ar.get("alloc"):
                for part in str(ar["alloc"]).split(","):
                    band, spec = part.split(":")
                    lev, nc = spec.strip().split("x")
                    lo, _, hi = band.partition("-")
                    for l in range(int(lo), int(hi or lo) + 1):
                        self.pl_cfg[l % int(self.lm.n_layers)] = (int(lev), int(nc))
        self._vcheck = os.environ.get("KV_VCHECK", "") not in ("", "0")
        self._vchecked = False
        self._load_merge(st)
        self._load_cons(st)
        self._load_abs(st)
        self._load_plan(sd, st)

    def _load_plan(self, sd: dict, st: dict):
        self.budgets = None
        self.film = None
        self.film_w = 0.0
        bud = sd.get("layer_budgets")
        if bud:
            bud = [int(x) for x in bud]
            if len(bud) != self.lm.n_layers:
                raise RuntimeError(
                    f"layer_budgets has {len(bud)} entries, model has {self.lm.n_layers} layers"
                )
            if len(set(bud)) == 1 and bud[0] == self.trained_n_mem:
                bud = None
            self.budgets = bud
        self.film_w = float(self.args.get("film_w", 0.0) or 0.0)
        fk = {k[len("film.") :]: v for k, v in st.items() if k.startswith("film.")}
        if fk:
            if self.kind != "vq":
                raise RuntimeError(f"film.* weights with writer kind {self.kind!r}")
            d = self.lm.n_kv_heads * self.lm.head_dim
            self.film = FilmHead(
                self.lm.n_layers,
                d,
                rank=int(self.args.get("film_rank", 64)),
                slot=bool(int(self.args.get("film_slot", 0) or 0)),
            )
            self.film.load_state_dict(fk)
            self.film = self.film.to(self.lm.device).eval()
            for p in self.film.parameters():
                p.requires_grad_(False)
            print(
                f"[film] loaded w={self.film_w:g} rank={self.film.rank} slot={int(self.film.slot)}{('  (w=0: OFF)' if self.film_w == 0 else '')}",
                flush=True,
            )

    def _load_merge(self, st: dict):
        self.merge_mode = "off"
        self.merge_g = None
        self.merge_rand = False
        self.merge_kmode = "inv"
        self.merge_w = "uniform"
        self.merge_center = False
        self.merge_max = float(self.args.get("merge_max", 0.3) or 0.3)
        self.merge_layer_idx = (
            int(self.args.get("code_layer", self.lm.n_layers - 1)) % self.lm.n_layers
        )
        mode = str(self.args.get("merge", "off") or "off")
        if mode == "off":
            if "merge_g" in st:
                raise RuntimeError(
                    "checkpoint carries merge_g weights but its args say --merge off: refusing to evaluate a memory the args and the tensors disagree about"
                )
            return
        if mode not in ("learn", "fix"):
            raise RuntimeError(f"unknown --merge mode {mode!r} in checkpoint args")
        if self.kind != "vq":
            raise RuntimeError(
                f"--merge checkpoint with writer kind {self.kind!r}: only the vq path mirrors the merge"
            )
        if "merge_g" not in st:
            raise RuntimeError(
                "checkpoint was trained with --merge but carries no merge_g; refusing to evaluate a memory the trainer never produced"
            )
        g = st["merge_g"].float().reshape(-1)
        if int(g.numel()) != int(self.lm.n_layers):
            raise RuntimeError(
                f"merge_g has {int(g.numel())} entries, model has {self.lm.n_layers} layers"
            )
        if mode == "learn":
            g = g.clamp(0.0, self.merge_max)
        if os.environ.get("KV_MERGE_G0", "") not in ("", "0"):
            print("[merge] KV_MERGE_G0 set -> every gamma := 0 (weights untouched)", flush=True)
            g = torch.zeros_like(g)
        self.merge_mode = mode
        self.merge_g = g
        self.merge_rand = bool(int(self.args.get("merge_rand", 0) or 0))
        self.merge_kmode = str(self.args.get("merge_kmode", "inv") or "inv")
        self.merge_w = str(self.args.get("merge_w", "uniform") or "uniform")
        self.merge_center = bool(int(self.args.get("merge_center", 0) or 0))
        print(
            f"[merge] mode={mode} gamma mean={float(g.mean()):+.4f} range=[{float(g.min()):+.4f},{float(g.max()):+.4f}] rand={int(self.merge_rand)} kmode={self.merge_kmode} w={self.merge_w} center={int(self.merge_center)} layer={self.merge_layer_idx}",
            flush=True,
        )

    def _load_abs(self, st: dict):
        self.abs = None
        self.na_scale = 0.0
        abs_keys = {k[len("abs.") :]: v for k, v in st.items() if k.startswith("abs.")}
        if not abs_keys:
            if int(self.args.get("absc", 0) or 0):
                raise RuntimeError(
                    "checkpoint was trained with --absc but carries no abs.* weights; refusing to evaluate a memory the trainer never produced"
                )
            return
        if self.kind != "vq":
            raise RuntimeError(
                f"--absc checkpoint with writer kind {self.kind!r}: only the vq path mirrors the absorption channel"
            )
        code_layer = int(self.args.get("code_layer", self.lm.n_layers - 1))
        layers = C.parse_layers(self.args.get("fps_layers", C.FPS_LAYERS), self.lm.n_layers)
        own_book = "book2" in abs_keys
        if int(self.args.get("abs_book", 0) or 0) and (not own_book):
            raise RuntimeError("checkpoint args say --abs-book but there is no abs.book2")
        self.abs = AbsChannel(
            self.lm.n_layers,
            self.n_mem,
            self.lm.n_kv_heads,
            self.lm.head_dim,
            n_code=int(self.book.shape[1]),
            code_temp=C.CODE_TEMP,
            code_layer=code_layer % self.lm.n_layers,
            layers=layers,
            scope=self.args.get("abs_scope", "cover"),
            alpha=float(self.args.get("abs_alpha", 0.5)),
            glob=bool(self.args.get("abs_global", 0) or 0),
            na_max=float(self.args.get("na_max", 0.2)),
            own_book=own_book,
            shuffle=bool(int(self.args.get("abs_shuffle", 0) or 0)),
        )
        self.abs.load_state_dict(abs_keys)
        self.abs = self.abs.to(self.lm.device).eval()
        for p in self.abs.parameters():
            p.requires_grad_(False)
        self.na_scale = float(os.environ.get("KV_NA_SCALE", "1.0"))
        self.abs.na_scale = self.na_scale
        print(
            f"[abs] loaded scope={self.abs.scope} alpha={self.abs.alpha:g} global={int(self.abs.glob)} book2={int(self.abs.own_book)} shuf={int(self.abs.shuffle)} mu={float(self.abs.mu.mean()):+.4f} mu_scale={self.na_scale:g}{('  (MODULE FORCED OFF)' if self.na_scale == 0 else '')}",
            flush=True,
        )

    def _load_cons(self, st: dict):
        self.cons = None
        self.nu_scale = 0.0
        cons_keys = {k[len("cons.") :]: v for k, v in st.items() if k.startswith("cons.")}
        if not cons_keys:
            if int(self.args.get("consolidate", 0) or 0):
                raise RuntimeError(
                    "checkpoint was trained with --consolidate but carries no cons.* weights; refusing to evaluate a memory the trainer never produced"
                )
            return
        if self.kind != "vq":
            raise RuntimeError(
                f"--consolidate checkpoint with writer kind {self.kind!r}: only the vq path mirrors the consolidator"
            )
        from consol import SlotConsolidator

        rank = int(self.args.get("cons_rank", 32))
        attn = not bool(self.args.get("cons_nox", 0) or 0)
        self.cons = SlotConsolidator(
            self.lm.n_layers, self.lm.n_kv_heads, self.lm.head_dim, rank=rank, attn=attn
        )
        self.cons.load_state_dict(cons_keys)
        self.cons = self.cons.to(self.lm.device).eval()
        for p in self.cons.parameters():
            p.requires_grad_(False)
        self.nu_scale = float(os.environ.get("KV_NU_SCALE", "1.0"))
        print(
            f"[cons] loaded rank={rank} mode={('cross-slot-attn' if attn else 'per-slot-mlp(nox)')} nu={float(self.cons.nu):+.4f} nu_scale={self.nu_scale:g}{('  (MODULE FORCED OFF)' if self.nu_scale == 0 else '')}",
            flush=True,
        )

    def _load_gist(self, st: dict):
        q = st["q"]
        heads = int(self.args.get("gist_heads", 8))
        mlp = float(self.args.get("gist_mlp", 4.0))
        self.gist = GistQuery(
            q.shape[0],
            q.shape[1],
            n_heads=heads,
            mlp_ratio=mlp,
            qtemp=int(self.args.get("gist_qtemp", 0)),
            qgain=float(self.args.get("gist_qgain", 6.0)),
            resid=int(self.args.get("gist_resid", 0)),
            renorm=int(self.args.get("gist_renorm", 0)),
        )
        self.gist.load_state_dict(st)
        self.gist = self.gist.to(self.lm.device).eval()
        for p in self.gist.parameters():
            p.requires_grad_(False)
        self.gist.ready = True
        self.gist.zchecked = True
        self.trained_n_mem = int(q.shape[0])
        self.n_levels = 0
        self.mix_segs = 0
        self.n_anchor = 0
        self.beta = None

    def codes(self, ctx, idx: torch.Tensor, cct, sct, code_layer: int) -> torch.Tensor:
        layer = ctx.layers[code_layer % self.lm.n_layers]
        k = layer.keys[0].unsqueeze(0).float()
        khat = L.rope_inv(k, cct, sct)[0]
        feat = khat.index_select(1, idx).permute(1, 0, 2).reshape(idx.numel(), -1)
        feat = feat - feat.mean(0, keepdim=True)
        res = torch.nn.functional.normalize(feat, dim=-1)
        out = []
        for lev in range(self.n_levels):
            b = self.book[lev].to(res.device)
            bn = torch.nn.functional.normalize(b - b.mean(0, keepdim=True), dim=-1)
            logits = torch.nn.functional.normalize(res, dim=-1) @ bn.T * C.CODE_TEMP
            code = logits.argmax(-1)
            out.append(code)
            res = res - b[code]
        return torch.stack(out)

    def slots(
        self, ctx, idx: torch.Tensor, cct, sct, code_layer: int, lam_scale: float | None = None
    ) -> list[tuple]:
        if self.kind == "gist":
            print(
                f"[gist] branch=gist writer={type(self).__name__} kind={self.kind} trained_n_mem={self.trained_n_mem} n_mem={self.n_mem}",
                flush=True,
            )
            return self._slots_gist(ctx)
        scale = self.lam_scale if lam_scale is None else lam_scale
        dev = self.lm.device
        if self.shared:
            return self._slots_shared(ctx, idx)
        if self.pq:
            return self._slots_pq(ctx, idx)
        if self.quant:
            if getattr(self, "assign_mean", False):
                S = int(ctx.layers[0].keys.shape[2])
                assign = assign_nearest(
                    ctx,
                    idx,
                    S,
                    code_layer,
                    cct,
                    sct,
                    rand_seed=self.assign_seed if getattr(self, "assign_rand", False) else None,
                    dev=dev,
                )
                return self._slots_cluster(ctx, idx, assign)
            if getattr(self, "mem_mode", "select") == "cluster":
                cidx, assign, _cen = cluster_indices(
                    ctx,
                    int(ctx.layers[0].keys.shape[2]),
                    int(self.n_mem),
                    code_layer,
                    cct,
                    sct,
                    iters=self.cluster_iters,
                    use_rope=bool(self.cluster_rope),
                    dev=dev,
                )
                return self._slots_cluster(ctx, cidx, assign)
            return self._slots_quant(ctx, idx)
        book = self.book.to(dev)
        codes = self.codes(ctx, idx, cct, sct, code_layer)
        e = sum((book[lev][codes[lev]] for lev in range(self.n_levels)))
        if self.kind in ("softmix", "softmix_anchor") and self.beta is not None:
            return self._slots_mix(ctx, idx, e, scale)
        if self.budgets is not None:
            return self._slots_budget(ctx, idx, e, scale)
        M = idx.numel()
        cos_p = cct[0].index_select(0, idx).unsqueeze(0) if self.cons is not None else None
        sin_p = sct[0].index_select(0, idx).unsqueeze(0) if self.cons is not None else None
        if self.abs is not None:
            self.abs.prepare(ctx, idx)
            self.abs.select2(book)
            abs_gate = self.abs.gate()
            abs_mask = self.abs.mask_view()
        mplan = self.merge_plan_of(
            ctx, S=int(ctx.layers[0].keys.shape[2]), idx=idx, cct=cct, sct=sct
        )
        vc = {"d": [], "c2": [], "cmax": [], "cmed": [], "p2": [], "rel": []}
        out = []
        for l, layer in enumerate(ctx.layers):
            K = layer.keys[0].index_select(1, idx).permute(1, 0, 2)
            V = layer.values[0].index_select(1, idx).permute(1, 0, 2).float()
            dV = (e @ self.dec_w[l].to(dev).T + self.dec_b[l].to(dev)).reshape(
                M, self.lm.n_kv_heads, self.lm.head_dim
            )
            lam = self._lam_for(l, M, dev) * scale
            if mplan is not None:
                V = self.merge_mix(ctx, l, mplan, V)
            Vt = dV if self.replace else V + lam * dV
            if self._vcheck and (not self._vchecked):
                vc["d"].append(l)
                _a = Vt.reshape(int(Vt.shape[0]), -1).float()
                _b = V.reshape(int(V.shape[0]), -1).float()
                _ac = _a - _a.mean(0, keepdim=True)
                _bc = _b - _b.mean(0, keepdim=True)
                _na, _nb = (_ac.norm(dim=0), _bc.norm(dim=0))
                _ok = (_na > 1e-06) & (_nb > 1e-06)
                if bool(_ok.any()):
                    _c = (_ac[:, _ok] * _bc[:, _ok]).sum(0) / (_na[_ok] * _nb[_ok])
                    vc["c2"].append(float((_c**2).mean()))
                    vc["cmax"].append(float(_c.abs().max()))
                    vc["cmed"].append(float(_c.abs().median()))
                    _bp = torch.roll(_bc, 1, 0)
                    _cp = (_ac[:, _ok] * _bp[:, _ok]).sum(0) / (_na[_ok] * _nb[_ok])
                    vc["p2"].append(float((_cp**2).mean()))
                vc["rel"].append(float((Vt - V).norm() / V.norm().clamp_min(1e-06)))
            if self.cons is not None:
                Vt = Vt + self.cons.one(
                    l, layer.keys[0], layer.values[0], idx, cos_p, sin_p, nu_scale=self.nu_scale
                )
            if self.abs is not None:
                Vt = Vt + (abs_gate[l] * abs_mask).view(-1, 1, 1) * self.abs.delta(l, V)
            out.append((K.float(), Vt))
        if self.film is not None:
            out = self._film(out, ctx)
        if self._vcheck and (not self._vchecked) and vc["d"]:
            self._vchecked = True
            import statistics as _st

            print(
                f"[vcheck] replace={int(self.replace)} M={int(idx.numel())} layers={len(vc['d'])} mean corr^2(V',V_orig)={(_st.mean(vc['c2']) if vc['c2'] else float('nan')):.3e} max|corr|={(max(vc['cmax']) if vc['cmax'] else float('nan')):.3e} median|corr|={_st.median(vc['cmed']):.3e} perm-null corr^2={_st.mean(vc['p2']):.3e} max rel|V'-V|={max(vc['rel']):.3f}",
                flush=True,
            )
        return out

    def _gather_vn(self, ctx, idx: torch.Tensor):
        Vs, Ss, Ks = ([], [], [])
        for layer in ctx.layers:
            K = layer.keys[0].index_select(1, idx).permute(1, 0, 2).float()
            V = layer.values[0].index_select(1, idx).permute(1, 0, 2).float()
            Vn, s = per_head_norm(V)
            Vs.append(Vn)
            Ss.append(s)
            Ks.append(K)
        return (torch.stack(Vs, 1), torch.stack(Ss, 1), Ks)

    def _slots_shared(self, ctx, idx: torch.Tensor) -> list[tuple]:
        M = int(idx.numel())
        H, D = (self.lm.n_kv_heads, self.lm.head_dim)
        Vr, Ssc, Ks = self._gather_vn(ctx, idx)
        z = self.sl.encode(Vr.reshape(M, -1))
        zq, acc, _codes, _pref, _bonus, _used, _qs = self.sl.quantise(z, temp=self.code_temp)
        U = torch.nn.functional.normalize(
            self.sl.decode(zq).reshape(M, self.lm.n_layers, H, D), dim=-1
        )
        Vq = U * Ssc
        if self._vcheck and (not self._vchecked):
            self._vchecked = True
            a = Vq.reshape(M, self.lm.n_layers, -1)
            b = (Vr * Ssc).reshape(M, self.lm.n_layers, -1)
            c = torch.nn.functional.cosine_similarity(a, b, dim=-1).mean(0)
            print(
                f"[vcheck] shared M={M} d={self.sl.d_lat} levels={self.sl.n_levels} cos={float(c.mean()):.4f} early={float(c[:7].mean()):.4f} late={float(c[21:].mean()):.4f} codebits/slot={self.sl.n_levels * int(round(math.log2(self.sl.n_code)))}",
                flush=True,
            )
        return [(Ks[l], Vq[:, l].contiguous()) for l in range(self.lm.n_layers)]

    def _slots_pq(self, ctx, idx: torch.Tensor) -> list[tuple]:
        M = int(idx.numel())
        H, D = (self.lm.n_kv_heads, self.lm.head_dim)
        Vr, Ssc, Ks = self._gather_vn(ctx, idx)
        bs = D * H // self.pq_sub
        out = []
        for l in range(self.lm.n_layers):
            Vn = Vr[:, l].reshape(M, H * D)
            R = self.rot[l]
            Vt = Vn @ R.t()
            parts = []
            for s in range(self.pq_sub):
                sl = slice(s * bs, (s + 1) * bs)
                code = torch.cdist(Vt[:, sl].contiguous(), self.book_pq[l, s]).argmin(-1)
                parts.append(self.book_pq[l, s][code])
            Vrec = torch.cat(parts, 1) @ R
            out.append((Ks[l], Vrec.reshape(M, H, D) * Ssc[:, l]))
        return out

    def _slots_quant(self, ctx, idx: torch.Tensor) -> list[tuple]:
        dev = self.lm.device
        M = int(idx.numel())
        n_real = int(round(self.vq_mixed_frac * M)) if self.vq_mixed else 0
        n_real = min(max(n_real, 0), M)
        out = []
        for l, layer in enumerate(ctx.layers):
            K = layer.keys[0].index_select(1, idx).permute(1, 0, 2).float()
            V = layer.values[0].index_select(1, idx).permute(1, 0, 2).float()
            if n_real >= M:
                Vt = V
            else:
                Vc = V[n_real:]
                Vn, s = per_head_norm(Vc)
                mc = int(Vc.shape[0])
                nlev_l, ncod_l = self.pl_cfg[l]
                acc, codes, pref, _bonus, _used, _qs = rvq_encode(
                    Vn.reshape(mc, -1),
                    [self.book_q[lev, l, :ncod_l] for lev in range(nlev_l)],
                    temp=self.code_temp,
                )
                dmask = depth_deep_mask(mc, max(n_sur - n_real, 0), self.depth_split, Vn.device)
                acc = depth_pick(acc, pref, dmask)
                Vq = acc.reshape(mc, self.lm.n_kv_heads, self.lm.head_dim) * s
                Vt = Vq if n_real == 0 else torch.cat([V[:n_real], Vq], 0)
                if self._vcheck and (not self._vchecked):
                    _a = Vq.reshape(mc, -1)
                    _b = Vc.reshape(mc, -1)
                    _c = torch.nn.functional.cosine_similarity(_a, _b, dim=-1)
                    print(
                        f"[vcheck] quant M={M} real={n_real} layer={l} cos={float(_c.mean()):.4f} rel={float((_a - _b).norm() / _b.norm().clamp_min(1e-06)):.4f} k_bits={self.k_bits}",
                        flush=True,
                    )
                    if l == len(ctx.layers) - 1:
                        self._vchecked = True
            K = quantise_bits(K, self.k_bits, self.lm.head_dim)
            out.append((K, Vt))
        return out

    def _codec_fwd(self, l: int, rows: torch.Tensor) -> torch.Tensor:
        c = (self.codec or {}).get(int(l))
        if not c:
            return rows
        mu = c["mu"].to(rows.device).float()
        R = c["R"].to(rows.device).float()
        sg = c["sigma"].to(rows.device).float()
        return (rows - mu) @ R / sg

    def _codec_inv(self, l: int, z: torch.Tensor) -> torch.Tensor:
        c = (self.codec or {}).get(int(l))
        if not c:
            return z
        mu = c["mu"].to(z.device).float()
        R = c["R"].to(z.device).float()
        sg = c["sigma"].to(z.device).float()
        return z * sg @ R.t() + mu

    def _slots_cluster(self, ctx, idx: torch.Tensor, assign: torch.Tensor) -> list[tuple]:
        dev = self.lm.device
        H, D = (self.lm.n_kv_heads, self.lm.head_dim)
        M = int(idx.numel())
        S = int(ctx.layers[0].keys.shape[2])
        cnt = torch.bincount(assign, minlength=M).float().clamp_min(1.0)
        out = []
        for l, layer in enumerate(ctx.layers):
            K = layer.keys[0].index_select(1, idx).permute(1, 0, 2).float()
            vp = layer.values[0].permute(1, 0, 2).float()
            sums = torch.zeros(M, H, D, device=dev, dtype=torch.float32)
            sums.index_add_(0, assign, vp)
            Vmean = sums / cnt.view(-1, 1, 1)
            if self.cluster_val == "medoid":
                Vmean = vp.index_select(0, idx)
            if getattr(self, "vq_raw", False):
                Kq = quantise_bits(K, self.k_bits, D)
                if self._vcheck and (not self._vchecked):
                    _c = torch.nn.functional.cosine_similarity(
                        Vmean.reshape(M, -1), Vmean.reshape(M, -1), dim=-1
                    )
                    print(
                        f"[vcheck] raw M={M} S={S} layer={l} cos(V,Vmean)={float(_c.mean()):.4f} k_bits={self.k_bits}",
                        flush=True,
                    )
                    if l == len(ctx.layers) - 1:
                        self._vchecked = True
                out.append((Kq, Vmean))
                continue
            Vn, s = per_head_norm(Vmean)
            nlev_l, ncod_l = self.pl_cfg[l]
            acc, _codes, pref, _bonus, _used, _qs = rvq_encode(
                self._codec_fwd(l, Vn.reshape(M, -1)),
                [self.book_q[lev, l, :ncod_l] for lev in range(nlev_l)],
                temp=self.code_temp,
            )
            dmask = depth_deep_mask(M, self.place_n_sur, self.depth_split, Vn.device)
            acc = depth_pick(acc, pref, dmask)
            Vq = self._codec_inv(l, acc).reshape(M, H, D) * s
            Kq = quantise_bits(K, self.k_bits, D)
            if self._vcheck and (not self._vchecked):
                _a = Vq.reshape(M, -1)
                _b = Vmean.reshape(M, -1)
                _c = torch.nn.functional.cosine_similarity(_a, _b, dim=-1)
                _m = torch.nn.functional.cosine_similarity(
                    _a, vp.index_select(0, idx).reshape(M, -1), dim=-1
                )
                print(
                    f"[vcheck] cluster M={M} S={S} layer={l} cos(Vq,Vmean)={float(_c.mean()):.4f} cos(Vq,Vmed)={float(_m.mean()):.4f} k_bits={self.k_bits}",
                    flush=True,
                )
                if l == len(ctx.layers) - 1:
                    self._vchecked = True
            out.append((Kq, Vq))
        return out

    def merge_plan_of(self, ctx, S: int, idx: torch.Tensor, cct, sct):
        if getattr(self, "merge_mode", "off") == "off":
            return None
        w = None
        if getattr(self, "merge_w", "uniform") == "surprisal":
            w = getattr(ctx, "mg_w", None)
            if w is None:
                raise RuntimeError(
                    "checkpoint was trained with --merge-w surprisal but this cache carries no mg_w: the evaluation would merge with different weights than training did"
                )
        return merge_assign(
            ctx,
            int(S),
            idx,
            int(self.merge_layer_idx),
            cct,
            sct,
            kmode=self.merge_kmode,
            rand=bool(self.merge_rand),
            w=w,
            center=bool(self.merge_center),
        )

    def merge_mix(self, ctx, l: int, plan: dict, v_sel: torch.Tensor) -> torch.Tensor:
        g = float(self.merge_g[l])
        if g == 0.0:
            return v_sel
        mg = merge_layer(ctx, l, plan, v_sel)
        return (1.0 - g) * v_sel + g * mg

    def fps_pool(self, cache, S: int, layers, dev):
        if getattr(self, "vq_mixed", False):
            return mixed_indices(cache, int(S), int(self.n_mem), self.vq_mixed_frac, layers, dev)[0]
        if getattr(self, "place", "off") != "off":
            idx, nr = place_indices(
                cache,
                int(S),
                int(self.n_mem),
                self.place_frac,
                layers,
                dev,
                rule=self.place,
                seed=self.place_seed,
                front=self.place_front,
            )
            self.place_n_sur = int(nr)
            return idx
        if self.budgets is None:
            return None
        return fps_order(cache, int(S), min(max(self.budgets), int(S)), layers, dev)

    def _film(self, out: list[tuple], ctx) -> list[tuple]:
        H, D = (self.lm.n_kv_heads, self.lm.head_dim)
        for l, (K, V) in enumerate(out):
            s = ctx.layers[l].values[0].float().mean(1).reshape(-1)
            g = self.film(l, s, V if self.film.slot else None)
            g = g.view(V.shape[0] if self.film.slot else 1, H, D)
            out[l] = (K, V * (1.0 + self.film_w * g))
        return out

    def _slots_budget(self, ctx, idx: torch.Tensor, e: torch.Tensor, scale: float) -> list[tuple]:
        if getattr(self, "merge_mode", "off") != "off":
            raise RuntimeError(
                "--merge needs the uniform writer: a layer that no longer holds a centre cannot carry its cluster's average"
            )
        dev = self.lm.device
        H, D = (self.lm.n_kv_heads, self.lm.head_dim)
        P = int(idx.numel())
        out = []
        for l, layer in enumerate(ctx.layers):
            Ml = min(int(self.budgets[l]), P)
            idl = idx[:Ml]
            K = layer.keys[0].index_select(1, idl).permute(1, 0, 2)
            V = layer.values[0].index_select(1, idl).permute(1, 0, 2).float()
            dV = (e[:Ml] @ self.dec_w[l].to(dev).T + self.dec_b[l].to(dev)).reshape(Ml, H, D)
            lam = lam_prefix(self.lam[l], Ml).to(dev) * scale
            Vt = V + lam.view(-1, 1, 1) * dV
            if self.film is not None:
                s = layer.values[0].float().mean(1).reshape(-1)
                g = self.film(l, s, Vt if self.film.slot else None)
                g = g.view(Vt.shape[0] if self.film.slot else 1, H, D)
                Vt = Vt * (1.0 + self.film_w * g)
            if Ml < P:
                src = torch.arange(P, device=Vt.device) % Ml
                K = K.index_select(0, src)
                Vt = Vt.index_select(0, src)
            out.append((K.float(), Vt))
        return out

    def _slots_mix(self, ctx, idx: torch.Tensor, e: torch.Tensor, scale: float) -> list[tuple]:
        dev = self.lm.device
        H, D = (self.lm.n_kv_heads, self.lm.head_dim)
        M = idx.numel()
        A = min(max(self.n_anchor, 0), M)
        tail = M - A
        S = int(ctx.layers[0].keys.shape[2])
        beta = min(max(self.beta, 0.1), 20.0)
        bnd = torch.linspace(0, S, self.mix_segs + 1, device=dev).long()
        sid = torch.bucketize(torch.arange(S, device=dev), bnd[1:-1])
        cnt = torch.bincount(sid, minlength=self.mix_segs).clamp_min(1).float()
        out = []
        for l, layer in enumerate(ctx.layers):
            k, v = (layer.keys[0], layer.values[0])
            Kbar = torch.zeros(H, self.mix_segs, D, device=dev, dtype=torch.float32)
            Vbar = torch.zeros_like(Kbar)
            Kbar.index_add_(1, sid, k.float()).div_(cnt.view(1, -1, 1))
            Vbar.index_add_(1, sid, v.float()).div_(cnt.view(1, -1, 1))
            K = k.index_select(1, idx).permute(1, 0, 2).float()
            if tail > 0:
                Kh = K[A:].permute(1, 0, 2).float()
                lg = torch.einsum("hmd,hkd->hmk", Kh, Kbar) * (D ** (-0.5) * beta)
                w = torch.softmax(lg, -1)
                Vm = torch.einsum("hmk,hkd->hmd", w, Vbar).permute(1, 0, 2)
                dV = (e[A:] @ self.dec_w[l].to(dev).T + self.dec_b[l].to(dev)).reshape(tail, H, D)
                lam = self._lam_for(l, M, dev)[A:] * scale
                Vt = Vm + lam * dV
                if A > 0:
                    Va = v.index_select(1, idx[:A]).permute(1, 0, 2).float()
                    V = torch.cat([Va, Vt], 0)
                else:
                    V = Vt
            else:
                V = v.index_select(1, idx).permute(1, 0, 2).float()
            out.append((K, V))
        return out

    def _slots_gist(self, ctx) -> list[tuple]:
        h = getattr(ctx, "gist_h", None)
        if h is None:
            raise RuntimeError("gist writer: history hidden states were not captured")
        S = int(ctx.layers[0].keys.shape[2])
        if int(h.shape[1]) != S:
            raise RuntimeError(f"gist writer: H rows {int(h.shape[1])} != S {S}")
        with torch.no_grad():
            z = self.gist(h.to(self.lm.device))
            z = z.to(torch.bfloat16).unsqueeze(0)
            return build_gist_slots(self.lm.model, z, S)

    def _lam_for(self, layer: int, M: int, dev) -> torch.Tensor:
        v = self.lam[layer]
        if v.numel() < M:
            v = torch.full((M,), float(self.lam.mean()))
        return v.to(dev)[:M].view(-1, 1, 1)


def turn_bounds(lm, msgs, S: int, sys_prompt: str) -> list[int]:
    texts = [sys_prompt] + [str(t) for _, t in msgs]
    chars = [len(t) + 8 for t in texts]
    tot = max(1, sum(chars))
    out = [0]
    acc = 0
    for c in chars:
        acc += c
        out.append(max(out[-1] + 1, int(round(S * acc / tot))))
    out[-1] = S
    for k in range(len(out) - 2, -1, -1):
        out[k] = min(out[k], out[k + 1] - 1)
    out[0] = 0
    return out


def turn_indices(bounds: list[int], M: int, device) -> torch.Tensor:
    n = len(bounds) - 1
    if n <= 0:
        return torch.arange(M, device=device)
    lens = [max(1, bounds[i + 1] - bounds[i]) for i in range(n)]
    tot = sum(lens)
    floor = 1 if n <= M // 2 else 0
    alloc = [max(floor, int(round(M * l / tot))) for l in lens]
    while sum(alloc) > M:
        j = max(range(n), key=lambda i: alloc[i])
        if alloc[j] <= floor:
            break
        alloc[j] -= 1
    while sum(alloc) < M:
        j = max(range(n), key=lambda i: lens[i] / (alloc[i] + 1))
        alloc[j] += 1
    idx: list[int] = []
    for i in range(n):
        a, b = (bounds[i], bounds[i + 1])
        k = min(alloc[i], b - a)
        if k <= 0:
            continue
        if k >= b - a:
            idx += list(range(a, b))
        else:
            step = (b - a) / k
            idx += [a + int((j + 0.5) * step) for j in range(k)]
    idx = sorted(set((min(x, bounds[-1] - 1) for x in idx)))
    return torch.tensor(idx[:M], device=device, dtype=torch.long)


NUM_WORDS = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "hundred",
    "thousand",
    "once",
    "twice",
)
MONTHS = (
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
)


def value_mask(tok, ids: torch.Tensor) -> torch.Tensor:
    import re

    out = []
    for tid in ids[0].tolist():
        s = tok.convert_ids_to_tokens(int(tid)) or ""
        core = s.replace("Ġ", "").replace("Ċ", "").strip().lower()
        ok = bool(re.search("\\d", core)) or core in NUM_WORDS or core in MONTHS
        out.append(ok)
    return torch.tensor(out, device=ids.device)


def value_window_indices(mask: torch.Tensor, S: int, n_anchor: int, win: int, device):
    pos = mask.nonzero().flatten()[:S]
    if pos.numel() == 0:
        return torch.zeros(0, dtype=torch.long, device=device)
    if pos.numel() > n_anchor:
        sel = torch.linspace(0, pos.numel() - 1, n_anchor).round().long().to(pos.device)
        pos = pos[sel].unique()
    half = max(1, win // 2)
    keep = torch.zeros(S, dtype=torch.bool, device=device)
    for p in pos.tolist():
        keep[max(0, p - half) : min(S, p + half + 1)] = True
    idx = keep.nonzero().flatten()
    if idx.numel() > n_anchor * win:
        sel = torch.linspace(0, idx.numel() - 1, n_anchor * win).round().long().to(idx.device)
        idx = idx[sel].unique()
    return idx


def adaptive_indices(cache, S: int, M: int, tb: list[int], layers, device):
    n_turn = len(tb) - 1
    if 0 < n_turn <= M // 2:
        return (turn_indices(tb, M, device), "turn")
    return (fps_indices(cache, S, M, layers, device), "fps")


def mix_indices(cache, S: int, M: int, layers, device, score=None, frac: float = 0.5):
    if score is None:
        score = score_v(cache, S, layers)
    s = score[0] if score.dim() == 2 else score
    n_fps = max(1, int(round(M * (1.0 - frac))))
    a = fps_indices(cache, S, n_fps, layers, device)
    top = torch.topk(s, min(M - n_fps, S)).indices.to(device)
    idx = torch.unique(torch.cat([a, top]))
    return idx.sort().values[:M]


def nll_score(model, ids: torch.Tensor) -> torch.Tensor:
    import torch as _t

    dev = next(model.parameters()).device
    ids = ids.to(dev)
    with _t.no_grad():
        out = model(input_ids=ids)
        logp = _t.log_softmax(out.logits[0].float(), dim=-1)
    tgt = ids[0, 1:]
    nll = -logp[:-1].gather(1, tgt.unsqueeze(1)).squeeze(1)
    pad = _t.zeros(1, device=nll.device, dtype=nll.dtype)
    return _t.cat([pad, nll])


def nll_score_chunk(model, ids: torch.Tensor, chunk: int = 2048) -> torch.Tensor:
    dev = next(model.parameters()).device
    ids = ids.to(dev)
    n = int(ids.shape[1])
    out = torch.zeros(n, device=dev, dtype=torch.float32)
    with torch.no_grad():
        logits = model(input_ids=ids).logits[0]
        for a in range(1, n, chunk):
            b = min(a + chunk, n)
            logp = torch.log_softmax(logits[a - 1 : b - 1].float(), dim=-1)
            out[a:b] = -logp.gather(1, ids[0, a:b].unsqueeze(1)).squeeze(1)
            del logp
        del logits
    return out


def merge_assign(
    ctx,
    S: int,
    idx: torch.Tensor,
    code_layer: int,
    cct,
    sct,
    kmode: str = "inv",
    rand: bool = False,
    w: torch.Tensor | None = None,
    chunk: int = 4096,
    center: bool = False,
    gen_seed: int = 1234,
) -> dict:
    layer = ctx.layers[int(code_layer) % len(ctx.layers)]
    H = int(layer.keys.shape[1])
    k = layer.keys[0].float()
    kh = L.rope_inv(k.unsqueeze(0), cct, sct)[0] if kmode == "inv" else k
    kh = torch.nn.functional.normalize(kh, dim=-1)
    if center:
        kh = kh - kh.mean(dim=1, keepdim=True)
        kh = torch.nn.functional.normalize(kh, dim=-1)
    kf = kh.permute(1, 0, 2).reshape(int(S), -1)
    cf = kf.index_select(0, idx)
    is_c = torch.zeros(int(S), dtype=torch.bool, device=kf.device)
    is_c[idx] = True
    rows = torch.nonzero(~is_c, as_tuple=False).squeeze(1)
    nbr = torch.full((int(S),), -1, dtype=torch.long, device=kf.device)
    top1 = torch.zeros(int(S), device=kf.device)
    top2 = torch.zeros(int(S), device=kf.device)
    inv_h = 1.0 / max(H, 1)
    for a in range(0, int(rows.numel()), int(chunk)):
        r = rows[a : a + chunk]
        sim = kf.index_select(0, r) @ cf.T * inv_h
        v, j = sim.topk(2, dim=1)
        nbr[r] = j[:, 0]
        top1[r] = v[:, 0]
        top2[r] = v[:, 1]
    if rand:
        g = torch.Generator(device=kf.device)
        g.manual_seed(int(gen_seed))
        nbr[rows] = nbr[rows][torch.randperm(int(rows.numel()), generator=g, device=kf.device)]
    M = int(idx.numel())
    wd = (
        torch.ones(int(rows.numel()), device=kf.device)
        if w is None
        else w.to(kf.device).float().index_select(0, rows).clamp_min(0.0)
    )
    Wc = torch.zeros(M, int(rows.numel()), device=kf.device)
    if int(rows.numel()):
        Wc[nbr[rows], torch.arange(int(rows.numel()), device=kf.device)] = wd
    den = Wc.sum(1)
    size = (
        torch.bincount(nbr[rows], minlength=M)
        if int(rows.numel())
        else torch.zeros(M, dtype=torch.long, device=kf.device)
    )
    mcov = float((nbr[rows] >= 0).float().mean()) if int(rows.numel()) else 0.0
    diag = dict(
        mcov=mcov,
        ndrop=int(rows.numel()),
        ncentre=int(M),
        msize=float(size.float().mean()),
        msize_max=int(size.max()) if M else 0,
        msize_min=int(size.min()) if M else 0,
        top1=float(top1[rows].mean()) if int(rows.numel()) else 0.0,
        gap=float((top1[rows] - top2[rows]).mean()) if int(rows.numel()) else 0.0,
        size_ent=0.0,
    )
    if int(rows.numel()) and int((size > 0).sum()) > 1:
        p = size.float() / size.sum().clamp_min(1)
        diag["size_ent"] = float(-(p[p > 0].log() * p[p > 0]).sum())
    return dict(Wc=Wc, den=den, rows=rows, nbr=nbr, size=size, diag=diag)


def merge_layer(ctx, l: int, plan: dict, v_sel: torch.Tensor) -> torch.Tensor:
    v = ctx.layers[l].values[0].float()
    S = v.shape[1]
    vf = v.index_select(1, plan["rows"]).permute(1, 0, 2).reshape(int(plan["rows"].numel()), -1)
    num = plan["Wc"] @ vf
    mg = (num / plan["den"].clamp_min(1e-12).unsqueeze(1)).reshape(v_sel.shape)
    empty = plan["den"] <= 0
    if bool(empty.any()):
        mg = torch.where(empty.view(-1, 1, 1), v_sel, mg)
    return mg


def top_score_indices(score: torch.Tensor, M: int, device, exclude=None) -> torch.Tensor:
    s = score[0] if score.dim() == 2 else score
    order = torch.argsort(s, descending=True).to(device)
    if exclude is not None and exclude.numel():
        order = order[~torch.isin(order, exclude)]
    return order[:M].sort().values


def concat_slots(a: list[tuple], b: list[tuple]) -> list[tuple]:
    return [(torch.cat([x[0], y[0]]), torch.cat([x[1], y[1]])) for x, y in zip(a, b)]


def verb_indices(score: torch.Tensor, S: int, n_verb: int, exclude: torch.Tensor, device):
    s = score[0] if score.dim() == 2 else score
    order = torch.argsort(s, descending=True).to(device)
    if exclude.numel():
        order = order[~torch.isin(order, exclude)]
    return order[:n_verb].sort().values


def real_slice(ctx, idx: torch.Tensor) -> list[tuple]:
    return [
        (
            layer.keys[0].index_select(1, idx).permute(1, 0, 2),
            layer.values[0].index_select(1, idx).permute(1, 0, 2),
        )
        for layer in ctx.layers
    ]


def slots_to_cache(slots: list[tuple]):
    from transformers import DynamicCache

    c = DynamicCache()
    for l, (k, v) in enumerate(slots):
        c.update(
            k.permute(1, 0, 2).unsqueeze(0).to(torch.bfloat16),
            v.permute(1, 0, 2).unsqueeze(0).to(torch.bfloat16),
            l,
        )
    return c


def concat_chunks(chunks: list[list[tuple]]):
    if len(chunks) == 1:
        return slots_to_cache(chunks[0])
    merged = []
    for l in range(len(chunks[0])):
        merged.append(
            (
                torch.cat([c[l][0] for c in chunks], dim=0),
                torch.cat([c[l][1] for c in chunks], dim=0),
            )
        )
    return slots_to_cache(merged)


def abs_assign(S: int, idx: torch.Tensor):
    M = int(idx.numel())
    dev = idx.device
    idx = idx.to(torch.long)
    if M <= 1:
        slot_of = torch.zeros(S, dtype=torch.long, device=dev)
    else:
        b = (idx[:-1] + idx[1:] + 1) // 2
        slot_of = torch.bucketize(torch.arange(S, device=dev), b, right=True)
    drop = torch.ones(S, dtype=torch.bool, device=dev)
    drop[idx.clamp(0, max(S - 1, 0))] = False
    if bool(drop[idx.clamp(0, max(S - 1, 0))].any()):
        raise AssertionError("absorption: a kept position is marked dropped")
    cnt = torch.zeros(M, dtype=torch.float32, device=dev)
    n = int(drop.sum())
    if n:
        cnt.index_add_(0, slot_of[drop], torch.ones(n, dtype=torch.float32, device=dev))
    return (slot_of, drop, cnt)


def abs_mask(
    ctx, S: int, idx: torch.Tensor, layers, alpha: float = 0.5, scope: str = "cover"
) -> torch.Tensor:
    M = int(idx.numel())
    if scope != "cover" or M == 0:
        return torch.ones(M, device=idx.device, dtype=torch.float32)
    s = score_v(ctx, S, layers).index_select(0, idx)
    mask = torch.ones(M, device=idx.device, dtype=torch.float32)
    n_top = int(round(M * float(alpha)))
    if n_top > 0:
        mask[torch.topk(s, min(n_top, M)).indices] = 0.0
    return mask


def abs_gbar(
    v_flat: torch.Tensor,
    slot_of: torch.Tensor,
    drop: torch.Tensor,
    cnt: torch.Tensor,
    glob: bool = False,
) -> torch.Tensor:
    M = int(cnt.numel())
    d = int(v_flat.shape[1])
    g = torch.zeros(M, d, device=v_flat.device, dtype=torch.float32)
    n = int(drop.sum())
    if n == 0:
        return g
    if glob:
        return v_flat[drop].mean(0, keepdim=True).expand(M, d).contiguous()
    g.index_add_(0, slot_of[drop], v_flat[drop])
    return g / cnt.clamp_min(1.0).view(-1, 1)


class AbsChannel(nn.Module):

    def __init__(
        self,
        n_layers,
        n_mem,
        n_kv_heads,
        head_dim,
        n_code=1024,
        code_temp=4.0,
        code_layer=27,
        layers=(),
        scope="cover",
        alpha=0.5,
        glob=False,
        na_max=0.2,
        na_scale=1.0,
        own_book=False,
        shuffle=False,
    ):
        super().__init__()
        self.n_layers, self.n_mem = (int(n_layers), int(n_mem))
        self.n_kv_heads, self.head_dim = (int(n_kv_heads), int(head_dim))
        self.d_code = self.n_kv_heads * self.head_dim
        self.n_code = int(n_code)
        self.code_temp = float(code_temp)
        self.code_layer = int(code_layer)
        self.layers = [int(l) for l in layers] or [self.code_layer]
        self.scope, self.alpha, self.glob = (str(scope), float(alpha), bool(glob))
        self.na_max, self.na_scale = (float(na_max), float(na_scale))
        self.own_book = bool(own_book)
        self.shuffle = bool(shuffle)
        self._gen = torch.Generator(device="cpu")
        self._gen.manual_seed(2061)
        self._perm = None
        if self.own_book:
            self.book2 = nn.Parameter(
                torch.randn(self.n_code, self.d_code) / math.sqrt(self.d_code)
            )
        self.proj2 = nn.Linear(self.d_code, self.d_code, bias=False)
        with torch.no_grad():
            self.proj2.weight.copy_(torch.eye(self.d_code))
        self.dec2_w = nn.Parameter(torch.randn(n_layers, self.d_code, self.d_code) * 0.0001)
        self.dec2_b = nn.Parameter(torch.zeros(n_layers, self.d_code))
        self.mu = nn.Parameter(torch.zeros(n_layers))
        self.diag = {}
        self.ent2 = None
        self._slot_of = self._drop = self._cnt = self._mask = None
        self._g = self._u = self._e2 = None
        self._code = None

    def prepare(self, ctx, idx: torch.Tensor):
        v = ctx.layers[self.code_layer].values[0]
        if v.dim() != 3:
            raise RuntimeError(f"AbsChannel: expected [H,S,D] values, got {tuple(v.shape)}")
        S = int(v.shape[-2])
        M = int(idx.numel())
        self._slot_of, self._drop, self._cnt = abs_assign(S, idx)
        self._mask = abs_mask(ctx, S, idx, self.layers, self.alpha, self.scope)
        v = ctx.layers[self.code_layer].values[0]
        vf = v.permute(1, 0, 2).reshape(S, -1).float()
        self._g = abs_gbar(vf, self._slot_of, self._drop, self._cnt, self.glob)
        self._u = torch.nn.functional.normalize(self._g.float(), dim=-1)
        with torch.no_grad():
            vs = v.index_select(1, idx).permute(1, 0, 2).float().reshape(M, -1)
            gn = self._g.norm(dim=-1)
            vn = vs.norm(dim=-1).clamp_min(1e-06)
            act = self._cnt > 0
            self.diag["gnorm"] = float((gn[act] / vn[act]).mean()) if bool(act.any()) else 0.0
            n_drop = int(self._drop.sum())
            if n_drop == 0:
                self.diag["gana"] = 0.0
            elif self.glob:
                self.diag["gana"] = 1.0 if float(self._mask.sum()) > 0 else 0.0
            else:
                sel = self._mask.index_select(0, self._slot_of[self._drop])
                self.diag["gana"] = float(sel.mean())
            self.diag["gdrop"] = float(n_drop) / max(S, 1)

    def select2(self, book: torch.Tensor) -> torch.Tensor:
        u = self._u
        if not self.glob:
            u = u - u.mean(0, keepdim=True)
        q = torch.nn.functional.normalize(self.proj2(u).float(), dim=-1)
        b = (self.book2 if self.own_book else book[0]).float()
        bookn = torch.nn.functional.normalize(b - b.mean(0, keepdim=True), dim=-1)
        logits = q @ bookn.T * self.code_temp
        code = logits.argmax(-1)
        soft = torch.softmax(logits, -1)
        if self.shuffle:
            perm = self._perm_for(code)
            code = code.index_select(0, perm)
            soft = soft.index_select(0, perm)
            self.diag["shuf"] = 1.0
        hard = torch.nn.functional.one_hot(code, self.n_code).to(soft.dtype)
        sel = hard + soft - soft.detach()
        self._code = code.detach()
        self._e2 = sel @ b
        pm = soft.mean(0)
        self.ent2 = -(pm.clamp_min(1e-09).log() * pm).sum() / math.log(self.n_code)
        with torch.no_grad():
            cnt = torch.bincount(code, minlength=self.n_code).float()
            p = cnt / cnt.sum().clamp_min(1)
            self.diag["c2uniq"] = float((cnt > 0).sum())
            self.diag["c2ent"] = float(-(p.clamp_min(1e-09).log() * p).sum())
            self.diag["c2pk"] = float(p.max())
        return self._e2

    def _perm_for(self, code: torch.Tensor) -> torch.Tensor:
        M = int(code.numel())
        if not self.training:
            if self._perm is None or int(self._perm.numel()) != M:
                g = torch.Generator(device="cpu")
                g.manual_seed(2061)
                self._perm = torch.randperm(M, generator=g)
            return self._perm.to(code.device)
        return torch.randperm(M, generator=self._gen).to(code.device)

    def gate(self) -> torch.Tensor:
        mu = self.mu.float() * float(self.na_scale)
        if self.na_max > 0:
            mu = mu.clamp(-self.na_max, self.na_max)
        return mu

    def mask_view(self) -> torch.Tensor:
        return self._mask

    def delta(self, l: int, v_sel: torch.Tensor, d1: torch.Tensor | None = None) -> torch.Tensor:
        M = int(v_sel.shape[0])
        d2 = self._e2.float() @ self.dec2_w[l].float().T + self.dec2_b[l].float()
        if d1 is not None:
            with torch.no_grad():
                u2 = torch.nn.functional.normalize(d2, dim=-1)
                u1 = torch.nn.functional.normalize(d1.reshape(M, -1).float(), dim=-1)
                cs = (u2 * u1).sum(-1)
                on = self._mask > 0
                self.diag[f"d2cos{l}"] = float(cs[on].mean()) if bool(on.any()) else 0.0
                self.diag[f"d2cosu{l}"] = float(cs[on].abs().mean()) if bool(on.any()) else 0.0
        vn = v_sel.reshape(M, -1).norm(dim=-1).view(-1, 1)
        d2 = d2 / d2.norm(dim=-1, keepdim=True).clamp_min(1e-08) * vn
        return d2.reshape(M, self.n_kv_heads, self.head_dim)
