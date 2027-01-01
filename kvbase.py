from __future__ import annotations
import torch


def swap_half(x):
    a = x[..., : x.shape[-1] // 2]
    b = x[..., x.shape[-1] // 2 :]
    return torch.cat((-b, a), dim=-1)


def arg_of(kwargs, args, name, pos):
    v = kwargs.get(name)
    if v is None and args is not None and (len(args) > pos):
        v = args[pos]
    return v


class Stats:
    QB = 256

    def __init__(self, model, rope_fn, want_mass=True, want_obs=0):
        cfg = model.config
        self.model = model
        self.rope_fn = rope_fn
        self.n_q = int(cfg.num_attention_heads)
        self.n_kv = int(cfg.num_key_value_heads)
        self.g = self.n_q // self.n_kv
        self.d = int(getattr(cfg, "head_dim", None) or cfg.hidden_size // self.n_q)
        self.want_mass = bool(want_mass)
        self.want_obs = int(want_obs or 0)
        self.mass = None
        self.obs = None
        self._obs_rows = None
        self._q = {}
        self._handles = []
        self.n_chunk = 0

    def stack(self):
        base = self.model
        n = 0
        while not hasattr(base, "layers") and hasattr(base, "model") and (n < 5):
            base = base.model
            n += 1
        return base

    def attach(self):
        layers = self.stack().layers
        self.mass = [None] * len(layers)
        self._obs_rows = [None] * len(layers)
        self.obs = None
        self.n_chunk = 0
        for i, layer in enumerate(layers):
            attn = layer.self_attn
            self._handles.append(attn.q_proj.register_forward_hook(self._q_hook(i)))
            self._handles.append(attn.register_forward_hook(self._post_hook(i), with_kwargs=True))

    def detach(self):
        for h in self._handles:
            h.remove()
        self._handles = []
        self._q = {}
        if self._obs_rows is not None:
            self.obs = [None if r is None else r.sum(dim=1) for r in self._obs_rows]
        return self.mass

    def _q_hook(self, i):

        def hook(module, args, out):
            self._q[i] = out

        return hook

    def _post_hook(self, i):

        def hook(module, args, kwargs, out):
            q = self._q.pop(i, None)
            if q is None or (not self.want_mass and (not self.want_obs)):
                return
            cache = arg_of(kwargs, args, "past_key_values", 3)
            if cache is None or cache.layers[i].keys is None:
                return
            k = cache.layers[i].keys
            L = int(q.shape[1])
            S = int(k.shape[2])
            a = S - L
            pos = torch.arange(a, S, device=q.device)
            cos, sin = self.rope_fn(pos)
            qh = q.view(1, L, self.n_q, self.d).transpose(1, 2).float()
            qh = qh * cos.unsqueeze(1) + swap_half(qh) * sin.unsqueeze(1)
            scaling = float(getattr(module, "scaling", self.d ** (-0.5)))
            if self.want_mass:
                acc = torch.zeros(self.n_kv, S, dtype=torch.float32, device=q.device)
                for h in range(self.n_kv):
                    kh = k[:, h].float()
                    for st in range(0, L, self.QB):
                        en = min(st + self.QB, L)
                        sub = qh[:, h * self.g : (h + 1) * self.g, st:en]
                        end = a + en
                        sc = torch.matmul(sub, kh[:, :end].transpose(1, 2)) * scaling
                        lim = (a + st + torch.arange(en - st, device=q.device))[:, None]
                        vis = torch.arange(end, device=q.device)[None, :] <= lim
                        sc = sc.masked_fill(~vis[None, None], torch.finfo(sc.dtype).min)
                        acc[h, :end] += torch.softmax(sc, dim=-1).sum(dim=(0, 1, 2))
                if self.mass[i] is None:
                    self.mass[i] = acc
                else:
                    old = self.mass[i]
                    merged = acc.clone()
                    merged[:, : old.shape[1]] += old
                    self.mass[i] = merged
            if self.want_obs:
                m = min(self.want_obs, L)
                ta = L - m
                rows = torch.zeros(self.n_kv, m, S, dtype=torch.float32, device=q.device)
                for h in range(self.n_kv):
                    kh = k[:, h].float()
                    sub = qh[:, h * self.g : (h + 1) * self.g, ta:, :]
                    sc = torch.matmul(sub, kh.transpose(1, 2)) * scaling
                    lim = (a + ta + torch.arange(m, device=q.device))[:, None]
                    vis = torch.arange(S, device=q.device)[None, :] <= lim
                    sc = sc.masked_fill(~vis[None, None], torch.finfo(sc.dtype).min)
                    rows[h] = torch.softmax(sc, dim=-1).sum(dim=1)[0]
                old = self._obs_rows[i]
                if old is not None and L < self.want_obs:
                    need = self.want_obs - L
                    take = min(need, int(old.shape[1]))
                    old_sel = old[:, int(old.shape[1]) - take :, :]
                    if old_sel.shape[2] < S:
                        old_sel = torch.cat(
                            [
                                old_sel,
                                torch.zeros(
                                    old_sel.shape[0],
                                    old_sel.shape[1],
                                    S - old_sel.shape[2],
                                    dtype=old_sel.dtype,
                                    device=old_sel.device,
                                ),
                            ],
                            dim=2,
                        )
                    rows = torch.cat([old_sel, rows], dim=1)
                if rows.shape[1] > self.want_obs:
                    rows = rows[:, -self.want_obs :, :]
                self._obs_rows[i] = rows
            self.n_chunk += 1

        return hook


def _pool(sc, k=7):
    if k <= 1:
        return sc
    pad = k // 2
    out = torch.nn.functional.max_pool1d(sc.view(1, 1, -1), kernel_size=k, stride=1, padding=pad)
    return out.view(-1)[: sc.numel()]


def _select(scores, S, budget, recent, dev, pool=7):
    b = int(budget)
    r = min(int(recent), b)
    k = b - r
    tail = torch.arange(S - r, S, device=dev)
    if k <= 0:
        return tail
    sc = scores[: S - r].float()
    if pool > 1 and sc.numel() > 1:
        sc = _pool(sc, pool)[: S - r]
    order = torch.argsort(sc, descending=True, stable=True)[:k]
    return torch.cat([order, tail]).sort().values


def _round_to_sum(cont, target, lo=1, hi=None):
    vals = [max(int(lo), int(x)) for x in cont]
    if hi is not None:
        vals = [min(int(hi), x) for x in vals]
    rem = int(target) - sum(vals)
    if rem > 0:
        order = sorted(range(len(cont)), key=lambda i: cont[i] - vals[i], reverse=True)
        k = 0
        while rem > 0 and k < 100000:
            i = order[k % len(order)]
            if hi is None or vals[i] < hi:
                vals[i] += 1
                rem -= 1
            k += 1
    elif rem < 0:
        order = sorted(range(len(cont)), key=lambda i: cont[i] - vals[i])
        k = 0
        while rem < 0 and k < 100000:
            i = order[k % len(order)]
            if vals[i] > lo:
                vals[i] -= 1
                rem += 1
            k += 1
    return vals


def _pyramid_budgets(budget, n_layers, beta, S, lo=1):
    raw = [
        2.0
        - 1.0 / max(float(beta), 1.0)
        - (2.0 - 2.0 / max(float(beta), 1.0)) * l / max(n_layers - 1, 1)
        for l in range(n_layers)
    ]
    scale = float(n_layers * int(budget)) / max(sum(raw), 1e-09)
    return _round_to_sum([r * scale for r in raw], n_layers * int(budget), lo=max(1, lo), hi=S)


def plan(cond, mass, S, dev):
    budget = int(cond["budget"])
    if budget >= S:
        return torch.arange(S, device=dev)
    if cond["policy"] == "sllm":
        s = int(cond["sinks"])
        w = max(1, min(int(cond["window"]), S - s))
        return torch.cat([torch.arange(s, device=dev), torch.arange(S - w, S, device=dev)])
    if mass is None:
        raise RuntimeError("h2o needs the prefill attention mass but Stats.mass is None")
    r = int(cond["recent"])
    k = min(budget - r, S - r)
    tail = torch.arange(S - r, S, device=dev)
    out = []
    for layer_mass in mass:
        rows = []
        for h in range(int(layer_mass.shape[0])):
            order = torch.argsort(layer_mass[h, : S - r], descending=True, stable=True)
            rows.append(torch.cat([order[:k], tail]).sort().values)
        out.append(torch.stack(rows))
    return out


def plan_new(cond, obs, S, dev):
    policy = cond["policy"]
    budget = int(cond["budget"])
    recent = int(cond.get("recent", cond.get("obs", 0)))
    if budget >= S:
        return (torch.arange(S, device=dev), None)
    if obs is None:
        raise RuntimeError(
            "snapkv/pyramid/ada need the observation-window mass (Stats.obs is None)"
        )
    H = int(obs[0].shape[0])
    L = len(obs)
    if policy == "snapkv":
        out = []
        for l in range(L):
            out.append(torch.stack([_select(obs[l][h], S, budget, recent, dev) for h in range(H)]))
        return (out, None)
    if policy == "pyramid":
        ks = _pyramid_budgets(budget, L, float(cond.get("beta", 20.0)), S)
        out = []
        for l in range(L):
            out.append(torch.stack([_select(obs[l][h], S, ks[l], recent, dev) for h in range(H)]))
        return (out, dict(P=[int(k) for k in ks], valid=[[int(k)] * H for k in ks]))
    if policy == "ada":
        out, Ps, valids = ([], [], [])
        r = int(recent)
        for l in range(L):
            scs = []
            for h in range(H):
                sc = obs[l][h][: S - r].float()
                if sc.numel() > 1:
                    sc = _pool(sc, 7)[: S - r]
                scs.append(sc)
            total = H * max(budget - r, 0)
            flat = torch.cat(scs) if scs else torch.zeros(0, device=dev)
            take = min(int(total), int(flat.numel()))
            if take > 0:
                idx = torch.topk(flat, take).indices
                counts = torch.bincount(idx // max(S - r, 1), minlength=H).tolist()
            else:
                counts = [0] * H
            rem = int(sum(counts))
            alpha = float(cond.get("alpha", 0.2))
            alloc = [alpha * c + (1.0 - alpha) * (rem / max(H, 1)) for c in counts]
            alloc = _round_to_sum(alloc, rem, lo=0, hi=max(0, S - r))
            rows, bhs = ([], [])
            for h in range(H):
                b = min(int(alloc[h]) + r, S)
                rows.append(_select(obs[l][h], S, b, r, dev))
                bhs.append(b)
            P = max(bhs) if bhs else 0
            padded = []
            for h in range(H):
                row = rows[h]
                if row.numel() < P:
                    last = row[-1] if row.numel() > 0 else torch.tensor(0, device=dev)
                    row = torch.cat([row, last.repeat(P - row.numel())])
                padded.append(row)
            out.append(torch.stack(padded))
            Ps.append(int(P))
            valids.append([int(b) for b in bhs])
        return (out, dict(P=Ps, valid=valids))
    raise ValueError(f"unknown new kvbase policy {policy!r}")


def slots(cache, idx):
    n = len(cache.layers)
    if torch.is_tensor(idx) and idx.dim() == 1:
        return [
            (
                cache.layers[l].keys[0].index_select(1, idx).permute(1, 0, 2),
                cache.layers[l].values[0].index_select(1, idx).permute(1, 0, 2),
            )
            for l in range(n)
        ]
    out = []
    for l in range(n):
        layer = cache.layers[l]
        sel = idx[l]
        h, p = (int(sel.shape[0]), int(sel.shape[1]))
        g = sel.view(1, h, p, 1).expand(1, h, p, layer.keys.shape[-1])
        out.append(
            (
                torch.gather(layer.keys, 2, g)[0].permute(1, 0, 2),
                torch.gather(layer.values, 2, g)[0].permute(1, 0, 2),
            )
        )
    return out


def rewrite_cache(cache, idx):
    for l, layer in enumerate(cache.layers):
        sel = idx if torch.is_tensor(idx) and idx.dim() == 1 else idx[l]
        if sel.dim() == 1:
            layer.keys = layer.keys.index_select(2, sel)
            layer.values = layer.values.index_select(2, sel)
        else:
            h, p = (int(sel.shape[0]), int(sel.shape[1]))
            g = sel.view(1, h, p, 1).expand(1, h, p, layer.keys.shape[-1])
            layer.keys = torch.gather(layer.keys, 2, g)
            layer.values = torch.gather(layer.values, 2, g)


_ACTIVE_SPEC = None


def set_active_spec(spec):
    global _ACTIVE_SPEC
    _ACTIVE_SPEC = spec


def _find_base(model):
    base = model
    n = 0
    while not hasattr(base, "layers") and hasattr(base, "model") and (n < 5):
        base = base.model
        n += 1
    return base


def _mask_pre_hook(i, n_q, n_kv):

    def hook(module, args, kwargs):
        spec = _ACTIVE_SPEC
        if not spec:
            return
        hidden = kwargs.get("hidden_states")
        if hidden is None and args:
            hidden = args[0]
        past = kwargs.get("past_key_values")
        if hidden is None or past is None:
            return
        layer = past.layers[i]
        if layer.keys is None:
            return
        q_len = int(hidden.shape[1])
        past_len = int(layer.keys.shape[2])
        P = int(spec["P"][i])
        valid = spec["valid"][i]
        K = past_len + q_len
        g = n_q // n_kv
        mask = torch.zeros(1, n_q, q_len, K, dtype=torch.bool, device=hidden.device)
        for hk in range(n_kv):
            v = int(valid[hk])
            for r in range(g):
                qh = hk * g + r
                mask[0, qh, :, :v] = True
                if past_len > P:
                    mask[0, qh, :, P:past_len] = True
        for j in range(q_len):
            mask[0, :, j, past_len : past_len + j + 1] = True
        kwargs["attention_mask"] = mask

    return hook


def install_mask_hooks(model):
    base = _find_base(model)
    if getattr(base, "_kvbase_mask_hooks", False):
        return
    cfg = getattr(base, "config", None)
    if cfg is None:
        cfg = getattr(model, "config", None)
    n_q = int(getattr(cfg, "num_attention_heads"))
    n_kv = int(getattr(cfg, "num_key_value_heads", n_q))
    for i, layer in enumerate(base.layers):
        layer.self_attn.register_forward_pre_hook(_mask_pre_hook(i, n_q, n_kv), with_kwargs=True)
    base._kvbase_mask_hooks = True


def conditions(spec):
    out = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        f = part.split(":")
        if f[0] == "sllm":
            s, w = (int(f[1]), int(f[2]))
            out.append(
                dict(
                    name=f"sllm_s{s}_w{w}",
                    family="kvbase",
                    policy="sllm",
                    sinks=s,
                    window=w,
                    budget=s + w,
                    triple=(s, w, 0),
                )
            )
        elif f[0] == "h2o":
            rf, b = (float(f[2]), int(f[3]))
            r = max(1, int(round(rf * b)))
            out.append(
                dict(
                    name=f"h2o_k{b - r}_r{r}",
                    family="kvbase",
                    policy="h2o",
                    recent=r,
                    budget=b,
                    triple=(0, r, b - r),
                )
            )
        elif f[0] == "snapkv":
            obs, b = (int(f[1]), int(f[2]))
            r = min(max(obs, 1), b)
            out.append(
                dict(
                    name=f"snapkv_o{obs}_b{b}",
                    family="kvbase",
                    policy="snapkv",
                    obs=obs,
                    recent=r,
                    budget=b,
                    triple=(0, r, b - r),
                )
            )
        elif f[0] == "pyramid":
            obs, b = (int(f[1]), int(f[2]))
            beta = float(f[3]) if len(f) > 3 else 20.0
            r = min(max(obs, 1), b)
            out.append(
                dict(
                    name=f"pyramid_o{obs}_B{int(beta)}_b{b}",
                    family="kvbase",
                    policy="pyramid",
                    obs=obs,
                    recent=r,
                    beta=beta,
                    budget=b,
                    npos=b,
                    triple=(0, r, b - r),
                )
            )
        elif f[0] == "ada":
            obs, b = (int(f[1]), int(f[2]))
            r = min(max(obs, 1), b)
            out.append(
                dict(
                    name=f"ada_o{obs}_b{b}",
                    family="kvbase",
                    policy="ada",
                    obs=obs,
                    recent=r,
                    budget=b,
                    npos=b,
                    triple=(0, r, b - r),
                )
            )
        else:
            raise ValueError(f"unknown kvbase policy {part!r}")
    return out


def triple_text(conds):
    parts = []
    for c in conds:
        t = c["triple"]
        parts.append(f"{c['name']}=({t[0]},{t[1]},{t[2]})")
    return " ".join(parts)
