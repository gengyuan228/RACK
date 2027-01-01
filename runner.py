from __future__ import annotations
import os
import time
import torch
import configs as C
import kvmem
import lm as L
import scoring


def make_conditions(
    slot_grid=(96, 192, 384, 768),
    lam_grid=(0.1, 0.2, 0.3, 0.5, 1.0),
    base_mem: int = C.N_MEM,
    include: tuple[str, ...] = ("full", "zero", "fps", "lam", "slots", "strat", "note"),
    note_tokens=(C.NOTE_TOKENS,),
    note_force_only: bool = False,
    nll_grid=(0.25, 0.5, 0.75, 1.0),
) -> list[dict]:
    if isinstance(note_tokens, int):
        note_tokens = (note_tokens,)
    conds = []
    if "full" in include:
        conds.append(dict(name="full", family="full"))
    if "zero" in include:
        conds.append(dict(name="zero", family="zero"))
    if "fps" in include:
        conds.append(dict(name=f"fps{base_mem}", family="sel", sel="fps", n_mem=base_mem, lam=0.0))
    if "lam" in include:
        for lam in lam_grid:
            conds.append(
                dict(
                    name=f"vq{base_mem}_lam{lam:g}",
                    family="sel",
                    sel="fps",
                    n_mem=base_mem,
                    lam=float(lam),
                )
            )
    if "xmem" in include:
        for lam in lam_grid:
            conds.append(
                dict(
                    name=f"xmem{base_mem}_lam{lam:g}",
                    family="xmem",
                    sel="fps",
                    n_mem=base_mem,
                    lam=float(lam),
                )
            )
    if "xq" in include:
        for lam in lam_grid:
            conds.append(
                dict(
                    name=f"xq{base_mem}_lam{lam:g}",
                    family="xq",
                    sel="fps",
                    n_mem=base_mem,
                    lam=float(lam),
                )
            )
    if "slots" in include:
        for m in slot_grid:
            if m != base_mem:
                conds.append(
                    dict(
                        name=f"vq{m}_lam{C.LAM_SCALE:g}",
                        family="sel",
                        sel="fps",
                        n_mem=m,
                        lam=C.LAM_SCALE,
                    )
                )
    if "strat" in include:
        conds.append(
            dict(name=f"strat{base_mem}", family="sel", sel="strat", n_mem=base_mem, lam=0.0)
        )
        conds.append(
            dict(
                name=f"strat{base_mem}_vq",
                family="sel",
                sel="strat",
                n_mem=base_mem,
                lam=C.LAM_SCALE,
            )
        )
        conds.append(dict(name=f"stratk{base_mem}", family="stratk", n_mem=base_mem))
    if "turn" in include:
        conds.append(
            dict(name=f"turn{base_mem}", family="sel", sel="turn", n_mem=base_mem, lam=0.0)
        )
        conds.append(
            dict(
                name=f"turn{base_mem}_vq", family="sel", sel="turn", n_mem=base_mem, lam=C.LAM_SCALE
            )
        )
    if "adapt" in include:
        conds.append(
            dict(name=f"adapt{base_mem}", family="sel", sel="adapt", n_mem=base_mem, lam=0.0)
        )
        conds.append(
            dict(
                name=f"adapt{base_mem}_vq",
                family="sel",
                sel="adapt",
                n_mem=base_mem,
                lam=C.LAM_SCALE,
            )
        )
    if "mix" in include:
        conds.append(dict(name=f"mix{base_mem}", family="sel", sel="mix", n_mem=base_mem, lam=0.0))
        conds.append(
            dict(name=f"mix{base_mem}_vq", family="sel", sel="mix", n_mem=base_mem, lam=C.LAM_SCALE)
        )
    if "hyb" in include:
        for nv in (32, 64):
            conds.append(
                dict(name=f"hyb{nv}", family="hyb", n_mem=base_mem, n_verb=nv, lam=C.LAM_SCALE)
            )
    if "vsv" in include:
        for na in (12, 24):
            conds.append(
                dict(
                    name=f"vsv{na}",
                    family="vsv",
                    n_mem=base_mem,
                    n_anchor=na,
                    win=6,
                    lam=C.LAM_SCALE,
                )
            )
    if "nll" in include:
        for frac in nll_grid:
            conds.append(
                dict(
                    name=f"nll{int(frac * 100)}",
                    family="nll",
                    n_mem=base_mem,
                    nll_frac=frac,
                    lam=C.LAM_SCALE,
                )
            )
    if "nllv" in include:
        for frac in nll_grid:
            conds.append(
                dict(
                    name=f"nll{int(frac * 100)}v",
                    family="nllv",
                    n_mem=base_mem,
                    nll_frac=frac,
                    lam=0.0,
                )
            )
    if "rag" in include:
        conds.append(dict(name=f"rag{int(C.RAG_TOKENS)}", family="rag", tokens=int(C.RAG_TOKENS)))
    if "ragoracle" in include:
        conds.append(
            dict(name=f"ragor{int(C.RAG_TOKENS)}", family="rag_oracle", tokens=int(C.RAG_TOKENS))
        )
    if "note" in include:
        for nt in note_tokens:
            if not note_force_only:
                conds.append(dict(name=f"note{nt}", family="note", tokens=int(nt), force=False))
            conds.append(dict(name=f"note{nt}f", family="note", tokens=int(nt), force=True))
    if "kvbase" in include:
        import kvbase

        conds.extend(kvbase.conditions(getattr(C, "KVBASE_SPECS", "")))
    return conds


def _note_text(lm: L.LM, msgs, tokens: int, force: bool, cid: str | None = None) -> tuple[str, int]:
    from paged_kv import KVPager

    cache = getattr(C, "NOTE_CACHE", None)
    path = None
    if cache and cid:
        path = os.path.join(cache, f"{tokens}{('f' if force else '')}", f"{cid}.txt")
        if os.path.isfile(path):
            text = open(path).read().strip()
            return (text, len(lm.tok(text, add_special_tokens=False)["input_ids"]))
    hist = [{"role": "system", "content": C.SYS}] + [{"role": r, "content": t} for r, t in msgs]
    ids = lm.ids(hist + [{"role": "user", "content": C.NOTE_PROMPT}], gen=True)
    eos = lm.tok.eos_token_id
    out = []
    p = KVPager(lm.model)
    try:
        with torch.no_grad():
            lg = p.prefill(ids.to(lm.device), label="note")
            for _ in range(tokens):
                logits = lg[0].clone()
                if force:
                    logits[eos] = -float("inf")
                nxt = logits.argmax(-1).view(1, 1)
                tid = int(nxt)
                if not force and tid == eos:
                    break
                out.append(tid)
                lg = p.step(nxt)
    finally:
        p.close()
        torch.cuda.empty_cache()
    text = lm.tok.decode(out, skip_special_tokens=True).strip()
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)
    return (text, len(out))


def _ask_messages(lm: L.LM, msgs: list[dict]):
    from paged_kv import KVPager

    p = KVPager(lm.model)
    try:
        return lm.ask(p, lm.ids(msgs, gen=True))
    finally:
        p.close()


def _mem_pager(lm: L.LM, slots, S: int):
    from paged_kv import Block, KVPager

    p = KVPager(lm.model)
    p.cache = kvmem.slots_to_cache(slots)
    p.blocks = [Block("mem", max((int(sl[0].shape[0]) for sl in slots)), 0, "memory")]
    p.logical_pos = int(S)
    return p


def eval_item(
    it: dict,
    lm: L.LM,
    conds: list[dict],
    writer,
    seed: int,
    layers: list[int],
    code_layer: int,
    xitem: dict | None = None,
) -> list[dict]:
    t0 = time.time()
    msgs, probes = (it["msgs"], it["probes"])
    recs = []
    gist_on = writer is not None and getattr(writer, "kind", "") == "gist"

    def emit(cond, pr, pred, npos, extra=None, q_asked=None):
        q_leak = pr["q"] if q_asked is None else q_asked
        r = dict(
            dataset=it["dataset"],
            cid=it["cid"],
            model=lm.name,
            seed=seed,
            cond=cond["name"],
            family=cond["family"],
            sel=cond.get("sel"),
            n_mem=cond.get("n_mem"),
            lam=cond.get("lam"),
            npos=int(npos),
            kv_mb=float(npos) * lm.bytes_per_token / 2**20,
            kind=pr["kind"],
            qtype=pr["qtype"],
            question=pr["q"],
            gold=pr["gold"],
            attr=pr.get("attr"),
            domain=pr.get("domain"),
            dt=pr.get("dt"),
            tset=pr.get("template_set"),
            stale=pr.get("stale"),
            gap=pr.get("gap"),
            pred=pred,
            hit=bool(scoring.hit(pred, pr["gold"], pr["kind"])),
            f1=float(scoring.token_f1(pred, pr["gold"])),
            refuse=bool(scoring.is_refusal(pred)),
            leak=bool(scoring.gold_in_question(pr["gold"], q_leak))
            and (not pr.get("no_leak_filter")),
        )
        if extra:
            r.update(extra)
        recs.append(r)

    q_ids, h_ids = ({}, None)
    for pr in probes:
        h, q = lm.history_and_question(msgs, pr["q"])
        h_ids = h if h_ids is None else h_ids
        q_ids[pr["q"]] = q
    alt_ids = {}

    def alt_q_ids(j: int, pr) -> tuple[str, torch.Tensor]:
        if len(probes) > 1:
            text = probes[(j + 1) % len(probes)]["q"]
        elif xitem is not None and xitem.get("probes"):
            text = xitem["probes"][0]["q"]
        else:
            text = pr["q"]
        if text not in alt_ids:
            alt_ids[text] = lm.history_and_question(msgs, text)[1]
        return (text, alt_ids[text])

    kb_conds = [c for c in conds if c["family"] == "kvbase"]
    kb_stats = None
    kb_specs = {}
    if kb_conds:
        import kvbase

        kvbase.install_mask_hooks(lm.model)
        obs_alpha = max([int(c.get("obs", 0)) for c in kb_conds] + [0])
        kb_stats = kvbase.Stats(
            lm.model,
            lambda pos: L.cos_sin(lm.model, pos, lm.head_dim),
            want_mass=any((c["policy"] == "h2o" for c in kb_conds)),
            want_obs=obs_alpha,
        )
        kb_stats.attach()
    base = lm.prefill_chunked(h_ids, capture_hidden=gist_on)
    if kb_conds:
        kb_stats.detach()
    S = int(base.phys_len)
    cct, sct = L.cos_sin(lm.model, torch.arange(S, device=lm.device), lm.head_dim)
    score = kvmem.score_v(base.cache, S, layers)

    def attach_merge_w(cache, ids, n=None):
        if writer is None:
            return
        if (
            getattr(writer, "merge_w", "uniform") != "surprisal"
            and (not getattr(writer, "vq_mixed", False))
            and (
                not (
                    getattr(writer, "place", "off") != "off"
                    and float(getattr(writer, "place_frac", 0.0) or 0.0) > 0
                )
            )
        ):
            return
        w = kvmem.nll_score_chunk(lm.model, ids)
        cache.mg_w = w if n is None else w[: int(n)]

    attach_merge_w(base.cache, h_ids, S)
    mem, fps_idx, strat_idx, turn_idx, hyb_idx = ({}, {}, {}, {}, {})
    xmem_slots = {}
    nll_cache = {}
    rag_index = None

    def anchor_idx(idx, cache, S_, h_ids_, m):
        if writer is None or getattr(writer, "kind", "") != "softmix_anchor":
            return idx
        if (
            getattr(writer, "anchor_sel", "fps") == "fps"
            and getattr(writer, "anchor_pos", "head") == "head"
        ):
            return idx
        nll = None
        if getattr(writer, "anchor_sel", "fps") == "nll":
            key = id(cache)
            if key not in nll_cache:
                nll_cache[key] = kvmem.nll_score(lm.model, h_ids_)[:S_].to(lm.device)
            nll = nll_cache[key]
        return kvmem.anchor_indices(
            cache,
            S_,
            m,
            writer.n_anchor,
            writer.anchor_pos,
            writer.anchor_sel,
            layers,
            lm.device,
            h_ids=h_ids_,
            model=lm.model,
            base=idx,
            nll=nll,
        )

    def pool_idx(cache, S_):
        f = getattr(writer, "fps_pool", None) if writer is not None else None
        return f(cache, S_, layers, lm.device) if f is not None else None

    def cross_slots(c) -> list[tuple] | None:
        if xitem is None:
            return None
        m, lam = (int(c["n_mem"]), float(c.get("lam") or 0.0))
        key = (m, lam)
        if key in xmem_slots:
            return xmem_slots[key]
        xh, _ = lm.history_and_question(xitem["msgs"], xitem["probes"][0]["q"])
        xb = lm.prefill_chunked(xh, capture_hidden=gist_on)
        try:
            Sx = int(xb.phys_len)
            if m > Sx:
                return None
            xc, xs = L.cos_sin(lm.model, torch.arange(Sx, device=lm.device), lm.head_dim)
            attach_merge_w(xb.cache, xh, Sx)
            xi = pool_idx(xb.cache, Sx)
            if xi is None:
                xi = kvmem.fps_indices(xb.cache, Sx, m, layers, lm.device)
            xi = anchor_idx(xi, xb.cache, Sx, xh, m)
            sl = (
                kvmem.real_slice(xb.cache, xi)
                if lam == 0.0 or writer is None
                else writer.slots(xb.cache, xi, xc, xs, code_layer, lam)
            )
        finally:
            xb.close()
            torch.cuda.empty_cache()
        xmem_slots[key] = sl
        return sl

    for c in conds:
        if c["family"] not in ("sel", "stratk", "hyb", "vsv", "nll", "nllv", "xq"):
            continue
        m = int(c["n_mem"])
        if m > S:
            continue
        if c["family"] == "nll":
            key = ("nll", m, float(c["nll_frac"]))
            if "nllvec" not in hyb_idx:
                hyb_idx["nllvec"] = kvmem.nll_score(lm.model, h_ids)[:S]
            if key not in hyb_idx:
                nll = hyb_idx["nllvec"]
                n_top = max(1, int(round(m * float(c["nll_frac"]))))
                top = kvmem.top_score_indices(nll, n_top, lm.device)
                if n_top < m:
                    rest = kvmem.fps_indices(base.cache, S, m - n_top, layers, lm.device)
                    top = torch.cat([top, rest[~torch.isin(rest, top)]])
                hyb_idx[key] = top.sort().values[:m]
            idx = hyb_idx[key]
            mem[c["name"]] = (
                writer.slots(base.cache, idx, cct, sct, code_layer, float(c["lam"]))
                if writer is not None
                else kvmem.real_slice(base.cache, idx)
            )
            continue
        if c["family"] == "nllv":
            key = ("nllv", m, float(c["nll_frac"]))
            if "nllvec" not in hyb_idx:
                hyb_idx["nllvec"] = kvmem.nll_score(lm.model, h_ids)[:S]
            if key not in hyb_idx:
                nll = hyb_idx["nllvec"]
                n_top = max(1, int(round(m * float(c["nll_frac"]))))
                top = kvmem.top_score_indices(nll, n_top, lm.device)
                if n_top < m:
                    rest = kvmem.fps_indices(base.cache, S, m - n_top, layers, lm.device)
                    top = torch.cat([top, rest[~torch.isin(rest, top)]])
                hyb_idx[key] = top.sort().values[:m]
            mem[c["name"]] = kvmem.real_slice(base.cache, hyb_idx[key])
            continue
        if c["family"] == "vsv":
            n_a = int(c["n_anchor"])
            win = int(c["win"])
            key = ("vsv", n_a, win, m)
            if key not in hyb_idx:
                mask = kvmem.value_mask(lm.tok, h_ids)
                vidx = kvmem.value_window_indices(mask, S, n_a, win, lm.device)
                n_l = max(1, m - int(vidx.numel()))
                lat = kvmem.fps_indices(base.cache, S, n_l, layers, lm.device)
                if vidx.numel():
                    lat = lat[~torch.isin(lat, vidx)]
                hyb_idx[key] = (vidx, lat)
            vidx, lat = hyb_idx[key]
            part_a = (
                kvmem.real_slice(base.cache, vidx)
                if vidx.numel()
                else kvmem.real_slice(base.cache, lat[:1])
            )
            part_b = (
                writer.slots(base.cache, lat, cct, sct, code_layer, float(c["lam"]))
                if writer is not None
                else kvmem.real_slice(base.cache, lat)
            )
            mem[c["name"]] = kvmem.concat_slots(part_a, part_b)
            continue
        if c["family"] == "hyb":
            n_v = int(c["n_verb"])
            n_l = max(1, m - n_v)
            key = (n_l, n_v)
            if key not in hyb_idx:
                lat = kvmem.fps_indices(base.cache, S, n_l, layers, lm.device)
                vb = kvmem.verb_indices(score, S, n_v, lat, lm.device)
                hyb_idx[key] = (lat, vb)
            lat, vb = hyb_idx[key]
            part_a = kvmem.real_slice(base.cache, vb)
            part_b = (
                writer.slots(base.cache, lat, cct, sct, code_layer, float(c["lam"]))
                if writer is not None and float(c["lam"]) > 0
                else kvmem.real_slice(base.cache, lat)
            )
            mem[c["name"]] = kvmem.concat_slots(part_a, part_b)
            continue
        if c["family"] == "stratk":
            mem[c["name"]] = kvmem.stratk_slots(base.cache, S, m, cct, sct, score)
            continue
        if c["sel"] == "fps":
            oi = pool_idx(base.cache, S)
            if oi is not None:
                idx = oi
            else:
                if m not in fps_idx:
                    fps_idx[m] = kvmem.fps_indices(base.cache, S, m, layers, lm.device)
                idx = anchor_idx(fps_idx[m], base.cache, S, h_ids, m)
        elif c["sel"] == "turn":
            if m not in turn_idx:
                tb = kvmem.turn_bounds(lm, msgs, S, C.SYS)
                turn_idx[m] = kvmem.turn_indices(tb, m, lm.device)
            idx = turn_idx[m]
        elif c["sel"] == "mix":
            if m not in turn_idx:
                turn_idx[m] = kvmem.mix_indices(
                    base.cache, S, m, layers, lm.device, score=score, frac=0.5
                )
            idx = turn_idx[m]
        elif c["sel"] == "adapt":
            if m not in turn_idx:
                tb = kvmem.turn_bounds(lm, msgs, S, C.SYS)
                turn_idx[m], how = kvmem.adaptive_indices(base.cache, S, m, tb, layers, lm.device)
                print(f"    [adapt] {it['cid']} turns={len(tb) - 1} slots={m} -> {how}", flush=True)
            idx = turn_idx[m]
        else:
            if m not in strat_idx:
                strat_idx[m] = kvmem.strat_indices(score, S, m).to(lm.device)
            idx = strat_idx[m]
        lam = float(c.get("lam") or 0.0)
        mem[c["name"]] = (
            kvmem.real_slice(base.cache, idx)
            if lam == 0.0 or writer is None
            else writer.slots(base.cache, idx, cct, sct, code_layer, lam)
        )
    for c in kb_conds:
        if c["policy"] in ("snapkv", "pyramid", "ada"):
            idx, spec = kvbase.plan_new(c, kb_stats.obs, S, lm.device)
            mem[c["name"]] = kvbase.slots(base.cache, idx)
            kb_specs[c["name"]] = spec
        else:
            idx = kvbase.plan(c, kb_stats.mass, S, lm.device)
            mem[c["name"]] = kvbase.slots(base.cache, idx)
    full_cond = next((c for c in conds if c["family"] == "full"), None)
    if full_cond is not None:
        for pr in probes:
            pred, _ = lm.ask(base, q_ids[pr["q"]])
            emit(full_cond, pr, pred, S)
    base.close()
    del base
    torch.cuda.empty_cache()
    for c in conds:
        if c["family"] == "zero":
            from paged_kv import KVPager

            for pr in probes:
                p = KVPager(lm.model)
                try:
                    pred, _ = lm.ask(p, q_ids[pr["q"]])
                finally:
                    p.close()
                emit(c, pr, pred, 0)
            torch.cuda.empty_cache()
        elif c["family"] == "kvbase":
            slots = mem.get(c["name"])
            if slots is None:
                continue
            n = int(c.get("npos") or slots[0][0].shape[0])
            kvbase.set_active_spec(kb_specs.get(c["name"]))
            try:
                for pr in probes:
                    p = _mem_pager(lm, slots, S)
                    try:
                        pred, _ = lm.ask(p, q_ids[pr["q"]])
                    finally:
                        p.close()
                    emit(c, pr, pred, n, extra=dict(triple=list(c.get("triple") or (0, 0, n))))
            finally:
                kvbase.set_active_spec(None)
            torch.cuda.empty_cache()
        elif c["family"] in ("sel", "stratk", "hyb", "vsv", "nll", "nllv"):
            slots = mem.get(c["name"])
            if slots is None:
                continue
            n = int(slots[0][0].shape[0])
            for pr in probes:
                p = _mem_pager(lm, slots, S)
                try:
                    pred, _ = lm.ask(p, q_ids[pr["q"]])
                finally:
                    p.close()
                emit(c, pr, pred, n)
            torch.cuda.empty_cache()
        elif c["family"] in ("xmem", "xq"):
            slots = cross_slots(c) if c["family"] == "xmem" else mem.get(c["name"])
            if slots is None:
                continue
            n = int(slots[0][0].shape[0])
            for j, pr in enumerate(probes):
                extra, q_asked = (None, None)
                qq = q_ids[pr["q"]]
                if c["family"] == "xq":
                    text, q_asked = alt_q_ids(j, pr)
                    qq = q_asked
                    extra = dict(question_alt=text)
                p = _mem_pager(lm, slots, S)
                try:
                    pred, _ = lm.ask(p, qq)
                finally:
                    p.close()
                emit(c, pr, pred, n, extra=extra, q_asked=q_asked)
            torch.cuda.empty_cache()
        elif c["family"] == "note":
            text, ntok = _note_text(lm, msgs, int(c["tokens"]), bool(c["force"]), cid=it.get("cid"))
            for pr in probes:
                pred, _ = _ask_messages(
                    lm,
                    [
                        {"role": "system", "content": C.SYS},
                        {"role": "user", "content": "Notes I wrote earlier:\n" + text},
                        {"role": "user", "content": pr["q"]},
                    ],
                )
                emit(c, pr, pred, ntok, extra=dict(note_tokens=int(ntok), note_text=text[:600]))
            torch.cuda.empty_cache()
        elif c["family"] in ("rag", "rag_oracle"):
            import rag

            if rag_index is None:
                rag_index = rag.build_index(lm, msgs, int(C.RAG_CHUNK), int(C.RAG_STRIDE))
            for pr in probes:
                ret = rag.retrieve(
                    rag_index,
                    lm,
                    pr["q"],
                    int(c["tokens"]),
                    gold=pr["gold"],
                    oracle=c["family"] == "rag_oracle",
                )
                pred, _ = _ask_messages(
                    lm,
                    [
                        {"role": "system", "content": C.SYS},
                        {
                            "role": "user",
                            "content": "Relevant excerpts from the conversation:\n" + ret["text"],
                        },
                        {"role": "user", "content": pr["q"]},
                    ],
                )
                emit(
                    c,
                    pr,
                    pred,
                    ret["ntok"],
                    extra=dict(
                        rag_tokens=int(ret["ntok"]),
                        rag_nchunks=int(ret["nchunks"]),
                        rag_spans=[[int(a), int(b)] for a, b in ret["spans"]],
                        rag_recall_exact=bool(ret["recall_exact"]),
                        rag_recall_tok=bool(ret["recall_tok"]),
                        rag_recall_frac=float(ret["recall_frac"]),
                        rag_oracle_used=bool(ret["oracle"]),
                        rag_context=ret["text"],
                    ),
                )
            torch.cuda.empty_cache()
    dt = round(time.time() - t0, 2)
    for r in recs:
        r["sec"] = dt
    return recs
