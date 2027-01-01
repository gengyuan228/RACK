from __future__ import annotations
import argparse
import json
import os
import statistics
import sys
import torch
import time
import configs as C


def resolve_ckpt(arg: str, model_dir: str, seed: int, n_mem: int) -> str | None:
    base = os.path.basename(model_dir.rstrip("/"))
    if arg == "none":
        return None
    if arg and arg != "auto":
        return arg
    for c in (
        f"{C.CKPT_DIR}/{base}/{seed}/n{n_mem}.pt",
        f"{C.CKPT_DIR}/{base}/n{n_mem}.pt",
        f"{C.CKPT_DIR}/{base}/{seed}/n384.pt",
        f"{C.CKPT_DIR}/{base}/n384.pt",
    ):
        if os.path.isfile(c):
            return c
    return None


def aggregate(recs: list[dict], drop_leak: bool = True) -> dict:
    by = {}
    for r in recs:
        if drop_leak and r["leak"]:
            continue
        by.setdefault(r["cond"], []).append(r)
    out = {}
    kinds_all = (
        "updated",
        "stable",
        "multi",
        "negated",
        "conflict",
        "abstain",
        "prev",
        "first",
        "order",
        "recency",
    )
    for cond, rs in by.items():
        kinds = {}
        for k in kinds_all:
            sub = [r for r in rs if r["kind"] == k]
            if sub:
                kinds[k] = dict(
                    n=len(sub),
                    hit=statistics.mean((r["hit"] for r in sub)),
                    f1=statistics.mean((r["f1"] for r in sub)),
                )
        out[cond] = dict(
            n=len(rs),
            hit=statistics.mean((r["hit"] for r in rs)),
            f1=statistics.mean((r["f1"] for r in rs)),
            refuse=statistics.mean((r["refuse"] for r in rs)),
            npos=statistics.mean((r["npos"] for r in rs)),
            kv_mb=statistics.mean((r["kv_mb"] for r in rs)),
            kinds=kinds,
            params={k: rs[0][k] for k in ("family", "sel", "n_mem", "lam") if k in rs[0]},
        )
        if "note_tokens" in rs[0]:
            out[cond]["note_tokens"] = statistics.mean((r["note_tokens"] for r in rs))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(C.DATASETS))
    ap.add_argument("--model", default="qwen2.5-7b")
    ap.add_argument("--seed", type=int, default=42, choices=list(C.SEEDS))
    ap.add_argument("--ckpt", default="auto")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    ap.add_argument("--include", default="full,zero,fps,lam,slots,strat,note")
    ap.add_argument("--slot-grid", default="96,192,384,768")
    ap.add_argument("--lam-grid", default="0.1,0.2,0.3,0.5,1.0")
    ap.add_argument("--lam-scale", type=float, default=C.LAM_SCALE)
    ap.add_argument("--fps-layers", default=C.FPS_LAYERS)
    ap.add_argument(
        "--note-tokens",
        default=str(C.NOTE_TOKENS),
        help="one budget or a comma list, e.g. 96,192,384",
    )
    ap.add_argument(
        "--note-force-only",
        action="store_true",
        help="only the forced variant, which spends the whole budget",
    )
    ap.add_argument("--note-cache", default="", help="directory of cached note texts")
    ap.add_argument(
        "--rag-tokens",
        type=int,
        default=C.RAG_TOKENS,
        help="text read budget for the RAG conditions (default = M slots)",
    )
    ap.add_argument("--rag-chunk", type=int, default=C.RAG_CHUNK)
    ap.add_argument("--rag-stride", type=int, default=C.RAG_STRIDE)
    ap.add_argument(
        "--nll-grid",
        default="0.25,0.5,0.75,1.0",
        help="surprisal fractions for the nll / nllv families",
    )
    ap.add_argument(
        "--lora-ckpt", default="", help="checkpoint with a trained reader adapter under key 'lora'"
    )
    ap.add_argument("--n-mem", type=int, default=C.N_MEM)
    ap.add_argument("--max-new", type=int, default=C.MAX_NEW)
    ap.add_argument(
        "--shard",
        type=int,
        default=0,
        help="run every nshard-th conversation starting at this index; the xmem pairing still uses the full list, so shards are disjoint and their results concatenate to the unsharded run",
    )
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument(
        "--mix-beta",
        type=float,
        default=0.0,
        help="override the softmix temperature stored in the checkpoint (0 = use the trained beta)",
    )
    ap.add_argument("--out", default="")
    ap.add_argument(
        "--resume",
        action="store_true",
        help="append to --out and skip items whose probes are already recorded; used to finish shards interrupted by a shared-GPU OOM",
    )
    ap.add_argument(
        "--kvbase",
        default="",
        help="comma list of query-agnostic baseline specs for --include kvbase, e.g. 'sllm:4:508,h2o:0.9:0.1:512' (benchmark/kvbase.py)",
    )
    ap.add_argument(
        "--k-bits",
        type=int,
        default=0,
        help="override the checkpoint's K bit width (8 = int8 K) for the byte-accounting ablation; 0 keeps the checkpoint's own k_bits",
    )
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "benchmark"))
    import dataio
    import kvmem
    import lm as L
    import runner

    C.KVBASE_SPECS = a.kvbase
    C.LAM_SCALE = a.lam_scale
    C.MAX_NEW = a.max_new
    C.NOTE_CACHE = a.note_cache or None
    C.RAG_TOKENS = a.rag_tokens
    C.RAG_CHUNK = a.rag_chunk
    C.RAG_STRIDE = a.rag_stride
    t0 = time.time()
    LM = L.LM(C.model_path(a.model), device=a.device)
    if a.lora_ckpt:
        from paged_kv import build_lora
        from peft import set_peft_model_state_dict

        sd = torch.load(a.lora_ckpt, map_location="cpu")
        LM.model, n_tr = build_lora(LM.model, r=16, alpha=32, dropout=0.05)
        set_peft_model_state_dict(LM.model, sd["lora"])
        LM.model.eval()
        print(f"[lora] {a.lora_ckpt} trainable={n_tr / 1000000.0:.2f}M", flush=True)
    print(
        f"[init] model={LM.name} L={LM.n_layers} H={LM.n_kv_heads} D={LM.head_dim} bytes/token={LM.bytes_per_token / 1024:.1f}KB ({time.time() - t0:.0f}s)",
        flush=True,
    )
    ckpt = resolve_ckpt(a.ckpt, C.model_path(a.model), a.seed, a.n_mem)
    writer = None
    if ckpt:
        writer = kvmem.Writer(ckpt, a.n_mem, LM)
        if a.mix_beta > 0 and getattr(writer, "beta", None) is not None:
            writer.beta = float(a.mix_beta)
            print(f"[init] mix beta override {writer.beta:g}", flush=True)
        if a.k_bits > 0:
            writer.k_bits = int(a.k_bits)
            print(f"[init] k_bits override {writer.k_bits}", flush=True)
        print(
            f"[init] writer={ckpt} trained_n_mem={writer.trained_n_mem} kind={writer.kind} lam_mean={(float(writer.lam.mean()) if getattr(writer, 'lam', None) is not None else float('nan')):+.3f}",
            flush=True,
        )
    else:
        print("[init] no writer checkpoint; vq conditions reduce to selection", flush=True)
    items = dataio.load(a.dataset, a.limit or None)
    print(f"[data] {dataio.describe(a.dataset, a.limit or None)}", flush=True)
    conds = runner.make_conditions(
        slot_grid=tuple((int(x) for x in a.slot_grid.split(","))),
        lam_grid=tuple((float(x) for x in a.lam_grid.split(","))),
        base_mem=a.n_mem,
        include=tuple(a.include.split(",")),
        note_tokens=tuple((int(x) for x in str(a.note_tokens).split(","))),
        note_force_only=a.note_force_only,
        nll_grid=tuple((float(x) for x in str(a.nll_grid).split(","))),
    )
    layers = C.parse_layers(a.fps_layers, LM.n_layers)
    code_layer = LM.n_layers - 1 if C.CODE_LAYER < 0 else C.CODE_LAYER
    print(f"[conds] {len(conds)}: {[c['name'] for c in conds]}", flush=True)
    out = a.out or f"{C.OUT_DIR}/{a.dataset}/{LM.name}/seed{a.seed}.jsonl"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    n_rec = 0
    run_idx = list(range(len(items)))[a.shard :: max(a.nshard, 1)]
    done = set()
    mode = "w"
    if a.resume and os.path.exists(out):
        for line in open(out):
            try:
                done.add(json.loads(line)["cid"])
            except Exception:
                pass
        mode = "a"
        print(f"[resume] {out}: {len(done)} conversations already recorded", flush=True)
    with open(out, mode) as f:
        for k, i in enumerate(run_idx):
            it = items[i]
            if a.resume and it["cid"] in done:
                continue
            xit = items[(i + 1) % len(items)] if len(items) > 1 else None
            for r in runner.eval_item(it, LM, conds, writer, a.seed, layers, code_layer, xitem=xit):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                n_rec += 1
            f.flush()
            if (k + 1) % 5 == 0:
                print(
                    f"  [{k + 1}/{len(run_idx)}] recs={n_rec} peak={torch.cuda.max_memory_allocated(a.device) / 2 ** 30:.1f}GB",
                    flush=True,
                )
    recs = [json.loads(l) for l in open(out)]
    summ = aggregate(recs)
    sfile = out.replace(".jsonl", ".summary.json")
    with open(sfile, "w") as f:
        json.dump(
            dict(
                model=LM.name,
                dataset=a.dataset,
                seed=a.seed,
                ckpt=ckpt,
                n_conv=len(items),
                n_rec=len(recs),
                summary=summ,
            ),
            f,
            indent=1,
        )
    print(
        f"\n{'cond':<18}{'n':>5}{'hit':>7}{'f1':>7}{'ref':>6}{'pos':>6}{'MB':>7}   upd    stb    abst   prev  first  order   recn"
    )
    for cond in sorted(summ, key=lambda c: -summ[c]["hit"]):
        s, k = (summ[cond], summ[cond]["kinds"])

        def g(name):
            return k.get(name, {}).get("hit", float("nan"))

        print(
            f"{cond:<18}{s['n']:>5}{s['hit']:>7.3f}{s['f1']:>7.3f}{s['refuse']:>6.2f}{s['npos']:>6.0f}{s['kv_mb']:>7.1f}  {g('updated'):>5.2f}  {g('stable'):>5.2f}  {g('abstain'):>5.2f}  {g('prev'):>5.2f}  {g('first'):>5.2f}  {g('order'):>5.2f}  {g('recency'):>5.2f}"
        )
    print(f"\n[peak] {torch.cuda.max_memory_allocated(a.device) / 2 ** 30:.1f}GB")
    print(f"[saved] {out}\n[saved] {sfile}")


if __name__ == "__main__":
    main()
