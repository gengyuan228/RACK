from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
import time
import torch


def parse_layers(spec: str, n: int) -> list[int]:
    if spec == "last7":
        return list(range(n - 7, n))
    out = []
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted({l % n for l in out})


def read_convs(path: str, n: int) -> list[list[dict]]:
    out = []
    for line in open(path):
        raw = json.loads(line)
        turns = raw.get("conv") or raw.get("turns") or []
        msgs = [{"role": m["role"], "content": str(m.get("content", ""))} for m in turns]
        if not msgs:
            continue
        out.append(msgs)
        if len(out) >= n:
            break
    return out


def kmeans_levels(
    X: torch.Tensor, n_levels: int, n_code: int, iters: int, g: torch.Generator
) -> tuple[torch.Tensor, str]:
    d = X.shape[1]
    books = torch.zeros(n_levels, n_code, d, dtype=torch.float32)
    res = X
    base = float(X.norm().clamp_min(1e-06))
    note = []
    for lev in range(n_levels):
        C = min(n_code, int(res.shape[0]))
        perm = torch.randperm(res.shape[0], generator=g).to(res.device)
        B = res[perm[:C]].clone()
        for _ in range(max(int(iters), 1)):
            dist = torch.cdist(res, B)
            a = dist.argmin(1)
            cnt = torch.bincount(a, minlength=C)
            sums = torch.zeros_like(B)
            sums.index_add_(0, a, res)
            nz = cnt > 0
            B[nz] = sums[nz] / cnt[nz].unsqueeze(1).float()
            if bool((~nz).any()):
                nbad = min(int((~nz).sum()), int(res.shape[0]))
                worst = dist.min(1).values.topk(nbad).indices
                bad = (~nz).nonzero().reshape(-1)[:nbad]
                B[bad] = res[worst]
        a = torch.cdist(res, B).argmin(1)
        if C < n_code:
            B = torch.cat([B, B[:1].expand(n_code - C, d)], 0)[:n_code].contiguous()
        books[lev] = B.cpu()
        res = res - B[a]
        note.append(float(res.norm() / base))
    return (books, " ".join((f"{x:.3f}" for x in note)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="/input0/datasets/csd2/train_ord.jsonl")
    ap.add_argument("--n-pool", type=int, default=16)
    ap.add_argument("--n-mem", type=int, default=1024)
    ap.add_argument("--n-code", type=int, default=8192)
    ap.add_argument("--n-levels", type=int, default=3)
    ap.add_argument("--kmeans-iters", type=int, default=4)
    ap.add_argument("--layers", default="last7")
    ap.add_argument(
        "--fit-layers",
        default="all",
        help="which layers' banks the k-means fits: all (the reference writer codes EVERY layer; the band only decides which layers are matched) or band",
    )
    ap.add_argument("--code-layer", type=int, default=-1)
    ap.add_argument("--k-bits", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--tag", default="zt_m1024")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    sys.path.insert(0, "/input0/lab")
    import configs as C
    import kvmem
    import lm as L

    md5 = hashlib.md5(open(__file__, "rb").read()).hexdigest()
    torch.manual_seed(a.seed)
    path = C.model_path(a.model)
    print(f"[cmd] {' '.join(sys.argv)}", flush=True)
    print(f"[code] {os.path.abspath(__file__)} md5={md5}", flush=True)
    print(f"[seed] {a.seed}  model={path}  data={a.data} n_pool={a.n_pool}", flush=True)
    t0 = time.time()
    LM = L.LM(path, device=a.device)
    layers = parse_layers(a.layers, LM.n_layers)
    code_layer = LM.n_layers - 1 if a.code_layer < 0 else a.code_layer % LM.n_layers
    fit_layers = (
        list(range(LM.n_layers))
        if str(a.fit_layers) == "all"
        else parse_layers(a.fit_layers, LM.n_layers)
    )
    H, D = (LM.n_kv_heads, LM.head_dim)
    d = H * D
    print(
        f"[model] {LM.name} L={LM.n_layers} H={H} D={D} band={layers[0]}-{layers[-1]} code_layer={code_layer} M={a.n_mem} |C|={a.n_code} levels={a.n_levels}",
        flush=True,
    )
    pool = {l: [] for l in fit_layers}
    convs = read_convs(a.data, a.n_pool)
    print(f"[pool] {len(convs)} conversations fit_layers={len(fit_layers)}", flush=True)
    for i, msgs in enumerate(convs):
        ids = LM.ids([{"role": "system", "content": C.SYS}] + msgs, gen=False)
        base = LM.prefill_chunked(ids)
        try:
            S = int(base.phys_len)
            if S <= a.n_mem:
                print(f"  [pool] {i} skip S={S}", flush=True)
                continue
            idx = kvmem.fps_indices(base.cache, S, a.n_mem, layers, LM.device)
            for l in fit_layers:
                V = base.cache.layers[l].values[0].index_select(1, idx)
                Vn, _s = kvmem.per_head_norm(V.permute(1, 0, 2).float())
                pool[l].append(Vn.reshape(a.n_mem, -1).cpu())
        finally:
            base.close()
            torch.cuda.empty_cache()
        print(f"  [pool] {i + 1}/{len(convs)} S={S} ({time.time() - t0:.0f}s)", flush=True)
    g = torch.Generator().manual_seed(a.seed + 1234)
    book_q = torch.zeros(a.n_levels, LM.n_layers, a.n_code, d, dtype=torch.float32)
    notes = {}
    for l in fit_layers:
        X = torch.cat(pool[l], 0).to(LM.device)
        books, note = kmeans_levels(X, a.n_levels, a.n_code, a.kmeans_iters, g)
        book_q[:, l] = books
        notes[l] = note
        print(f"  [km] layer={l} rows={int(X.shape[0])} cumrel={note}", flush=True)
        del X, books
        torch.cuda.empty_cache()
    args = dict(
        writer="vq",
        vq_mode="quant",
        mem_mode="select",
        cluster_val="mean",
        assign_mean=1,
        assign_rand=0,
        assign_seed=7,
        place="off",
        place_sur_frac=0.0,
        place_seed=1234,
        depth_split="off",
        n_levels=a.n_levels,
        n_code=a.n_code,
        code_layer=code_layer,
        k_bits=a.k_bits,
        code_temp=4.0,
        vq_replace=0,
        vq_mixed=0,
        vq_mixed_frac=0.5,
        vq_shared=0,
        latent_dim=64,
        enc_hidden=512,
        dec_hidden=256,
        mix_segs=64,
        n_anchor=0,
        film_w=0.0,
        alloc="",
        fps_layers=f"{layers[0]}-{layers[-1]}",
        score_layers=f"{layers[0]}-{layers[-1]}",
        match_layers=f"{layers[0]}-{layers[-1]}",
        n_mem=a.n_mem,
        kmeans_batches=len(convs),
        kmeans_iters=a.kmeans_iters,
        zero_training=1,
        seed=a.seed,
        model=path,
        data=a.data,
    )
    sd = dict(
        writer_kind="vq",
        step=0,
        args=args,
        writer=dict(
            book=torch.zeros(a.n_levels, 1, d),
            dec_w=torch.zeros(LM.n_layers, 1, 1),
            dec_b=torch.zeros(LM.n_layers, 1),
            lam=torch.zeros(LM.n_layers, a.n_mem),
            book_q=book_q,
        ),
    )
    out = a.out or f"/input0/lab/runs/{LM.name}/{a.tag}/ckpt_final.pt"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save(sd, out)
    args_r = dict(args, vq_raw=1)
    sd_r = dict(
        writer_kind="vq",
        step=0,
        args=args_r,
        writer=dict(
            book=sd["writer"]["book"],
            dec_w=sd["writer"]["dec_w"],
            dec_b=sd["writer"]["dec_b"],
            lam=sd["writer"]["lam"],
            book_q=book_q,
        ),
    )
    out_r = out.replace(".pt", "_realv.pt")
    torch.save(sd_r, out_r)
    summ = dict(
        model=LM.name,
        model_path=path,
        data=a.data,
        n_pool=len(convs),
        band=[layers[0], layers[-1]],
        code_layer=code_layer,
        n_mem=a.n_mem,
        n_code=a.n_code,
        n_levels=a.n_levels,
        kmeans_iters=a.kmeans_iters,
        seed=a.seed,
        cumrel=notes,
        ckpt=out,
        ckpt_realv=out_r,
        sec=round(time.time() - t0, 1),
    )
    with open(out.replace(".pt", ".json"), "w") as f:
        json.dump(summ, f, indent=1)
    print(f"[saved] {out} ({os.path.getsize(out) / 2 ** 30:.2f} GiB)", flush=True)
    print(f"[done] {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
