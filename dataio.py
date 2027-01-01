from __future__ import annotations
import json
import math
import configs as C


def _probe(p: dict) -> dict:
    return dict(
        q=p.get("question") or p.get("q"),
        gold=str(p.get("gold") or ""),
        kind=str(p.get("kind_full") or p.get("kind") or "stable"),
        qtype=str(p.get("qtype") or p.get("domain") or p.get("kind") or ""),
        attr=p.get("attr"),
        domain=p.get("domain"),
        dt=None,
        template_set=p.get("template_set"),
        stale=p.get("stale"),
        plant_turn=p.get("plant_turn"),
        update_turn=p.get("update_turn"),
        no_leak_filter=bool(p.get("no_leak_filter")),
        gap=p.get("gap"),
    )


def load(name: str, limit: int | None = None, round_turns: int = 24) -> list[dict]:
    spec = C.DATASETS[name]
    out = []
    for raw in (json.loads(l) for l in open(spec["path"])):
        turns = raw.get("conv") or raw.get("turns") or []
        msgs = [(m["role"], str(m.get("content", ""))) for m in turns]
        if not msgs:
            continue
        if spec["kind"] == "csd":
            if not spec["min_turns"] <= raw.get("T", 0) <= spec["max_t"]:
                continue
            n_rounds = math.ceil((len(msgs) + 1) / round_turns)
            raw_start = (n_rounds - 1) * round_turns
            probes = []
            for p in raw.get("probes", []):
                pts = [t for t in (p.get("plant_turn"), p.get("update_turn")) if t is not None]
                if pts and max(pts) >= raw_start:
                    continue
                probes.append(_probe(p))
        else:
            probes = [_probe(p) for p in raw.get("probes", [])]
        if spec["kind"] == "csd2":
            for p in probes:
                p["dt"] = len(msgs) - p["update_turn"] if p.get("update_turn") else None
        if not probes:
            continue
        out.append(
            dict(
                cid=str(raw.get("cid")),
                dataset=name,
                msgs=msgs,
                probes=probes,
                T=raw.get("T"),
                tokens_approx=raw.get("tokens_approx"),
            )
        )
    return out[:limit] if limit else out


def describe(name: str, limit: int | None = None) -> str:
    items = load(name, limit)
    ctx = sorted((i["tokens_approx"] for i in items if i.get("tokens_approx")))
    kinds = {}
    for i in items:
        for p in i["probes"]:
            kinds[p["kind"]] = kinds.get(p["kind"], 0) + 1
    s = f"{name}: {len(items)} conversations, {sum((len(i['probes']) for i in items))} probes, kinds {kinds}"
    if ctx:
        s += f", approx tokens p50 {ctx[len(ctx) // 2]} max {ctx[-1]}"
    return s
