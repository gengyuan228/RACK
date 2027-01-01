from __future__ import annotations
import argparse
import collections
import json
import os
import random
import lexicon as LX
import templates as TP

T_GRID = [40, 80, 120, 160, 240, 320, 480, 640, 800, 1000, 1200]
DT_GRID = [2, 8, 24, 64, 128, 256]
D_GRID = [1, 5, 12]
KINDS = ("stable", "updated", "multi", "negated", "conflict", "abstain")
SLOTS_PATH = os.environ.get("CSD2_OUT", "/input0/datasets/csd2")
_FILLER_TEXT = " ".join(
    TP.TOPICS
    + TP.ASK
    + TP.ADVICE
    + TP.CHATTER_USER
    + TP.CHATTER_ASSIST
    + TP.PLANT_A
    + TP.PLANT_B
    + TP.UPDATE_A
    + TP.UPDATE_B
    + TP.NEGATE_A
    + TP.NEGATE_B
    + TP.CONFLICT_A
    + TP.CONFLICT_B
).lower()
SAFE_ABSTAIN = [a for a in LX.ATTRS if not any((v.lower() in _FILLER_TEXT for v in LX.ATTRS[a][2]))]


def _pick_spread(pool: list[str], k: int, rng: random.Random) -> list[str]:
    shuffled = rng.sample(pool, len(pool))
    out, seen = ([], set())
    for a in shuffled:
        if len(out) >= k:
            break
        d = LX.ATTRS[a][0]
        if d not in seen:
            out.append(a)
            seen.add(d)
    for a in shuffled:
        if len(out) >= k:
            break
        if a not in out:
            out.append(a)
    return out


def _surface(attr: str, ts: str, rng: random.Random) -> str:
    return rng.choice(LX.ATTRS[attr][3 if ts == "A" else 4])


def _question(attr: str, ts: str, rng: random.Random) -> str:
    return rng.choice(LX.ATTRS[attr][5 if ts == "A" else 6])


def _values(attr: str) -> list[str]:
    return LX.ATTRS[attr][2]


def _pick_values(attr: str, k: int, rng: random.Random) -> list[str]:
    vals = _values(attr)
    if len(vals) < k:
        vals = vals + [f"{v} (alt {i})" for i, v in enumerate(vals)]
    return rng.sample(vals, k)


def build(
    rng: random.Random,
    T: int,
    dt: int,
    D: int,
    ts: str,
    attr_pool: list[str],
    map_kinds: bool = False,
) -> dict:
    tset = TP.TEMPLATES[ts]
    n_turns = max(T, 40)
    body_kinds = KINDS[:-1]
    body = _pick_spread(attr_pool, len(body_kinds), rng)
    probe_attrs = dict(zip(body_kinds, body))
    distract = list(_pick_spread([x for x in attr_pool if x not in body], D, rng))
    if not distract:
        distract = [a for a in attr_pool if a not in body][:1]
    plant_end = max(4, n_turns // 3)
    base_plant = rng.randrange(0, max(2, plant_end // 2)) * 2
    slots = {}

    def slot(attr, kind, k_vals):
        vals = _pick_values(attr, k_vals, rng)
        st = dict(
            attr=attr,
            kind=kind,
            vals=vals,
            surface=_surface(attr, ts, rng),
            plant_turn=base_plant + 2 * rng.randrange(0, max(1, len(probe_attrs))),
            change_turns=[],
        )
        st["plant_turn"] = min(st["plant_turn"], max(0, plant_end - 2))
        if st["plant_turn"] % 2:
            st["plant_turn"] -= 1
        return st

    for kind, attr in probe_attrs.items():
        if kind == "stable":
            slots[attr] = slot(attr, kind, 1)
        elif kind in ("updated", "negated", "conflict"):
            slots[attr] = slot(attr, kind, 2)
        elif kind == "multi":
            slots[attr] = slot(attr, kind, 3)
    for attr in distract:
        slots[attr] = slot(attr, "distractor", 1)
    dt = min(dt, max(2, n_turns - 8))
    earliest_plant = min((s["plant_turn"] for s in slots.values()), default=0)
    last = max(earliest_plant + 4, (n_turns - dt) // 2 * 2)
    for idx, (attr, st) in enumerate(slots.items()):
        t_end = min(last - 2 * (idx % 4), (n_turns - 2) // 2 * 2)
        t_end = max(t_end, st["plant_turn"] + 2 + t_end % 2)
        if st["kind"] in ("updated", "negated", "conflict"):
            st["change_turns"] = [t_end]
        elif st["kind"] == "multi":
            t2 = t_end
            t1 = t2 - max(4, min(dt, max(4, t2 - st["plant_turn"] - 2)))
            t1 = t1 // 2 * 2
            if t1 <= st["plant_turn"]:
                t1 = st["plant_turn"] + 2
            if t1 >= t2:
                st["kind"] = "updated"
                st["vals"] = st["vals"][:2]
                st["change_turns"] = [t2]
            else:
                st["change_turns"] = [t1, t2]
    turns = []
    fi = 0
    used = {k: 0 for k in ("plant", "update", "negate", "conflict")}
    for t in range(n_turns):
        if t % 2 == 0:
            parts, seen = ([], set())
            for attr, st in slots.items():
                if st["plant_turn"] == t:
                    parts.append(rng.choice(tset["plant"]).format(s=st["surface"], v=st["vals"][0]))
                    used["plant"] += 1
                if t in st["change_turns"]:
                    i = st["change_turns"].index(t)
                    if st["kind"] in ("updated", "multi"):
                        parts.append(
                            rng.choice(tset["update"]).format(
                                s=st["surface"], v=st["vals"][min(i + 1, len(st["vals"]) - 1)]
                            )
                        )
                        used["update"] += 1
                    elif st["kind"] == "negated":
                        parts.append(
                            rng.choice(tset["negate"]).format(s=st["surface"], v0=st["vals"][0])
                        )
                        used["negate"] += 1
                    elif st["kind"] == "conflict":
                        parts.append(
                            rng.choice(tset["conflict"]).format(s=st["surface"], v0=st["vals"][0])
                        )
                        used["conflict"] += 1
            topic = rng.choice(TP.TOPICS)
            if rng.random() < 0.55:
                line = rng.choice(TP.ASK).format(t=topic)
            else:
                line = rng.choice(TP.CHATTER_USER)
            if line not in seen:
                parts.append(line)
                seen.add(line)
            if rng.random() < 0.35:
                pool = [x for x in TP.CHATTER_USER if x not in seen]
                if pool:
                    parts.append(rng.choice(pool))
            turns.append({"role": "user", "content": " ".join(parts)})
        else:
            topic = rng.choice(TP.TOPICS)
            prev = turns[-1]["content"] if turns else ""
            for cand in TP.TOPICS:
                if cand in prev:
                    topic = cand
                    break
            if rng.random() < 0.6:
                body = rng.choice(TP.ADVICE).format(t=topic)
            else:
                body = rng.choice(TP.CHATTER_ASSIST)
            if rng.random() < 0.3:
                add = rng.choice([x for x in TP.CHATTER_ASSIST if x not in body])
                body += " " + add
            turns.append({"role": "assistant", "content": body})
    probes = []
    for kind, attr in probe_attrs.items():
        q = _question(attr, ts, rng)
        st = slots[attr]
        k = st["kind"]
        if k == "stable":
            gold, stale = (st["vals"][0], None)
        elif k == "updated":
            gold, stale = (st["vals"][1], st["vals"][0])
        elif k == "multi":
            gold, stale = (st["vals"][2], st["vals"][1])
        else:
            gold, stale = ("unanswerable", st["vals"][0])
        probes.append(
            dict(
                qid=f"{k}_{attr}",
                attr=attr,
                kind=k,
                domain=LX.ATTRS[attr][0],
                question=q,
                gold=gold,
                stale=stale,
                plant_turn=st["plant_turn"],
                update_turn=st["change_turns"][-1] if st["change_turns"] else None,
                template_set=ts,
            )
        )
    text_low = " ".join((t["content"] for t in turns)).lower()
    planted = set(slots)
    cands = [
        a
        for a in SAFE_ABSTAIN
        if a not in planted and (not any((v.lower() in text_low for v in LX.ATTRS[a][2])))
    ]
    if not cands:
        cands = [
            a
            for a in attr_pool
            if a not in planted and (not any((v.lower() in text_low for v in LX.ATTRS[a][2])))
        ]
    abstain_attr = rng.choice(cands)
    probes.append(
        dict(
            qid=f"abstain_{abstain_attr}",
            attr=abstain_attr,
            kind="abstain",
            domain=LX.ATTRS[abstain_attr][0],
            question=_question(abstain_attr, ts, rng),
            gold="unanswerable",
            stale=None,
            plant_turn=None,
            update_turn=None,
            template_set=ts,
        )
    )
    return dict(
        T=n_turns,
        dt=dt,
        D=len(distract),
        template_set=ts,
        turns=turns,
        probes=_map_kinds(probes) if map_kinds else probes,
        slots={
            a: dict(
                kind=s["kind"],
                vals=s["vals"],
                plant_turn=s["plant_turn"],
                change_turns=s["change_turns"],
            )
            for a, s in slots.items()
        },
    )


def _map_kinds(probes: list[dict]) -> list[dict]:
    mapping = {"multi": "updated", "negated": "abstain", "conflict": "abstain"}
    out = []
    for p in probes:
        q = dict(p)
        q["kind_full"] = p["kind"]
        q["kind"] = mapping.get(p["kind"], p["kind"])
        out.append(q)
    return out


def verify(items: list[dict]) -> None:
    for it in items:
        text = " ".join((t["content"] for t in it["turns"]))
        low = text.lower()
        for p in it["probes"]:
            kind = p.get("kind_full", p["kind"])
            if kind in ("stable", "updated", "multi"):
                if p["gold"].lower() not in low:
                    raise AssertionError(
                        f"{it['cid']}: gold {p['gold']!r} absent from text ({p['attr']}, {kind})"
                    )
            if kind in ("updated", "multi"):
                if p["stale"] and p["stale"].lower() not in low:
                    raise AssertionError(
                        f"{it['cid']}: stale {p['stale']!r} absent ({p['attr']}, {kind})"
                    )
            if kind in ("negated", "conflict"):
                if p["stale"] and p["stale"].lower() not in low:
                    raise AssertionError(
                        f"{it['cid']}: retired value {p['stale']!r} absent ({p['attr']}, {kind})"
                    )
            if kind == "abstain":
                for v in LX.ATTRS[p["attr"]][2]:
                    if v.lower() in low:
                        raise AssertionError(
                            f"{it['cid']}: abstain attribute {p['attr']} leaks value {v!r}"
                        )


def generate(
    n: int,
    seed: int,
    ts: str,
    out: str,
    dump: int = 0,
    fname: str = "",
    tmin: int = 0,
    tmax: int = 10**9,
) -> None:
    TP.assert_disjoint()
    rng = random.Random(seed)
    attr_pool = list(LX.ATTRS)
    tgrid = [t for t in T_GRID if tmin <= t <= tmax] or [max(tmin, 40)]
    cells = [(T, dt, D) for T in tgrid for dt in DT_GRID for D in D_GRID if dt <= T - 8]
    items = []
    for i in range(n):
        T, dt, D = cells[i % len(cells)]
        T = max(40, T + rng.choice([-8, 0, 0, 8]))
        conv = build(
            rng, T, dt, D, ts, attr_pool, map_kinds=ts == "A" and fname.startswith("train")
        )
        conv.update(cid=f"csd2_{ts}_{seed}_{i:06d}", seed=seed)
        items.append(conv)
    verify(items)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    kinds = collections.Counter((p["kind"] for it in items for p in it["probes"]))
    doms = collections.Counter((p["domain"] for it in items for p in it["probes"]))
    toks = [sum((len(t["content"]) for t in it["turns"])) // 4 for it in items]
    toks.sort()
    print(f"{out}: {len(items)} conversations, templates={ts}")
    print(f"  probes {dict(kinds)}")
    print(f"  domains {dict(doms)}")
    print(
        f"  approx context tokens: p10 {toks[len(toks) // 10]} p50 {toks[len(toks) // 2]} p90 {toks[len(toks) * 9 // 10]} max {toks[-1]}"
    )
    for it in items[:dump]:
        print("=" * 78)
        print(f"cid={it['cid']} T={it['T']} dt={it['dt']} D={it['D']} set={it['template_set']}")
        for t in it["turns"][:6]:
            print(f"  {t['role'][:4]}: {t['content'][:150]}")
        print("  ...")
        for p in it["probes"]:
            print(f"  [{p['kind']:<9}] {p['question']}  gold={p['gold']!r} stale={p['stale']!r}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "dev", "test", "pilot"])
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--dump", type=int, default=0)
    ap.add_argument(
        "--tmin",
        type=int,
        default=0,
        help="minimum turns; use 320 for the long-context evaluation split",
    )
    ap.add_argument("--tmax", type=int, default=10**9)
    a = ap.parse_args()
    split_cfg = {
        "train": (30000, 42, "A", "train.jsonl"),
        "dev": (3000, 1805, "B", "dev.jsonl"),
        "test": (3000, 1024, "B", "test.jsonl"),
        "pilot": (200, 7, "B", "pilot.jsonl"),
    }
    n, seed, ts, fname = split_cfg[a.split]
    suffix = f"_t{a.tmin}" if a.tmin else ""
    out = a.out or os.path.join(SLOTS_PATH, fname.replace(".jsonl", f"{suffix}.jsonl"))
    generate(a.n or n, a.seed or seed, ts, out, dump=a.dump, fname=fname, tmin=a.tmin, tmax=a.tmax)
