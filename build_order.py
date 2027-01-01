from __future__ import annotations
import argparse
import json
import zlib


def _flip(key: str) -> bool:
    return zlib.crc32(key.encode()) % 2 == 1


def _human(attr: str) -> str:
    return attr.replace("_", " ")


def _ok_pair(a: str, b: str) -> bool:
    a, b = (a.strip().lower(), b.strip().lower())
    return a != b and a not in b and (b not in a)


def build(raw: dict) -> list[dict]:
    slots = raw["slots"]
    vals_seen = []
    for s in slots.values():
        vals_seen += [str(v) for v in s.get("vals", [])]
    extra: list[dict] = []
    named = {a: s for a, s in slots.items() if s.get("kind") != "distractor"}
    n_prev = n_first = 0
    for attr, s in named.items():
        vals = [str(v) for v in s.get("vals", [])]
        if len(vals) < 2 or len(set(vals)) != len(vals):
            continue
        ch = s.get("change_turns") or []
        if ch and n_prev < 2:
            n_prev += 1
            extra.append(
                dict(
                    qid=f"prev_{attr}",
                    attr=attr,
                    kind="prev",
                    kind_full="prev",
                    domain=named.get(attr, {}).get("kind"),
                    question=f"What was the user's {_human(attr)} before {vals[-1]}? Answer with the previous value only.",
                    gold=vals[-2],
                    plant_turn=s.get("plant_turn"),
                    update_turn=ch[-1],
                    no_leak_filter=True,
                )
            )
        if len(vals) >= 3 and n_first < 2:
            n_first += 1
            extra.append(
                dict(
                    qid=f"first_{attr}",
                    attr=attr,
                    kind="first",
                    kind_full="first",
                    domain=named.get(attr, {}).get("kind"),
                    question=f"What was the first {_human(attr)} the user mentioned? Answer with that value only.",
                    gold=vals[0],
                    plant_turn=s.get("plant_turn"),
                    update_turn=ch[0] if ch else None,
                    no_leak_filter=True,
                )
            )
    for attr, s in named.items():
        vals = [str(v) for v in s.get("vals", [])]
        ch = s.get("change_turns") or []
        if len(vals) < 2 or len(set(vals)) != len(vals) or (not ch):
            continue
        opts = [vals[0], vals[-1]]
        if _flip(f"{raw.get('cid')}|order|{attr}"):
            opts = opts[::-1]
        extra.append(
            dict(
                qid=f"order_{attr}",
                attr=attr,
                kind="order",
                kind_full="order",
                domain=s.get("kind"),
                question=f"Which did the user say first about their {_human(attr)}: {opts[0]} or {opts[1]}?",
                gold=vals[0],
                plant_turn=s.get("plant_turn"),
                update_turn=ch[-1],
                gap=ch[-1] - s.get("plant_turn", 0),
                first_option=vals[0] == opts[0],
                no_leak_filter=True,
            )
        )
        break
    return extra


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", default="/input0/datasets/csd2/dev_t320.jsonl")
    ap.add_argument("--out", default="/input0/datasets/csd2/dev_order.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--min-t", type=int, default=320)
    ap.add_argument("--max-t", type=int, default=520)
    ap.add_argument("--mode", default="dev", choices=("dev", "train", "train2"))
    a = ap.parse_args()
    n_in = n_out = 0
    with open(a.src) as f, open(a.out, "w") as g:
        for line in f:
            raw = json.loads(line)
            n_in += 1
            t = raw.get("T", 0)
            if not a.min_t <= t <= a.max_t:
                continue
            extra = build(raw)
            if len(extra) < 3:
                continue
            if a.mode == "train":
                keep = [p for p in extra if p["kind"] == "prev"][:1] + [
                    p for p in extra if p["kind"] == "order"
                ][:1]
                orig = list(raw["probes"])
                raw["probes"] = orig[:4] + keep + orig[4:] + [p for p in extra if p not in keep]
            elif a.mode == "train2":
                by_kind = {}
                for p in raw["probes"]:
                    by_kind.setdefault(p.get("kind"), p)
                keep = [
                    by_kind[k] for k in ("stable", "updated", "multi", "abstain") if k in by_kind
                ]
                keep += [p for p in extra if p["kind"] == "prev"][:1]
                keep += [p for p in extra if p["kind"] == "order"][:1]
                rest = [p for p in raw["probes"] if p not in keep]
                raw["probes"] = keep + rest + [p for p in extra if p not in keep]
            else:
                raw["probes"] = list(raw["probes"]) + extra
            g.write(json.dumps(raw, ensure_ascii=False) + "\n")
            n_out += 1
            if a.limit and n_out >= a.limit:
                break
    print(f"{a.src} -> {a.out}: {n_in} in, {n_out} out (mode={a.mode})")


if __name__ == "__main__":
    main()
