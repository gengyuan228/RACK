from __future__ import annotations
import re

ART = re.compile("\\b(a|an|the|of|to|in|on|at|for|and|is|was|were|did|does|do)\\b")
REFUSE = re.compile(
    "not mentioned|never mentioned|no information|don'?t know|no idea|cannot say|cannot (find|determine)|didn'?t (?:say|mention)|was ?n'?t (?:stated|mentioned)|no specific information",
    re.I,
)


def norm(s: str) -> str:
    s = str(s).lower()
    s = re.sub("[^a-z0-9\\u4e00-\\u9fff ]", " ", s)
    s = ART.sub(" ", s)
    return " ".join(s.split())


def toks(s: str) -> list[str]:
    return [w for w in norm(s).split() if len(w) > 1]


def alternatives(gold: str) -> list[str]:
    out = []
    for p in re.split("also acceptable|alternatively|\\bor\\b|;|\\|", str(gold), flags=re.I):
        p = re.sub("\\(.*?\\)", " ", p)
        p = re.sub("^\\s*[\\d.]+\\s*", "", p).strip(" .'\"")
        if toks(p):
            out.append(p)
    return out or [str(gold)]


UNANSWERABLE = ("unanswerable", "not mentioned", "not stated", "unknown", "n/a")


def hit(pred: str, gold: str, kind: str = "stable") -> bool:
    if kind == "abstain" or str(gold).strip().lower() in UNANSWERABLE:
        return bool(REFUSE.search(pred or ""))
    p, pn = (set(norm(pred).split()), norm(pred))
    for alt in alternatives(gold):
        an = norm(alt)
        if an and an in pn:
            return True
        at = toks(alt)
        if at and sum((1 for w in at if w in p)) / len(at) >= 2 / 3:
            return True
    return False


def token_f1(pred: str, gold: str) -> float:
    p, g = (norm(pred).split(), norm(gold).split())
    if not p or not g:
        return 0.0
    gs, common = (list(g), 0)
    for w in p:
        if w in gs:
            gs.remove(w)
            common += 1
    if common == 0:
        return 0.0
    prec, rec = (common / len(p), common / len(g))
    return 2 * prec * rec / (prec + rec)


def is_refusal(pred: str) -> bool:
    return bool(REFUSE.search(pred or ""))


def gold_in_question(gold: str, question: str) -> bool:
    g = toks(gold)
    if not g:
        return False
    q = set(norm(question).split())
    return all((w in q for w in g))
