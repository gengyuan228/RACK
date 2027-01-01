from __future__ import annotations

CUES_A = (
    "Actually",
    "Correction",
    "Update",
    "Just so you know",
    "For the record",
    "I should correct that",
    "Scratch that",
)
CUES_B = (
    "Hang on",
    "Wait",
    "Turns out",
    "Before I forget",
    "Funnily enough",
    "Slight amendment",
    "Let me revise that",
)
PLANT_A = [
    "{s} is {v}.",
    "Just so you know, {s} is {v}.",
    "For the record, {s} is {v}.",
    "Something worth knowing: {s} is {v}.",
    "I'll mention that {s} is {v}.",
    "One detail: {s} is {v}.",
    "You should know {s} is {v}.",
    "Noting this down — {s} is {v}.",
    "To give you context, {s} is {v}.",
    "As it happens, {s} is {v}.",
    "Quick bit of background: {s} is {v}.",
    "I might as well say {s} is {v}.",
    "FYI, {s} is {v}.",
    "Putting it plainly, {s} is {v}.",
]
PLANT_B = [
    "{s} happens to be {v}.",
    "Worth flagging: {s} is {v}.",
    "If it matters, {s} is {v}.",
    "Small thing about me: {s} is {v}.",
    "Remind me later that {s} is {v}.",
    "I'd better tell you {s} is {v}.",
    "By the way, {s} is {v}.",
    "Here's a fact about me: {s} is {v}.",
    "I ought to mention {s} is {v}.",
    "For your notes, {s} is {v}.",
    "As far as I know, {s} is {v}.",
    "Honestly, {s} is {v}.",
    "Might be handy: {s} is {v}.",
    "I can add that {s} is {v}.",
]
UPDATE_A = [
    "Actually, {s} is {v} now.",
    "Correction: {s} is {v}.",
    "Update — {s} is {v} these days.",
    "I should correct that: {s} is {v} now.",
    "Scratch that, {s} is {v}.",
    "For the record, {s} changed and is now {v}.",
    "Actually no, {s} is {v}.",
    "Update: it's {v} — {s} is {v} now.",
    "Just so you know, {s} is {v} as of this week.",
    "Correction, {s} is {v}, not what I said before.",
    "Actually, {s} turned out to be {v}.",
    "Update, {s} is {v} from now on.",
]
UPDATE_B = [
    "Hang on, {s} is {v} now.",
    "Wait — {s} is {v}, I misremembered.",
    "Turns out {s} is {v}.",
    "Before I forget, {s} is {v} these days.",
    "Funnily enough, {s} is {v} now.",
    "Slight amendment: {s} is {v}.",
    "Let me revise that: {s} is {v}.",
    "Hang on, {s} is {v} as it stands.",
    "Wait, it's {v} — {s} is {v}.",
    "Turns out {s} is {v} after all.",
    "Before I forget, they changed it — {s} is {v}.",
    "Funnily enough, {s} ended up being {v}.",
]
NEGATE_A = [
    "Actually, {s} isn't {v0} any more.",
    "{s} is no longer {v0}, if that matters.",
    "I should correct that — {s} is not {v0} now.",
    "Scratch that, {s} isn't {v0} any more.",
    "Update: {s} is not {v0} any more.",
    "For the record, {s} isn't {v0} now.",
    "Actually, that's out of date — {s} isn't {v0}.",
    "Just so you know, {s} is not {v0} any more.",
    "Actually, {s} is no longer {v0}.",
    "Correction, it's not {v0} — {s} isn't {v0} now.",
]
NEGATE_B = [
    "Hang on, {s} isn't {v0} now.",
    "{s} is not {v0} any more, sorry.",
    "Wait, that's stale — {s} isn't {v0}.",
    "Turns out {s} isn't {v0} any more.",
    "Before I forget, {s} is no longer {v0}.",
    "Funnily enough, {s} isn't {v0} these days.",
    "Slight amendment: {s} is not {v0} any more.",
    "Let me revise that — {s} isn't {v0} now.",
    "Hang on, {s} is not {v0} any more.",
    "Wait, that {v0} is out of date — {s} isn't {v0} now.",
]
CONFLICT_A = [
    "Actually, I made that up — {s} was never {v0}.",
    "Correction, {s} isn't {v0}; I got it wrong earlier.",
    "Update: forget the earlier {v0}, none of that was right.",
    "I should correct that — {s} was never really {v0}.",
    "Scratch that, {s} isn't {v0} at all.",
    "Actually, that whole bit about {v0} was a mistake.",
    "For the record, {s} was never {v0}.",
    "Correction: I never said anything true about {v0}.",
    "Actually, scrap the {v0} answer, it was never right.",
    "I should correct that — {v0} was never the case.",
]
CONFLICT_B = [
    "Hang on, that was wrong — {s} was never {v0}.",
    "Wait, I invented the {v0} part, ignore it.",
    "Turns out {s} was never {v0} at all.",
    "Before I forget, drop the {v0} thing, it was wrong.",
    "Funnily enough, {s} isn't {v0} and never was.",
    "Slight amendment: {s} was never {v0}.",
    "Let me revise that — the {v0} detail was invented.",
    "Turns out I was wrong about {v0} from the start.",
    "Hang on, ignore {v0} — that was never true.",
    "Wait, {s} was never {v0}, I said that wrong.",
]
TEMPLATES = {
    "A": dict(plant=PLANT_A, update=UPDATE_A, negate=NEGATE_A, conflict=CONFLICT_A, cues=CUES_A),
    "B": dict(plant=PLANT_B, update=UPDATE_B, negate=NEGATE_B, conflict=CONFLICT_B, cues=CUES_B),
}
TOPICS = [
    "week planning",
    "sleep",
    "cooking",
    "notes",
    "running",
    "reading",
    "budgeting",
    "commuting",
    "plants",
    "coffee",
    "email",
    "backups",
    "travel packing",
    "focus",
    "stretching",
    "meal prep",
    "posture",
    "language learning",
    "photography",
    "board games",
    "gardening",
    "cycling",
    "public speaking",
    "time zones",
    "home office",
    "hydration",
    "decluttering",
    "podcasts",
    "volunteering",
    "taxes",
]
ASK = [
    "Any advice on {t}?",
    "What's a good approach to {t}?",
    "I keep struggling with {t}.",
    "Do you have tips for {t}?",
    "How would you handle {t}?",
    "I'd like to get better at {t}.",
    "What works for you when it comes to {t}?",
    "Is there a simple way to improve {t}?",
]
ADVICE = [
    "For {t}, start with one small change and keep it going for two weeks.",
    "On {t}, consistency beats intensity — pick a fixed slot and protect it.",
    "For {t}, write down what you already do, then change one thing.",
    "With {t}, lower the barrier first and optimise later.",
    "On {t}, a short checklist usually does more than a big plan.",
    "For {t}, try a two-week experiment and keep whatever sticks.",
    "On {t}, block time in the calendar rather than relying on motivation.",
    "For {t}, measure one number so you can tell whether it helps.",
]
CHATTER_USER = [
    "Work has been hectic lately.",
    "I'm a bit tired today.",
    "Traffic was awful this morning.",
    "It's been raining all week.",
    "I had a long call earlier.",
    "The internet keeps dropping.",
    "I should go to bed earlier.",
    "I've been drinking too much coffee.",
    "My back hurts from sitting.",
    "Nothing much happened today.",
]
CHATTER_ASSIST = [
    "That sounds tiring.",
    "Hope the week eases up.",
    "Rainy weeks do drag on.",
    "Worth taking a proper break.",
    "Let's keep things simple then.",
    "Good to know.",
    "Fair enough.",
    "Makes sense.",
]


def assert_disjoint():
    seen = {}
    for name in ("A", "B"):
        t = TEMPLATES[name]
        for kind in ("plant", "update", "negate", "conflict"):
            for fr in t[kind]:
                if fr in seen:
                    raise AssertionError(f"template shared by {seen[fr]} and {name}: {fr!r}")
                seen[fr] = name
        for c in t["cues"]:
            if c in seen:
                raise AssertionError(f"cue shared by {seen[c]} and {name}: {c!r}")
            seen[c] = name
    for a in TEMPLATES["A"]["cues"]:
        for b in TEMPLATES["B"]["cues"]:
            if a.lower() in b.lower() or b.lower() in a.lower():
                raise AssertionError(f"cue overlap: {a!r} vs {b!r}")
    return True


def template_stats():
    out = {}
    for name in ("A", "B"):
        t = TEMPLATES[name]
        out[name] = {k: len(t[k]) for k in ("plant", "update", "negate", "conflict", "cues")}
        out[name]["filler_user"] = len(ASK) + len(CHATTER_USER)
        out[name]["filler_assist"] = len(ADVICE) + len(CHATTER_ASSIST)
    return out
