from __future__ import annotations
import os

ROOT = "/input0/lab"
MODELS_DIR = "/input0/models"
DATA_DIR = "/input0/datasets"
CKPT_DIR = f"{ROOT}/ckpt"
OUT_DIR = f"{ROOT}/results"
MODELS = {
    "qwen2.5-7b": "Qwen2.5-7B-Instruct",
    "llama-3.1-8b": "Llama-3.1-8B-Instruct",
    "qwen2.5-3b": "Qwen2.5-3B-Instruct",
    "mistral-7b": "Mistral-7B-Instruct-v0.3",
}


def model_path(name: str) -> str:
    if os.path.isabs(name):
        return name
    if name in MODELS:
        return os.path.join(MODELS_DIR, MODELS[name])
    cand = os.path.join(MODELS_DIR, name)
    if os.path.isdir(cand):
        return cand
    raise SystemExit(
        f"unknown model {name!r}; expected one of {sorted(MODELS)} or a directory under {MODELS_DIR}"
    )


DATASETS = {
    "csd2_order_test": dict(path=f"{DATA_DIR}/csd2/test_order.jsonl", kind="csd2"),
    "longmemeval": dict(path=f"{DATA_DIR}/real/longmemeval_oracle.jsonl", kind="real"),
}
SEEDS = (42, 1805, 1024)
SEED_OFFSETS = {42: 0, 1805: 10000, 1024: 20000}
N_MEM = 384
N_CODE = 1024
CODE_LAYER = -1
CODE_TEMP = 4.0
FPS_LAYERS = "21-27"
LAM_SCALE = 0.2
NOTE_TOKENS = 384
NOTE_CACHE = None
MAX_NEW = 16
CHUNK = 800
SYS = "You are a helpful assistant with a long-term memory of this conversation. Answer the question from the remembered facts. If a fact was never stated, reply exactly: not mentioned. Reply with a short phrase only."
NOTE_PROMPT = "Write detailed notes about this conversation so that I can answer questions about it later without re-reading it. Include every specific fact, name, place, date, number and preference. Only facts, no commentary."
RAG_TOKENS = N_MEM
RAG_CHUNK = 200
RAG_STRIDE = 100


def parse_layers(spec: str, n_layers: int) -> list[int]:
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
    return sorted({l % n_layers for l in out})
