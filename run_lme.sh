set -e
cd "$(dirname "$0")"
PYTHON="${PYTHON:-/usr/bin/python3}"
MODEL="${1:-llama-3.1-8b}"
TAG="${2:-$MODEL}"
OUT="runs/$TAG/zt_m1024"
if [ ! -f "$OUT/ckpt_final.pt" ]; then
  mkdir -p "$OUT"
  "$PYTHON" zt_build.py --model "$MODEL" --data /input0/datasets/csd2/train_ord.jsonl --out "$OUT/ckpt_final.pt" --n-pool 16 --n-mem 1024 --n-code 8192 --n-levels 3 --kmeans-iters 4 --layers last7 --fit-layers all --code-layer -1 --k-bits 16 --seed 42 --tag zt_m1024
fi
mkdir -p results/main
"$PYTHON" run_eval.py --dataset longmemeval --model "$MODEL" --seed 42 --limit 0 --n-mem 1024 --ckpt "$OUT/ckpt_final.pt" --include lam,zero,xmem --lam-grid 0.5 --fps-layers 25-31 --out "results/main/${TAG}_lme_coded.jsonl"
"$PYTHON" run_eval.py --dataset longmemeval --model "$MODEL" --seed 42 --limit 0 --n-mem 1024 --ckpt "$OUT/ckpt_final_realv.pt" --include lam,zero,xmem --lam-grid 0.5 --fps-layers 25-31 --out "results/main/${TAG}_lme_realv.jsonl"
"$PYTHON" run_eval.py --dataset longmemeval --model "$MODEL" --seed 42 --limit 0 --n-mem 1024 --ckpt none --include kvbase,zero --kvbase "sllm:4:509,h2o:0.9:0.1:513,snapkv:32:513,pyramid:8:513,ada:32:513,sllm:4:1020,h2o:0.9:0.1:1024,snapkv:32:1024,pyramid:8:1024,ada:32:1024" --out "results/main/${TAG}_lme_baselines.jsonl"
