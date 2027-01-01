set -e
cd "$(dirname "$0")"
PYTHON="${PYTHON:-/usr/bin/python3}"
MODEL="${1:-qwen2.5-7b}"
TAG="${2:-$MODEL}"
case "$MODEL" in
  qwen2.5-7b) FPS="21-27"; B=512 ;;
  llama-3.1-8b) FPS="25-31"; B=517 ;;
  qwen2.5-3b) FPS="29-35"; B=521 ;;
  mistral-7b) FPS="25-31"; B=517 ;;
  *) echo "unknown model: $MODEL"; exit 1 ;;
esac
OUT="runs/$TAG/zt_m1024"
mkdir -p "$OUT" results/main
"$PYTHON" zt_build.py --model "$MODEL" --data /input0/datasets/csd2/train_ord.jsonl --out "$OUT/ckpt_final.pt" --n-pool 16 --n-mem 1024 --n-code 8192 --n-levels 3 --kmeans-iters 4 --layers last7 --fit-layers all --code-layer -1 --k-bits 16 --seed 42 --tag zt_m1024
"$PYTHON" run_eval.py --dataset csd2_order_test --model "$MODEL" --seed 42 --limit 100 --n-mem 1024 --ckpt "$OUT/ckpt_final.pt" --include lam,zero,xmem --lam-grid 0.5 --fps-layers "$FPS" --out "results/main/${TAG}_coded.jsonl"
"$PYTHON" run_eval.py --dataset csd2_order_test --model "$MODEL" --seed 42 --limit 100 --n-mem 1024 --ckpt "$OUT/ckpt_final_realv.pt" --include lam,zero,xmem --lam-grid 0.5 --fps-layers "$FPS" --out "results/main/${TAG}_realv.jsonl"
"$PYTHON" run_eval.py --dataset csd2_order_test --model "$MODEL" --seed 42 --limit 100 --n-mem 1024 --ckpt none --include kvbase,zero --kvbase "sllm:4:$((B-4)),h2o:0.9:0.1:$B,snapkv:32:$B,pyramid:8:$B,ada:32:$B" --out "results/main/${TAG}_baselines.jsonl"
