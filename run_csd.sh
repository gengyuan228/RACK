set -e
cd "$(dirname "$0")"
PYTHON="${PYTHON:-/usr/bin/python3}"
export CSD2_OUT="${CSD2_OUT:-/input0/datasets/csd2}"
mkdir -p "$CSD2_OUT"
"$PYTHON" datagen/generate.py --split train --n 30000
"$PYTHON" datagen/generate.py --split test --n 3000 --tmin 320
"$PYTHON" build_order.py --in "$CSD2_OUT/test_t320.jsonl" --out "$CSD2_OUT/test_order.jsonl" --limit 100 --max-t 520 --mode dev
"$PYTHON" build_order.py --in "$CSD2_OUT/train.jsonl" --out "$CSD2_OUT/train_ord.jsonl" --min-t 320 --max-t 1300 --mode train
