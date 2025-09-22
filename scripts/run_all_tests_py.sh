#!/usr/bin/env bash

set -euo pipefail
set -x

# Verbose test runner for py_tpv (PyTorch/PyTorch Lightning)
# Usage examples:
#   scripts/run_all_tests_py.sh
#   scripts/run_all_tests_py.sh --subject 4 --quick-benchmark
#   scripts/run_all_tests_py.sh --dataset eegbci --subject 1 --max-epochs 15 --batch-size 128

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

# Defaults
SUBJECT=4
DATASET="eegbci"
DATA_DIR=""
L_FREQ=8.0
H_FREQ=30.0
NOTCH=""
QUICK_BENCHMARK=1
FULL_BENCHMARK=0
MAX_EPOCHS=20
BATCH_SIZE=64
ACCELERATOR="auto"
DEVICES=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --subject) SUBJECT="$2"; shift 2;;
    --dataset) DATASET="$2"; shift 2;;
    --data-dir) DATA_DIR="$2"; shift 2;;
    --l-freq) L_FREQ="$2"; shift 2;;
    --h-freq) H_FREQ="$2"; shift 2;;
    --notch) NOTCH="$2"; shift 2;;
    --quick-benchmark) QUICK_BENCHMARK=1; FULL_BENCHMARK=0; shift 1;;
    --full-benchmark) FULL_BENCHMARK=1; QUICK_BENCHMARK=0; shift 1;;
    --max-epochs) MAX_EPOCHS="$2"; shift 2;;
    --batch-size) BATCH_SIZE="$2"; shift 2;;
    --accelerator) ACCELERATOR="$2"; shift 2;;
    --devices) DEVICES="$2"; shift 2;;
    *) echo "Unknown arg: $1"; exit 2;;
  esac
done

timestamp() { date +"%Y%m%d_%H%M%S"; }

LOG_DIR="$ROOT_DIR/logs/py_tpv_$(timestamp)"
mkdir -p "$LOG_DIR"

echo "Python: $(python -V 2>&1)" | tee "$LOG_DIR/env.txt"
echo "Pip: $(pip -V 2>&1)" | tee -a "$LOG_DIR/env.txt"
pip list | tee -a "$LOG_DIR/env.txt"

ds_args=(--dataset "$DATASET")
[[ -n "$DATA_DIR" ]] && ds_args+=(--data-dir "$DATA_DIR")
lf_args=(--l-freq "$L_FREQ" --h-freq "$H_FREQ")
notch_args=()
[[ -n "$NOTCH" ]] && notch_args=(--notch "$NOTCH")

# 1) Train CSP + LDA (sklearn pipeline)
python -m py_tpv.cli "$SUBJECT" train --pipeline csp \
  "${ds_args[@]}" "${lf_args[@]}" "${notch_args[@]}" \
  | tee "$LOG_DIR/train_csp_lda.txt"

# 2) Train DL baseline (Lightning)
dl_args=(--max-epochs "$MAX_EPOCHS" --batch-size "$BATCH_SIZE" --accelerator "$ACCELERATOR")
[[ -n "$DEVICES" ]] && dl_args+=(--devices "$DEVICES")
python -m py_tpv.cli "$SUBJECT" train --pipeline dl \
  "${ds_args[@]}" "${lf_args[@]}" "${notch_args[@]}" "${dl_args[@]}" \
  | tee "$LOG_DIR/train_dl.txt"

# 3) Benchmarks
if [[ "$QUICK_BENCHMARK" -eq 1 ]]; then
  python -m py_tpv.benchmark --subject "$SUBJECT" --quick --output "$LOG_DIR/benchmark_quick.json" \
    "${ds_args[@]}" "${lf_args[@]}" "${notch_args[@]}" \
    | tee "$LOG_DIR/benchmark_quick.txt"
fi

if [[ "$FULL_BENCHMARK" -eq 1 ]]; then
  python -m py_tpv.benchmark --subject "$SUBJECT" --output "$LOG_DIR/benchmark_full.json" \
    "${ds_args[@]}" "${lf_args[@]}" "${notch_args[@]}" \
    | tee "$LOG_DIR/benchmark_full.txt"
fi

echo "py_tpv tests completed. Logs and artifacts in: $LOG_DIR"


