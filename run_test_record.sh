#!/usr/bin/env bash
# Test the single recording in test_record.hea/.dat and save the report to results/
#   ./run_test_record.sh                          FP32 (default)
#   ./run_test_record.sh --model ecg_fp16.pt      one exported model
#   ./run_test_record.sh --compare                FP32 vs FP16 vs INT8 side by side
#   ./run_test_record.sh --compare --true STTC    ... and check against a known diagnosis
# Any options are passed straight to jetson_infer.py.
# Output: results/test_record_<host>_<date>.txt
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results
report="results/test_record_$(hostname)_$(date +%Y%m%d_%H%M%S).txt"
echo "Single-record test $(date)  on $(hostname)  options: ${*:-none}" | tee "$report"
python3 -u jetson_infer.py "$@" 2>&1 | tee -a "$report"
echo "Saved: $report"
