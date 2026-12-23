#!/usr/bin/env bash
# Run the quantisation benchmark and save everything to results/
#   ./run_benchmark.sh                  full test set, all 4 models
#   ./run_benchmark.sh --limit 50       quick check
#   ./run_benchmark.sh --models FP16,INT8
# Any options are passed straight to quant_benchmark.py.
# Output (results/):
#   benchmark_<host>_<date>.txt   the full printed report (tables, times, sizes)
#   benchmark_<host>_<date>.csv   the numbers (one row per model and damage level)
set -euo pipefail
cd "$(dirname "$0")"                       # run from the folder this script is in
mkdir -p results
stamp="$(hostname)_$(date +%Y%m%d_%H%M%S)"
report="results/benchmark_${stamp}.txt"

{
  echo "Benchmark started $(date)  on $(hostname)  options: ${*:-none}"
  python3 -c "import torch; print('torch', torch.__version__, '| GPU available:', torch.cuda.is_available())"
  echo
} | tee "$report"

# -u = unbuffered, so progress lines appear immediately; tee shows AND saves
python3 -u quant_benchmark.py "$@" 2>&1 | tee -a "$report"

name="$(python3 -c "import platform; print('jetson' if platform.machine() in ('aarch64','arm64') else 'pc')")"
if [ -f "quantisation_results_${name}.csv" ]; then
  cp "quantisation_results_${name}.csv" "results/benchmark_${stamp}.csv"
fi
echo "Finished $(date)" | tee -a "$report"
echo "Saved: $report  and  results/benchmark_${stamp}.csv"
