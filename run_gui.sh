#!/usr/bin/env bash
# Graphical test of test_record: loading -> reconstruction -> diagnosis
#   ./run_gui.sh
#   ./run_gui.sh --compare --missing I, III, aVR
#   ./run_gui.sh --model ecg_fp16.pt --missing II,V1,V2,V5
# Any options are passed straight to ecg_gui.py. The final picture is saved to results/.
set -euo pipefail
cd "$(dirname "$0")"
python3 ecg_gui.py "$@"
