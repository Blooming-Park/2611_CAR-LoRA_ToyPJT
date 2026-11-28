#!/usr/bin/env bash
# RunPod (A100) preflight: install deps, run the offline smoke test, then the 1/10-data preflight.
set -euo pipefail
cd "$(dirname "$0")/.."
pip install -q -r requirements.txt
python tests/smoke_test.py > results_smoke.log 2>&1 && echo "[ok] smoke test" || { tail -40 results_smoke.log; exit 1; }
python scripts/run.py --config configs/preflight.yaml 2>&1 | tee results/preflight_console.log
echo "Report: results/preflight/report.md"
