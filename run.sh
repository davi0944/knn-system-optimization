#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out="runs/$(date +%Y%m%d_%H%M%S)"
python verify.py
python benchmark.py --out "$out" "$@"
python report.py --results "$out"
