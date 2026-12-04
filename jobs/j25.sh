#!/bin/bash
export ROOT="$(cd "$(dirname "$0")/.." && pwd)"; mkdir -p "$ROOT/results/_parts"
cd "$ROOT" && export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 && python3 experiments/shot_noise.py --boost 100 --cases 10:1 --shots 1e12 --methods FOLD --out _parts/sn_10_1_FOLD_1e12_100.json > results/_parts/sn_10_1_FOLD_1e12_100.log 2>&1
