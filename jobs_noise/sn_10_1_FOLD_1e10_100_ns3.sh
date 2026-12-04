#!/bin/bash
cd "$(dirname "$0")/.." && mkdir -p results/_parts
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 experiments/shot_noise.py --boost 100 --cases 10:1 --shots 1e10 --methods FOLD --noise_seed 3 --out _parts/sn_10_1_FOLD_1e10_100_ns3.json > results/_parts/sn_10_1_FOLD_1e10_100_ns3.log 2>&1
