#!/bin/bash
cd "$(dirname "$0")/.." && mkdir -p results/_parts
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 experiments/shot_noise.py --boost 100 --cases 10:1 --shots 1e12 --methods SI --noise_seed 1 --out _parts/sn_10_1_SI_1e12_100_ns1.json > results/_parts/sn_10_1_SI_1e12_100_ns1.log 2>&1
