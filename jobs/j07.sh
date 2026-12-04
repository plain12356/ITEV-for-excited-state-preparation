#!/bin/bash
export ROOT="$(cd "$(dirname "$0")/.." && pwd)"; mkdir -p "$ROOT/results/_parts"
cd "$ROOT" && export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 && SIDVITE_JSON=results/_parts/vqdc_10_1.json python3 -c "import sys; sys.path.insert(0,'experiments'); import vqd_compare as m; m.main(Ws=(10.0,), seeds=[1])" > results/_parts/vqdc_10_1.log 2>&1
