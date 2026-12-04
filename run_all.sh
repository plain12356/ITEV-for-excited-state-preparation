#!/bin/bash
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -p rerun_logs
for i in 0 1 2 3 4 5 6; do python3 rerun_worker.py rerun_tasks/w$i.json > rerun_logs/w$i.log 2>&1 & done
wait
echo ALL DONE
