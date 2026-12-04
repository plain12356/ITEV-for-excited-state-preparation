#!/bin/bash
# Queue for the targeting study (delta sweep, multi-start, second model).
cd "$(dirname "$0")/.."
python3 experiments/excited_targets.py --model heis --L 12 --W 6 8 10 --seeds 4 --fracs 0.1 0.25 0.75 0.9 --ranks 0 --methods SI --out targets_heis_sweep
python3 experiments/excited_targets.py --model heis --L 12 --W 6 8 10 --seeds 6 --abs0 --ranks 1 2 --methods SI --out targets_heis_multistart
python3 experiments/excited_targets.py --model rfim --L 10 --W 6 10 --seeds 6 --fracs 0.5 --ranks 0 --methods SI FOLD --out targets_rfim
