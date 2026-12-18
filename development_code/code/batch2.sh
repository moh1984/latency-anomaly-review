#!/bin/bash
# seeds for stochastic baselines at H=5, then horizon sweep
WORK_ROOT="${GRAF_WORK_ROOT:-$HOME/graf_work}"
cd "$(dirname "$(realpath "$0")")"
P="$WORK_ROOT/data/panel_12h.npz"
for s in 1 2; do python3 -I run_experiments.py "$P" "$WORK_ROOT/results/seed$s" --H 5 --seed $s --methods B5,B7,B10,B11; done
for h in 1 10; do
  python3 -I run_experiments.py "$P" "$WORK_ROOT/results/H$h" --H $h --methods B1,B2,B3,B4,B5,B6,B7,B8,B9,B10,B11
  python3 -I graf_v2.py "$P" "$WORK_ROOT/results/H$h" --H $h --seeds 1
done
echo ALLDONE
