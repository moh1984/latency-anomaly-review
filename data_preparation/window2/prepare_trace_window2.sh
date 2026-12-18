#!/bin/bash
# Second 12-hour window (minutes 720-1439). Same outputs and file naming as the first delivery
# (rt_<idx>.parquet, ms_<idx>.parquet, msnodes_<idx>.parquet, node_<idx>.parquet, cg_<idx>.parquet).
# Works with your corrected fetch.py; if you use your run_full.py / fast_aggregate.py, just set these index ranges.
set -e
mkdir -p agg raw
python3 fetch.py rt   240 479 agg raw     # MCRRTUpdate_240..479
python3 fetch.py ms   24  47  agg raw     # MSMetricsUpdate_24..47
python3 fetch.py node 1   1   agg raw     # NodeMetricsUpdate_1 (minutes 720-1439)
for i in 240 300 360 420; do python3 fetch.py cg $i $i agg raw; done   # CallGraph samples
echo "Done. Zip and upload the ./agg folder (same as last time)."
