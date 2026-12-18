#!/bin/bash
# Option B: download + aggregate on your machine, upload only the compact parquet folder (~3 GB for 12 h).
# Needs: bash, curl, python3 with pandas + pyarrow (pip install pandas pyarrow). Disk: ~1 GB scratch.
# Usage: bash prepare_trace.sh [hours]   (default 12)  -> creates ./agg (upload this folder, e.g. zipped)
set -e
H=${1:-12}; MIN=$((H*60))
mkdir -p agg raw
python3 fetch.py rt   0 $((MIN/3 - 1))  agg raw      # MCRRTUpdate
python3 fetch.py ms   0 $((MIN/30 - 1)) agg raw      # MSMetricsUpdate
python3 fetch.py node 0 0               agg raw      # NodeMetricsUpdate (covers 12 h)
for i in 0 60 120 180; do [ $i -lt $((MIN/3)) ] && python3 fetch.py cg $i $i agg raw; done   # CallGraph samples
echo "Done. Zip and upload the ./agg folder."
