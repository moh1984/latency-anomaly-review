#!/bin/bash
# Recompute the nine shared comparison files from the prediction arrays and compare them with the shipped ones.
# Run from the package root after extracting the three prediction archives into ./predictions
set -e
cd predictions; mkdir -p ../verification/recomputed
r(){ python recompute_from_predictions.py $1 --split $2 ${3:+--exclude $3} > ../verification/recomputed/$4.json; echo "done $4"; }
r H1 w2 "" w2_H1; r H5 w2 "" w2_H5; r H10 w2 "" w2_H10
r H1 test "" w1test_H1; r H5 test "" w1test_H5; r H10 test "" w1test_H10
r H5 w2 1080-1199 w2_H5_S1; r H5 w2 1320-1389 w2_H5_S2; r H5 w2 1080-1199,1320-1389 w2_H5_S3
cd ..; python verification/compare_recompute.py predictions verification/recomputed
