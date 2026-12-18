"""Compare recompute_from_predictions.py output with the shipped compare_*.json files (all shared fields)."""
import json, os, sys

import sys
P = sys.argv[1] if len(sys.argv) > 1 else "predictions"; R = sys.argv[2] if len(sys.argv) > 2 else "verification/recomputed"
CASES = {"w2_H1": "H1/compare_w2_H1.json", "w2_H5": "H5/compare_w2_H5.json", "w2_H10": "H10/compare_w2_H10.json",
         "w1test_H1": "H1/compare_w1test_H1.json", "w1test_H5": "H5/compare_w1test_H5.json",
         "w1test_H10": "H10/compare_w1test_H10.json", "w2_H5_S1": "H5/compare_w2_H5_S1.json",
         "w2_H5_S2": "H5/compare_w2_H5_S2.json", "w2_H5_S3": "H5/compare_w2_H5_S3.json"}


def flat(o, pre=""):
    if isinstance(o, dict):
        for k, v in o.items(): yield from flat(v, f"{pre}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o): yield from flat(v, f"{pre}[{i}]")
    else:
        yield pre, o


rows = []
for case, ref in CASES.items():
    f = f"{R}/{case}.json"
    if not os.path.exists(f) or os.path.getsize(f) == 0:
        rows.append((case, "pending", "", "")); continue
    new = dict(flat(json.load(open(f)))); old = dict(flat(json.load(open(f"{P}/{ref}"))))
    n = 0; mx = 0.0; bad = []
    for k, v in new.items():
        assert k in old, (case, k)
        if isinstance(v, str):
            if v != old[k]: bad.append(k)
        else:
            d = abs(float(v) - float(old[k])); mx = max(mx, d); n += 1
    rows.append((case, n, mx, bad))
for r in rows: print(f"{r[0]:<12} fields={r[1]!s:<6} max|diff|={r[2]!s:<24} string mismatches={r[3]}")
