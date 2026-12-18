"""Service-level bootstrap: 95% CI of test PR-AUC per method and of the paired difference vs the proposed method.
python -I bootstrap_ci.py <results_dir> <H> [reps]"""
import sys, os, glob, json
import numpy as np
from sklearn.metrics import average_precision_score as AP

d, H = sys.argv[1], int(sys.argv[2]); reps = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
y = np.load(f"{d}/y_test_H{H}.npy"); n = np.load(f"{d}/n_test_H{H}.npy")
scores = {}
for f in sorted(glob.glob(f"{d}/scores_test_H{H}_B*.npy")):
    scores[os.path.basename(f).split("_")[-1][:-4]] = np.load(f)
scores["GRAF-v2"] = np.load(f"{d}/scores_test_H{H}_hybrid_v2.npy")
ref = "GRAF-v2"
rng = np.random.default_rng(0)
services = np.unique(n); rows = {s: np.nonzero(n == s)[0] for s in services}
boot = {k: [] for k in scores}; diff = {k: [] for k in scores if k != ref}
for _ in range(reps):
    pick = rng.choice(services, len(services), replace=True)
    ii = np.concatenate([rows[s] for s in pick])
    if y[ii].sum() == 0: continue
    vals = {k: AP(y[ii], np.nan_to_num(s[ii], nan=np.nanmin(s))) for k, s in scores.items()}
    for k in scores: boot[k].append(vals[k])
    for k in diff: diff[k].append(vals[ref] - vals[k])
out = {}
for k in scores:
    out[k] = dict(PR_AUC=AP(y, np.nan_to_num(scores[k], nan=np.nanmin(scores[k]))),
                  CI95=[float(np.percentile(boot[k], 2.5)), float(np.percentile(boot[k], 97.5))])
    if k in diff:
        dd = np.array(diff[k])
        out[k]["diff_vs_GRAF"] = float(dd.mean()); out[k]["diff_CI95"] = [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))]
        out[k]["share_GRAF_better"] = float((dd > 0).mean())
json.dump(out, open(f"{d}/bootstrap_H{H}.json", "w"), indent=1)
for k, v in out.items():
    print(k, {a: (round(b, 4) if isinstance(b, float) else [round(x, 4) for x in b]) for a, b in v.items()})
