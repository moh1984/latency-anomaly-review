"""Test PR-AUC split by whether the service had an anomaly in the previous 30 minutes (H=5)."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.metrics import average_precision_score as AP
from common import load_panel, anomaly_labels, split_times, RAW_FEATS
import features as FE
WORK_ROOT = os.environ.get("GRAF_WORK_ROOT", os.path.join(os.path.expanduser("~"), "graf_work"))
R = os.path.join(WORK_ROOT, "results"); H = 5
p = load_panel(os.path.join(WORK_ROOT, "data", "panel_12h.npz")); rt = p["X"][:, :, RAW_FEATS.index("prpc_rt")]
a, med, _ = anomaly_labels(rt, 5.0); valid = ~np.isnan(rt) & ~np.isnan(med)
S = split_times(rt.shape[0], H); tt, nn = np.nonzero(valid[S["test"]]); t = S["test"][tt]
recent = FE.roll(a.astype(np.float32), 30, "sum")[t, nn] > 0
y = np.load(f"{R}/y_test_H{H}.npy"); assert len(y) == len(t)
sc = {"GRAF-v2 hybrid": np.load(f"{R}/scores_test_H5_hybrid_v2.npy"), "GRAF-v2 tree": np.load(f"{R}/scores_test_H5_tree_v2.npy"),
      "GRAF-v2 sequence": np.load(f"{R}/scores_test_H5_seq_v2.npy")}
for b in ["B5", "B7", "B10", "B11"]: sc[b] = np.load(f"{R}/scores_test_H5_{b}.npy")
out = {"n_fresh": int((~recent).sum()), "pos_fresh": int(y[~recent].sum()), "n_recurring": int(recent.sum()), "pos_recurring": int(y[recent].sum())}
for k, s in sc.items():
    s = np.nan_to_num(s, nan=np.nanmin(s))
    out[k] = {"fresh": AP(y[~recent], s[~recent]), "recurring": AP(y[recent], s[recent])}
json.dump(out, open(f"{R}/fresh_vs_recurring_H5.json", "w"), indent=1)
print(json.dumps(out, indent=1))
