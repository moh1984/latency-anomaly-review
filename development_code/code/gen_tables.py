"""Collects result files into report tables (JSON consumed by the Word log builder)."""
import json, os, glob
import numpy as np

WORK_ROOT = os.environ.get("GRAF_WORK_ROOT", os.path.join(os.path.expanduser("~"), "graf_work"))
R = os.path.join(WORK_ROOT, "results")
f3 = lambda x: f"{x:.3f}"
NAMES = {"B1": "Reactive 3-sigma", "B2": "Isolation Forest", "B3": "OC-SVM (MicroHECL)", "B4": "Random Forest",
         "B5": "XGBoost-balanced", "B6": "GBR forecast", "B7": "LSTM forecaster", "B8": "LSTM-AE", "B9": "USAD",
         "B10": "Seer (CNN+LSTM)", "B11": "Sinan (CNN+BT)"}
SOURCE = {"B1": "SRE practice / MicroHECL", "B2": "Ren et al. 2018", "B3": "Liu et al. 2021", "B4": "Du et al. 2018",
          "B5": "Barata et al. 2025", "B6": "Mehran et al. 2024", "B7": "Hundman et al. 2018", "B8": "Malhotra et al. 2016",
          "B9": "Audibert et al. 2020", "B10": "Gan et al. 2019", "B11": "Zhang et al. 2021"}
METRICS = ["PR_AUC", "ROC_AUC", "Precision", "Recall", "F1", "Onset_Recall", "Mean_Lead_min"]


def base_runs(H):
    """All runs per baseline ID: main run plus seed runs (H=5 only)."""
    dirs = [R] if H == 5 else [f"{R}/H{H}"]
    if H == 5: dirs += [f"{R}/seed1", f"{R}/seed2"]
    runs = {}
    for d in dirs:
        p = f"{d}/results_H{H}.json"
        if not os.path.exists(p): continue
        for name, r in json.load(open(p)).items():
            bid = name.split(" ")[0]
            if bid.startswith("B"): runs.setdefault(bid, []).append(r)
    return runs


def fmt(rs, k):
    v = [r[k] for r in rs]
    if k == "Mean_Lead_min": return f"{np.mean(v):.1f}"
    return f"{np.mean(v):.3f}" + (f" ± {np.std(v):.3f}" if len(v) > 1 else "")


out = {}
for H in (5, 1, 10):
    runs = base_runs(H)
    if not runs: continue
    rows = []
    for bid in sorted(runs, key=lambda b: int(b[1:])):
        rs = runs[bid]
        rows.append([bid, NAMES[bid], SOURCE[bid]] + [fmt(rs, k) for k in METRICS] + [str(len(rs))])
    out[f"baselines_H{H}"] = rows
    vp = f"{R}/graf_v2_H{H}.json" if H == 5 else f"{R}/H{H}/graf_v2_H{H}.json"
    if os.path.exists(vp):
        v2 = json.load(open(vp))
        out[f"v2_H{H}"] = {k: v for k, v in v2["results"].items()}
        out[f"v2_sel_H{H}"] = [[s["step"], s["norm"], s["groups"].replace("+", ", "), f3(s["val_PR_AUC"])] for s in v2["selection"]]

# GRAF v1 (pre-registered) and its ablation, H=5
v1 = json.load(open(f"{R}/results_H5.json"))
out["v1_ablation"] = [[k] + [f3(v[m]) for m in ["PR_AUC", "ROC_AUC", "F1", "Onset_Recall"]] for k, v in v1.items() if k.startswith("GRAF")]
# bootstrap
bp = f"{R}/bootstrap_H5.json"
if os.path.exists(bp):
    b = json.load(open(bp)); out["bootstrap_H5"] = b
fr = f"{R}/fresh_vs_recurring_H5.json"
if os.path.exists(fr): out["fresh_H5"] = json.load(open(fr))
# dataset facts
os.makedirs(os.path.join(WORK_ROOT, "report"), exist_ok=True)
json.dump(out, open(os.path.join(WORK_ROOT, "report", "results_data.json"), "w"), indent=1)
print(json.dumps({k: (len(v) if isinstance(v, list) else list(v)[:3]) for k, v in out.items()}))
