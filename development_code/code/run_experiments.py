"""Run all related-work baselines and the proposed method; write results to JSON/CSV.

python -I run_experiments.py <panel.npz> <out_dir> [--H 5] [--methods all] [--k 5]
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import IsolationForest, RandomForestClassifier, HistGradientBoostingRegressor
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler

from common import (load_panel, anomaly_labels, future_target, split_times, evaluate, find_onsets, RAW_FEATS)
import features as FE

p = argparse.ArgumentParser()
p.add_argument("panel"); p.add_argument("out")
p.add_argument("--H", type=int, default=5)
p.add_argument("--k", type=float, default=5.0)
p.add_argument("--methods", default="all")
p.add_argument("--epochs", type=int, default=5)
p.add_argument("--deep_train", type=int, default=150_000)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)
rng = np.random.default_rng(args.seed)

panel = load_panel(args.panel)
X = panel["X"]; T, N, F = X.shape
rt = X[:, :, RAW_FEATS.index("prpc_rt")]
a, med, sigma = anomaly_labels(rt, k=args.k)
y_all = future_target(a, args.H)
valid = ~np.isnan(rt) & ~np.isnan(med)
S = split_times(T, args.H)
idx = {}
for name, times in S.items():
    tt, nn_ = np.nonzero(valid[times]); idx[name] = (times[tt], nn_)
ys = {k: y_all[v[0], v[1]].astype(np.int8) for k, v in idx.items()}
print(f"panel T={T} N={N}; anomaly rate per minute={a[valid].mean():.4f}; "
      + "; ".join(f"{k}: n={len(v[0])} pos={ys[k].mean():.4f}" for k, v in idx.items()), flush=True)
test_start = S["test"][0]
onsets = [o for o in find_onsets(a, S["test"]) if o[0] - args.H >= test_start]
onset_info = dict(t=idx["test"][0], n=idx["test"][1], onsets=onsets, H=args.H)

Z = FE.robust_z(X)
methods = args.methods.split(",") if args.methods != "all" else None
want = lambda m: methods is None or m in methods
results = {}
res_path = os.path.join(args.out, f"results_H{args.H}.json")
if os.path.exists(res_path):
    results = json.load(open(res_path))


def record(name, s_val, s_test, t0, extra=None):
    r = evaluate(ys["val"], np.asarray(s_val, float), ys["test"], np.asarray(s_test, float), onset_info)
    r["train_time_s"] = round(time.time() - t0, 1)
    if extra: r.update(extra)
    results[name] = r
    json.dump(results, open(res_path, "w"), indent=1)
    np.save(os.path.join(args.out, f"scores_test_H{args.H}_{name.split(' ')[0]}.npy"), np.asarray(s_test, np.float32))
    print(f"  {name}: " + ", ".join(f"{k}={v:.4f}" for k, v in r.items() if isinstance(v, float)), flush=True)


def take(arr, split):
    t, n = idx[split]; return arr[t, n]


def subsample(split, n_max, y=None, pos_keep_all=True):
    t, n = idx[split]
    if len(t) <= n_max: return np.arange(len(t))
    if y is not None and pos_keep_all:
        pos = np.nonzero(y)[0]; neg = np.nonzero(y == 0)[0]
        neg = rng.choice(neg, max(n_max - len(pos), 0), replace=False)
        return np.sort(np.concatenate([pos, neg]))
    return np.sort(rng.choice(len(t), n_max, replace=False))


rt_j = RAW_FEATS.index("prpc_rt")
# ---------------- B1: reactive 3-sigma rule (MicroHECL traffic detector / classic SRE alerting) ----------
if want("B1"):
    t0 = time.time(); cz = FE.classic_z(rt)
    record("B1 Reactive 3-sigma", take(cz, "val"), take(cz, "test"), t0)

# ---------------- B2: Isolation Forest (Ren et al., 2018, Alibaba cluster trace) ------------------------
if want("B2"):
    t0 = time.time(); Xs, _ = FE.snapshot_feats(Z)
    sub = subsample("train", 200_000)
    m = IsolationForest(n_estimators=200, random_state=0, n_jobs=2).fit(take(Xs, "train")[sub])
    record("B2 Isolation Forest", -m.score_samples(take(Xs, "val")), -m.score_samples(take(Xs, "test")), t0)

# ---------------- B3: OC-SVM with MicroHECL features (Liu et al., ICSE-SEIP'21, Alibaba) ---------------
if want("B3"):
    t0 = time.time(); Xm, _ = FE.microhecl_feats(rt)
    tr = take(Xm, "train"); normal = np.nonzero(take(a, "train") == 0)[0]
    sub = rng.choice(normal, min(20_000, len(normal)), replace=False)
    sc = StandardScaler().fit(tr[sub])
    m = OneClassSVM(nu=0.05, gamma="scale").fit(np.clip(sc.transform(tr[sub]), -10, 10))
    f = lambda A: -m.decision_function(np.clip(sc.transform(A), -10, 10))
    record("B3 OC-SVM (MicroHECL)", f(take(Xm, "val")), f(take(Xm, "test")), t0)

# ---------------- B4: Random Forest on performance metrics (Du et al., 2018) ---------------------------
if want("B4"):
    t0 = time.time(); Xs, _ = FE.snapshot_feats(Z)
    sub = subsample("train", 300_000)
    m = RandomForestClassifier(n_estimators=200, min_samples_leaf=5, n_jobs=2, random_state=0,
                               class_weight="balanced_subsample").fit(take(Xs, "train")[sub], ys["train"][sub])
    record("B4 Random Forest", m.predict_proba(take(Xs, "val"))[:, 1], m.predict_proba(take(Xs, "test"))[:, 1], t0)

# ---------------- B5: XGBoost + data balancing + tuning (Barata et al., 2025) -------------------------
if want("B5"):
    t0 = time.time(); Xl, _ = FE.lag_feats(Z, 5)
    ytr = ys["train"]; pos = np.nonzero(ytr)[0]; neg = np.nonzero(ytr == 0)[0]
    neg = rng.choice(neg, min(len(neg), 3 * len(pos)), replace=False)     # random under-sampling to 1:3
    sub = np.sort(np.concatenate([pos, neg]))
    Xtr, Xva = take(Xl, "train")[sub], take(Xl, "val")
    best, best_ap = None, -1
    from sklearn.metrics import average_precision_score
    for md in (4, 6, 8):
        for lr in (0.05, 0.1):
            m = xgb.XGBClassifier(n_estimators=300, max_depth=md, learning_rate=lr, subsample=0.8,
                                  colsample_bytree=0.8, n_jobs=2, tree_method="hist", random_state=args.seed)
            m.fit(Xtr, ytr[sub]); ap = average_precision_score(ys["val"], m.predict_proba(Xva)[:, 1])
            if ap > best_ap: best, best_ap = m, ap
    record("B5 XGBoost-balanced", best.predict_proba(Xva)[:, 1], best.predict_proba(take(Xl, "test"))[:, 1], t0)

# ---------------- B6: GBR forecast-then-detect (Mehran et al., 2024, Alibaba) --------------------------
if want("B6"):
    t0 = time.time(); Xg, _ = FE.gbr_feats(rt, X[:, :, RAW_FEATS.index("prpc_mcr")], med)
    # regression target: largest future RT excess (in robust sigmas) over the horizon
    exc = np.nan_to_num(np.clip((rt - med) / sigma, -10, 50), nan=0.0)
    fut = np.full_like(exc, -10.0)
    for h in range(1, args.H + 1): fut[:T - h] = np.maximum(fut[:T - h], exc[h:])
    sub = subsample("train", 400_000)
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.1, random_state=0)
    m.fit(take(Xg, "train")[sub], take(fut, "train")[sub])
    record("B6 GBR forecast", m.predict(take(Xg, "val")), m.predict(take(Xg, "test")), t0)

# ---------------- deep baselines --------------------------------------------------------------------
deep = [m for m in ("B7", "B8", "B9", "B10", "B11") if want(m)]
if deep:
    import models_deep as MD
    MD.SEED = args.seed; import torch; torch.manual_seed(args.seed)
    src = MD.WindowSource(Z, W=30)
    t_tr, n_tr = idx["train"]
    sub = subsample("train", args.deep_train, ys["train"])
    sub_rand = subsample("train", args.deep_train)
    tr = (t_tr[sub_rand], n_tr[sub_rand])
    # windows without any anomaly in them for the reconstruction-based (unsupervised) models
    acnt = FE.roll(a.astype(np.float32), 30, "sum")
    clean = np.nonzero((take(acnt, "train") == 0) & (ys["train"] == 0))[0]
    clean = rng.choice(clean, min(args.deep_train, len(clean)), replace=False)
    tr_norm = (t_tr[clean], n_tr[clean])
    va, te = idx["val"], idx["test"]
    if want("B7"):
        print("B7 LSTM forecaster", flush=True); t0 = time.time()
        sv, st = MD.run_lstm_forecast(src, rt_j, args.H, tr, va, te, args.epochs)
        record("B7 LSTM forecaster (Telemanom-style)", sv, st, t0)
    if want("B8"):
        print("B8 LSTM-AE", flush=True); t0 = time.time()
        sv, st = MD.run_lstm_ae(src, tr_norm, va, te, args.epochs)
        record("B8 LSTM-AE", sv, st, t0)
    if want("B9"):
        print("B9 USAD", flush=True); t0 = time.time()
        sv, st = MD.run_usad(src, tr_norm, va, te, args.epochs)
        record("B9 USAD", sv, st, t0)
    if want("B10"):
        print("B10 Seer", flush=True); t0 = time.time()
        sv, st = MD.run_seer(src, (t_tr[sub], n_tr[sub]), ys["train"][sub], va, te, args.epochs)
        record("B10 Seer (CNN+LSTM)", sv, st, t0)
    if want("B11"):
        print("B11 Sinan", flush=True); t0 = time.time()
        Ltr, Lva, Lte = MD.run_sinan_cnn(src, rt_j, args.H, tr, [(t_tr[sub], n_tr[sub]), va, te], args.epochs)
        Xs, _ = FE.snapshot_feats(Z)
        Ftr = np.hstack([Ltr, Xs[t_tr[sub], n_tr[sub]]]); Fva = np.hstack([Lva, take(Xs, "val")]); Fte = np.hstack([Lte, take(Xs, "test")])
        m = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, n_jobs=2, tree_method="hist",
                              random_state=args.seed).fit(Ftr, ys["train"][sub])
        record("B11 Sinan (CNN+BT)", m.predict_proba(Fva)[:, 1], m.predict_proba(Fte)[:, 1], t0)


# ---------------- Proposed: GRAF and ablations -----------------------------------------------------
def run_graf(name, **flags):
    t0 = time.time()
    Fx, names = FE.proposed_feats(panel, Z, a, med, sigma, **flags)
    Xtr, Xva, Xte = take(Fx, "train"), take(Fx, "val"), take(Fx, "test")
    pos_rate = ys["train"].mean()
    params = dict(objective="binary", learning_rate=0.03, num_leaves=63, min_child_samples=100,
                  feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                  scale_pos_weight=min((1 - pos_rate) / pos_rate, 20) ** 0.5, num_threads=2, verbose=-1, seed=0)
    dtr = lgb.Dataset(Xtr, ys["train"], feature_name=names); dva = lgb.Dataset(Xva, ys["val"], reference=dtr)
    m = lgb.train(params, dtr, num_boost_round=2000, valid_sets=[dva], feval=None,
                  callbacks=[lgb.early_stopping(100, verbose=False)], **{})
    sv, st = m.predict(Xva, num_iteration=m.best_iteration), m.predict(Xte, num_iteration=m.best_iteration)
    record(name, sv, st, t0, {"n_features": len(names), "best_iter": int(m.best_iteration)})
    if flags == {}:
        imp = pd.Series(m.feature_importance("gain"), index=names).sort_values(ascending=False)
        imp.to_csv(os.path.join(args.out, f"importance_H{args.H}.csv"))
    return m


if want("GRAF"):
    print("GRAF (proposed)", flush=True); run_graf("GRAF (proposed)")
if want("ABL"):
    run_graf("GRAF w/o call-graph features", use_graph=False)
    run_graf("GRAF w/o multi-scale features", use_multiscale=False)
    run_graf("GRAF w/o anomaly-history features", use_history=False)
    run_graf("GRAF w/o host-interference features", use_host=False)
    run_graf("GRAF w/o robust normalisation", use_robust=False)

pd.DataFrame(results).T.to_csv(os.path.join(args.out, f"results_H{args.H}.csv"))
print("done", flush=True)
