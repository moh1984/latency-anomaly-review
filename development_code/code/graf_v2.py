"""GRAF v2: every design decision made on the validation window only; the test window is scored once.

Steps
 1. Feature groups (core / multi-scale / history / host / graph) under two normalisations (robust MAD-z, classic z).
 2. LightGBM with early stopping on an inner hold-out (last 20% of the training window).
 3. Normalisation and feature groups chosen by backward elimination on validation PR-AUC.
 4. Hybrid: blend with a Seer-style CNN-LSTM sequence classifier fed with the same normalised series plus the
    anomaly-history channels; blend weight chosen on validation PR-AUC.
 5. Final test evaluation once; bootstrap CIs over services for every method's saved test scores.

python -I graf_v2.py <panel.npz> <results_dir> [--H 5]
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, lightgbm as lgb, torch
from sklearn.metrics import average_precision_score as AP
from common import load_panel, anomaly_labels, future_target, split_times, evaluate, find_onsets, RAW_FEATS
import features as FE
import models_deep as MD

pa = argparse.ArgumentParser(); pa.add_argument("panel"); pa.add_argument("out"); pa.add_argument("--H", type=int, default=5)
pa.add_argument("--seeds", type=int, default=3); pa.add_argument("--k", type=float, default=5.0)
args = pa.parse_args()
H = args.H; log = []
def say(*m):
    s = " ".join(str(x) for x in m); print(s, flush=True); log.append(s)

panel = load_panel(args.panel); X = panel["X"]; T, N, _ = X.shape
rt = X[:, :, RAW_FEATS.index("prpc_rt")]
a, med, sigma = anomaly_labels(rt, k=args.k)
y_all = future_target(a, H); valid = ~np.isnan(rt) & ~np.isnan(med)
S = split_times(T, H)
tr_times = S["train"]; cut = tr_times[0] + int(0.8 * len(tr_times))
S["fit"] = tr_times[tr_times < cut - H]; S["inner"] = tr_times[tr_times >= cut]
idx = {}
for k, times in S.items():
    tt, nn = np.nonzero(valid[times]); idx[k] = (times[tt], nn)
ys = {k: y_all[v[0], v[1]].astype(np.int8) for k, v in idx.items()}
onsets = [o for o in find_onsets(a, S["test"]) if o[0] - H >= S["test"][0]]
onset_info = dict(t=idx["test"][0], n=idx["test"][1], onsets=onsets, H=H)
take = lambda arr, s: arr[idx[s][0], idx[s][1]]

# ---------------------------------------------------------------- 1. features
def group_of(n):
    if n.startswith(("down_", "up_")): return "graph"
    if n in ("z_node_cpu", "z_node_mem", "z_mem_max", "node_cpu_raw", "cpu_raw", "node_cpu_mean10"): return "host"
    if n.startswith(("anom_", "min_since", "near_cnt")): return "history"
    if any(t in n for t in ("_mean", "_max", "_std", "_slope", "_ewm_gap", "corr_")): return "multiscale"
    return "core"

Zr = FE.robust_z(X)
Fsets = {}
for norm in ("robust", "classic"):
    t0 = time.time()
    F, names = FE.proposed_feats(panel, Zr, a, med, sigma, use_robust=(norm == "robust"))
    Fsets[norm] = ({s: take(F, s) for s in idx}, np.array(names))
    del F
    say(f"features[{norm}]: {len(names)} in {time.time()-t0:.0f}s")
GROUPS = ["core", "multiscale", "history", "host", "graph"]

PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_child_samples=300, feature_fraction=0.5,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, num_threads=2, verbose=-1)

def fit_lgb(norm, groups, seed=0):
    D, names = Fsets[norm]
    cols = np.array([group_of(n) in groups for n in names])
    pos = ys["fit"].mean()
    p = dict(PARAMS, seed=seed, scale_pos_weight=min((1 - pos) / pos, 20) ** 0.5)
    dfit = lgb.Dataset(D["fit"][:, cols], ys["fit"]); din = lgb.Dataset(D["inner"][:, cols], ys["inner"], reference=dfit)
    m = lgb.train(p, dfit, 3000, valid_sets=[din], feval=lambda pr, d: ("ap", AP(d.get_label(), pr), True),
                  callbacks=[lgb.early_stopping(150, verbose=False)])
    sc = {s: m.predict(D[s][:, cols], num_iteration=m.best_iteration) for s in ("val", "test")}
    return sc, m, names[cols]

# ---------------------------------------------------------------- 2-3. selection on validation
results_sel = []
best = None
for norm in ("robust", "classic"):
    sc, _, _ = fit_lgb(norm, GROUPS); v = AP(ys["val"], sc["val"])
    results_sel.append(dict(step="all groups", norm=norm, groups="+".join(GROUPS), val_PR_AUC=v)); say(f"[{norm}] all groups: val AP={v:.4f}")
    if best is None or v > best[0]: best = (v, norm, list(GROUPS))
v_best, norm, groups = best
improved = True
while improved and len(groups) > 1:
    improved = False; cand = []
    for g in [g for g in groups if g not in ("core", "history")] + (["core"] if len(groups) > 2 else []):
        gs = [x for x in groups if x != g]
        sc, _, _ = fit_lgb(norm, gs); v = AP(ys["val"], sc["val"])
        results_sel.append(dict(step=f"drop {g}", norm=norm, groups="+".join(gs), val_PR_AUC=v)); say(f"[{norm}] drop {g}: val AP={v:.4f}")
        cand.append((v, gs))
    vb, gb = max(cand)
    if vb > v_best + 0.002:            # require a real improvement on validation
        v_best, groups, improved = vb, gb, True
say(f"selected on validation: norm={norm}, groups={groups}, val AP={v_best:.4f}")

# ---------------------------------------------------------------- 4. sequence branch + blend
def seq_branch(seed):
    torch.manual_seed(seed)
    extra = np.stack([a.astype(np.float32) * 5, np.clip(np.nan_to_num((rt - med) / sigma), -10, 30),
                      FE.roll(a.astype(np.float32), 10, "sum")], -1)
    Zin = np.concatenate([Zr if norm == "robust" else np.nan_to_num(np.stack([FE.classic_z(X[:, :, j]) for j in range(X.shape[2])], -1)), extra], -1)
    src = MD.WindowSource(Zin, W=30)
    rng = np.random.default_rng(seed); t_f, n_f = idx["fit"]; yf = ys["fit"]
    pos = np.nonzero(yf)[0]; neg = rng.choice(np.nonzero(yf == 0)[0], 150_000 - len(pos), replace=False)
    sub = np.sort(np.concatenate([pos, neg]))
    m = MD.Seer(Zin.shape[2]); yt = torch.from_numpy(yf[sub].astype(np.float32))
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(min((1 - yf[sub].mean()) / yf[sub].mean(), 50)))
    opt = torch.optim.Adam(m.parameters(), lr=2e-3); best_s, best_v = None, -1
    for ep in range(8):
        m.train(); order = rng.permutation(len(sub))
        for i in range(0, len(order), 1024):
            b = order[i:i + 1024]; x = src.get(t_f[sub[b]], n_f[sub[b]])
            loss = lossf(m(x), yt[b]); opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        si = MD._score(m, src, *idx["inner"]); v = AP(ys["inner"], si)          # epoch chosen on inner hold-out
        if v > best_v:
            best_v = v; best_s = {s: MD._score(m, src, *idx[s]) for s in ("val", "test")}
    return best_s

def logit(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
def zs(x, ref): return (x - ref.mean()) / (ref.std() + 1e-9)

final_rows, seed_scores = [], []
for seed in range(args.seeds):
    t0 = time.time()
    sc, m, used = fit_lgb(norm, groups, seed)
    sq = seq_branch(seed)
    g_v, g_t = logit(sc["val"]), logit(sc["test"])
    q_v, q_t = sq["val"], sq["test"]
    # weights chosen on validation; both branches standardised with validation statistics
    ws = np.linspace(0, 1, 11)
    aps = [AP(ys["val"], w * zs(g_v, g_v) + (1 - w) * zs(q_v, q_v)) for w in ws]
    w = float(ws[int(np.argmax(aps))])
    say(f"seed {seed}: val AP tree={AP(ys['val'], g_v):.4f} seq={AP(ys['val'], q_v):.4f} blend(w={w:.1f})={max(aps):.4f}")
    blend_v = w * zs(g_v, g_v) + (1 - w) * zs(q_v, q_v); blend_t = w * zs(g_t, g_v) + (1 - w) * zs(q_t, q_v)
    seed_scores.append(dict(tree=(g_v, g_t), seq=(q_v, q_t), hybrid=(blend_v, blend_t), w=w, secs=time.time() - t0))
    if seed == 0:
        pd.Series(m.feature_importance("gain"), index=used).sort_values(ascending=False).to_csv(os.path.join(args.out, f"importance_v2_H{H}.csv"))

# ---------------------------------------------------------------- 5. test evaluation (once)
res = {}
for key, label in [("tree", "GRAF-v2 tree branch"), ("seq", "GRAF-v2 sequence branch"), ("hybrid", "GRAF-v2 hybrid (proposed)")]:
    runs = [evaluate(ys["val"], s[key][0], ys["test"], s[key][1], onset_info) for s in seed_scores]
    agg = {k: float(np.mean([r[k] for r in runs])) for k in runs[0] if isinstance(runs[0][k], (int, float))}
    agg.update({f"{k}_sd": float(np.std([r[k] for r in runs])) for k in ("PR_AUC", "ROC_AUC", "F1", "Onset_Recall")})
    agg["val_PR_AUC"] = float(np.mean([AP(ys["val"], s[key][0]) for s in seed_scores]))
    res[label] = agg
    np.save(os.path.join(args.out, f"scores_test_H{H}_{key}_v2.npy"), np.mean([s[key][1] for s in seed_scores], 0).astype(np.float32))
    say(label, {k: round(v, 4) for k, v in agg.items()})
res["_meta"] = dict(norm=norm, groups=groups, blend_w=[s["w"] for s in seed_scores], seeds=args.seeds,
                    secs_per_seed=float(np.mean([s["secs"] for s in seed_scores])))
json.dump(dict(results=res, selection=results_sel, log=log), open(os.path.join(args.out, f"graf_v2_H{H}.json"), "w"), indent=1)
np.save(os.path.join(args.out, f"y_test_H{H}.npy"), ys["test"]); np.save(os.path.join(args.out, f"n_test_H{H}.npy"), idx["test"][1])
say("done")
