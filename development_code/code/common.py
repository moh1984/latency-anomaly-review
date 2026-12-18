"""Shared utilities: panel construction, anomaly labelling, chronological splits, evaluation."""
import glob, os, json
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_fscore_support

EPS = 1e-6
BASE_WIN = 60          # minutes of history for the per-service robust baseline
WARMUP = 60            # first usable prediction time (needs a full baseline window)

# ---------------------------------------------------------------- panel -------------
RAW_FEATS = ["prpc_rt", "prpc_mcr", "prpc_rtmax", "crpc_rt", "crpc_mcr", "http_rt", "http_mcr",
             "mc_rt", "mc_mcr", "db_rt", "db_mcr", "mq_rt", "mq_mcr", "n_inst",
             "cpu", "cpu_max", "mem", "mem_max", "node_cpu", "node_mem"]


def _wmean(df, p):
    """MCR-weighted mean RT, falling back to the unweighted mean of active instances."""
    w = df[f"{p}_mcr"]; rtw = df[f"{p}_rtw"]
    unw = df[f"{p}_rts"] / df[f"{p}_n"].replace(0, np.nan)
    return (rtw / w.replace(0, np.nan)).fillna(unw)


def _rt_files(agg_dir):
    return sorted(glob.glob(os.path.join(agg_dir, "rt_*.parquet")), key=lambda f: int(f.split("_")[-1].split(".")[0]))


def load_rt(agg_dir, msnames=None, columns=None):
    """Load aggregated RT files, optionally only some services / columns, and derive per-paradigm RT."""
    dfs = []
    for f in _rt_files(agg_dir):
        d = pd.read_parquet(f, columns=columns, filters=[("msname", "in", list(msnames))] if msnames is not None else None)
        dfs.append(d)
    df = pd.concat(dfs, ignore_index=True)
    agg = {c: ("max" if c == "prpc_rtmax" else "sum") for c in df.columns if c not in ("minute", "msname")}
    df = df.groupby(["minute", "msname"]).agg(agg).reset_index()   # files may share a boundary minute
    out = pd.DataFrame({"minute": df.minute, "msname": df.msname})
    out["prpc_rt"] = _wmean(df, "providerrpc"); out["prpc_mcr"] = df.providerrpc_mcr
    out["prpc_active"] = df.providerrpc_n > 0
    if "prpc_rtmax" in df:
        out["prpc_rtmax"] = df.prpc_rtmax
        out["crpc_rt"] = _wmean(df, "consumerrpc"); out["crpc_mcr"] = df.consumerrpc_mcr
        out["http_rt"] = _wmean(df, "http"); out["http_mcr"] = df.http_mcr
        for name, ps in [("mc", ["readmc", "writemc"]), ("db", ["readdb", "writedb"]), ("mq", ["providermq", "consumermq"])]:
            w = sum(df[f"{p}_mcr"] for p in ps); rtw = sum(df[f"{p}_rtw"] for p in ps)
            rts = sum(df[f"{p}_rts"] for p in ps); n = sum(df[f"{p}_n"] for p in ps)
            out[f"{name}_rt"] = (rtw / w.replace(0, np.nan)).fillna(rts / n.replace(0, np.nan)); out[f"{name}_mcr"] = w
        out["n_inst"] = df.n_inst
    return out


PRPC_COLS = ["minute", "msname", "providerrpc_mcr", "providerrpc_rtw", "providerrpc_rts", "providerrpc_n"]


def build_panel(agg_dir, n_select=800, min_cov=0.95, fit_end=450, out_path=None):
    """Service selection, the service universe and the call graph use only minutes < fit_end
    (inside the training window for every horizon up to 10 min), so no test-period information leaks."""
    files = _rt_files(agg_dir)
    light = load_rt(agg_dir, columns=PRPC_COLS)
    minutes = np.arange(light.minute.min(), light.minute.max() + 1)
    T = len(minutes)
    fit = light[(light.minute < fit_end) & light.prpc_active & (light.prpc_rt > 0)]
    n_fit = fit_end - minutes[0]
    cov = fit.groupby("msname").minute.nunique() / n_fit
    load = fit.groupby("msname").prpc_mcr.mean()
    universe = cov[cov >= 0.5].index
    cand = cov[cov >= min_cov].index
    sel = np.array(sorted(load.loc[cand].sort_values(ascending=False).index[:n_select]))
    print(f"T={T} minutes; services with provider RT before minute {fit_end}: {cov.size}; "
          f"coverage>={min_cov}: {len(cand)}; selected={len(sel)}; universe={len(universe)}", flush=True)

    def wide(frame, col, cols):
        w = frame.pivot_table(index="minute", columns="msname", values=col, aggfunc="first")
        return w.reindex(index=minutes, columns=cols)

    rts = load_rt(agg_dir, msnames=sel)
    X = np.full((T, len(sel), len(RAW_FEATS)), np.nan, dtype=np.float32)
    for j, f in enumerate(RAW_FEATS):
        if f in rts.columns:
            X[:, :, j] = wide(rts, f, sel).values
    del rts
    # container resource metrics
    ms_files = glob.glob(os.path.join(agg_dir, "ms_*.parquet"))
    ms = pd.concat([pd.read_parquet(f, filters=[("msname", "in", list(sel))]) for f in ms_files])
    ms = ms.groupby(["minute", "msname"]).agg(cpu_sum=("cpu_sum", "sum"), cpu_max=("cpu_max", "max"),
            mem_sum=("mem_sum", "sum"), mem_max=("mem_max", "max"), n_pod=("n_pod", "sum")).reset_index()
    ms["cpu"] = ms.cpu_sum / ms.n_pod; ms["mem"] = ms.mem_sum / ms.n_pod
    for f in ["cpu", "cpu_max", "mem", "mem_max"]:
        X[:, :, RAW_FEATS.index(f)] = wide(ms, f, sel).values
    # host pressure: mean utilisation of the nodes that hosted the service in the PREVIOUS 30-min window
    node_path = os.path.join(agg_dir, "node_0.parquet")
    if os.path.exists(node_path):
        maps = {}
        for f in glob.glob(os.path.join(agg_dir, "msnodes_*.parquet")):
            w = int(f.split("_")[-1].split(".")[0])
            maps[w] = pd.read_parquet(f, filters=[("msname", "in", list(sel))]).drop_duplicates()
        nodes = sorted(set().union(*[set(m.nodeid) for m in maps.values()]))
        node = pd.read_parquet(node_path, filters=[("nodeid", "in", nodes)])
        node["w"] = node.minute // 30
        parts = []
        for w, g in node.groupby("w"):
            mp = maps.get(max(w - 1, 0))
            parts.append(g.merge(mp, on="nodeid").groupby(["minute", "msname"])[["node_cpu", "node_mem"]].mean())
        m = pd.concat(parts).reset_index()
        for f in ["node_cpu", "node_mem"]:
            X[:, :, RAW_FEATS.index(f)] = wide(m, f, sel).values
        del node
    # dependency graph: only call-graph samples that lie entirely before fit_end
    U = np.array(sorted(set(universe) | set(sel)))
    uidx = {m: i for i, m in enumerate(U)}
    cg_used = []
    for f in glob.glob(os.path.join(agg_dir, "cg_*.parquet")):
        i = int(f.split("_")[-1].split(".")[0])
        if 3 * i + 2 < fit_end:
            cg_used.append(f)
    if cg_used:
        cg = pd.concat([pd.read_parquet(f) for f in cg_used]).groupby(["um", "dm"]).calls.sum().reset_index()
        cg = cg[cg.um.isin(uidx) & cg.dm.isin(uidx) & (cg.um != cg.dm)]
        G = sparse.coo_matrix((cg.calls.values.astype(np.float32), (cg.um.map(uidx).values, cg.dm.map(uidx).values)),
                              shape=(len(U), len(U))).tocsr()
    else:
        G = sparse.csr_matrix((len(U), len(U)), dtype=np.float32)
    print(f"call-graph samples used: {sorted(os.path.basename(f) for f in cg_used)}; edges among universe: {G.nnz}", flush=True)
    lu = light[light.msname.isin(U)]
    rtu = wide(lu, "prpc_rt", U).values.astype(np.float32)
    mcru = wide(lu, "prpc_mcr", U).values.astype(np.float32)
    sel_u = np.array([uidx[m] for m in sel])
    panel = dict(X=X, feats=RAW_FEATS, ms=sel, minutes=minutes, U=U, sel_u=sel_u, rt_u=rtu, mcr_u=mcru, G=G)
    if out_path:
        np.savez_compressed(out_path, X=X, ms=sel, minutes=minutes, U=U, sel_u=sel_u, rt_u=rtu, mcr_u=mcru,
                            G_data=G.data, G_ind=G.indices, G_ptr=G.indptr, G_shape=np.array(G.shape))
    return panel


def load_panel(path):
    z = np.load(path, allow_pickle=True)
    G = sparse.csr_matrix((z["G_data"], z["G_ind"], z["G_ptr"]), shape=tuple(z["G_shape"]))
    return dict(X=z["X"], feats=RAW_FEATS, ms=z["ms"], minutes=z["minutes"], U=z["U"], sel_u=z["sel_u"],
                rt_u=z["rt_u"], mcr_u=z["mcr_u"], G=G)


# ---------------------------------------------------------------- labels -------------
def robust_baseline(x, win=BASE_WIN):
    """Causal rolling median and MAD over the previous `win` minutes (excludes the current minute)."""
    df = pd.DataFrame(x)
    sh = df.shift(1)
    med = sh.rolling(win, min_periods=win // 2).median()
    mad = (sh - med).abs().rolling(win, min_periods=win // 2).median()
    return med.values.astype(np.float32), mad.values.astype(np.float32)


def anomaly_labels(rt, k=5.0, ratio=1.5, win=BASE_WIN):
    """A minute is a performance anomaly when provider RT exceeds the service's own recent
    baseline by k robust standard deviations AND by a relative margin (ratio x median)."""
    med, mad = robust_baseline(rt, win)
    sigma = 1.4826 * mad + 0.01 * med + EPS
    a = (rt > med + k * sigma) & (rt > ratio * med)
    a = np.where(np.isnan(rt) | np.isnan(med), False, a)
    return a.astype(np.int8), med, sigma


def future_target(a, H):
    """y[t] = 1 if an anomaly occurs in (t, t+H]."""
    T = a.shape[0]
    y = np.zeros_like(a)
    for h in range(1, H + 1):
        y[:T - h] |= a[h:]
    return y


def split_times(T, H, frac=(0.6, 0.2, 0.2)):
    t0 = WARMUP
    usable = T - H - t0
    a = t0 + int(usable * frac[0]); b = a + int(usable * frac[1])
    # purge H minutes between splits so that no label window crosses a boundary
    return dict(train=np.arange(t0, a - H), val=np.arange(a, b - H), test=np.arange(b, T - H))


def sample_index(times, valid_mask):
    """(t, n) pairs for which the current target value is observed and labels exist."""
    tt, nn = np.nonzero(valid_mask[times])
    return times[tt], nn


# ---------------------------------------------------------------- evaluation ---------
def best_threshold(y, s):
    order = np.argsort(-s)
    ys = y[order]; tp = np.cumsum(ys); fp = np.cumsum(1 - ys)
    prec = tp / (tp + fp); rec = tp / max(ys.sum(), 1)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    i = int(np.nanargmax(f1))
    return float(s[order][i])


def evaluate(y_val, s_val, y_test, s_test, onset_info=None, alarm_scores_test=None):
    s_val = np.nan_to_num(s_val, nan=np.nanmin(s_val)); s_test = np.nan_to_num(s_test, nan=np.nanmin(s_test))
    thr = best_threshold(y_val, s_val)
    pred = s_test >= thr
    p, r, f, _ = precision_recall_fscore_support(y_test, pred, average="binary", zero_division=0)
    res = dict(PR_AUC=average_precision_score(y_test, s_test), ROC_AUC=roc_auc_score(y_test, s_test),
               Precision=p, Recall=r, F1=f, threshold=thr)
    if onset_info is not None:
        res.update(onset_recall(onset_info, pred))
    return res


def onset_recall(info, pred):
    """Event-level metric: fraction of anomaly onsets (first anomalous minute after >=5 normal
    minutes) for which an alarm was raised at least 1 minute before the onset (within H minutes)."""
    t_s, n_s, onsets, H = info["t"], info["n"], info["onsets"], info["H"]
    alarm = {}
    for t, n, pr in zip(t_s, n_s, pred):
        if pr:
            alarm.setdefault(n, []).append(t)
    hit, leads = 0, []
    for (t_on, n) in onsets:
        ts = alarm.get(n, [])
        cand = [t_on - t for t in ts if 1 <= t_on - t <= H]
        if cand:
            hit += 1; leads.append(max(cand))
    return dict(Onset_Recall=hit / max(len(onsets), 1), Mean_Lead_min=float(np.mean(leads)) if leads else 0.0,
                n_onsets=len(onsets))


def find_onsets(a, times, gap=5):
    T, N = a.shape
    out = []
    tset = set(times.tolist())
    for n in range(N):
        col = a[:, n]
        for t in np.nonzero(col)[0]:
            if t in tset and t >= gap and col[t - gap:t].sum() == 0:
                out.append((int(t), n))
    return out
