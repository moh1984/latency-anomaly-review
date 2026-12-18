"""Feature construction on a (T, N, F) panel. All features are causal: they only use data
observed at or before minute t."""
import numpy as np
import pandas as pd
from scipy import sparse
from common import robust_baseline, RAW_FEATS, EPS, BASE_WIN


def _df(x):
    return pd.DataFrame(x)


def robust_z(X):
    """Per-service robust z-score of every raw metric against its own trailing 60-min baseline."""
    T, N, F = X.shape
    Z = np.zeros_like(X)
    for j in range(F):
        x = X[:, :, j]
        if np.all(np.isnan(x)):
            continue
        med, mad = robust_baseline(x)
        s = 1.4826 * mad + 0.05 * np.abs(med) + EPS
        Z[:, :, j] = np.clip((x - med) / s, -10, 30)
    return np.nan_to_num(Z, nan=0.0).astype(np.float32)


def classic_z(x, win=BASE_WIN):
    sh = _df(x).shift(1)
    m = sh.rolling(win, min_periods=win // 2).mean(); s = sh.rolling(win, min_periods=win // 2).std()
    return np.nan_to_num(((x - m.values) / (s.values + EPS)), nan=0.0).astype(np.float32)


def roll(x, w, fn):
    r = _df(x).rolling(w, min_periods=1)
    return getattr(r, fn)().values.astype(np.float32)


def ewm(x, alpha):
    return _df(x).ewm(alpha=alpha, adjust=False).mean().values.astype(np.float32)


# ------------------------------------------------------------------ baseline feature sets
def snapshot_feats(Z):
    """Current-minute normalised metrics (iForest / RF baselines)."""
    T, N, F = Z.shape
    return Z, [f"z_{f}" for f in RAW_FEATS]


def microhecl_feats(rt):
    """MicroHECL (Liu et al., ICSE-SEIP'21) RT features: 4 features per comparison period, with the
    detection window = last 10 min. Only the previous-hour comparison period exists in a 1-day slice;
    a second period (the 30 min before that hour) is used in place of 'same hour yesterday'."""
    x = _df(rt)
    win = x.rolling(10, min_periods=5)
    w_max, w_mean = win.max(), win.mean()
    feats, names = [], []
    for name, lag, length in [("prev60", 10, 60), ("prev30b", 70, 30)]:
        ref = x.shift(lag).rolling(length, min_periods=length // 2)
        ref_max = ref.max()
        ref_ma_max = x.shift(lag).rolling(5, min_periods=1).mean().rolling(length, min_periods=length // 2).max()
        over_max = sum((x.shift(i) > ref_max).astype(float) for i in range(10))
        over_ma = sum((x.shift(i) > ref_ma_max).astype(float) for i in range(10))
        feats += [over_max.values, (w_max - ref_max).values / (ref_max.values + EPS), over_ma.values,
                  (w_mean / (ref_ma_max + EPS)).values]
        names += [f"{name}_cnt_over_max", f"{name}_max_delta", f"{name}_cnt_over_ma", f"{name}_avg_ratio"]
    return np.nan_to_num(np.stack(feats, -1), nan=0.0).astype(np.float32), names


def lag_feats(Z, lags=5):
    """Flattened last `lags` minutes of all normalised metrics (XGBoost baseline)."""
    T, N, F = Z.shape
    out = np.zeros((T, N, F * lags), np.float32)
    for l in range(lags):
        out[l:, :, l * F:(l + 1) * F] = Z[:T - l]
    return out, [f"z_{f}_lag{l}" for l in range(lags) for f in RAW_FEATS]


def gbr_feats(rt, mcr, med_rt, lags=10):
    """Lagged RT / call-rate ratios for the GBR forecaster (Mehran et al.)."""
    lr = np.log((rt + EPS) / (med_rt + EPS)); lr = np.nan_to_num(lr, nan=0.0)
    mmed, _ = robust_baseline(mcr)
    lm = np.nan_to_num(np.log((mcr + 1e-9) / (mmed + 1e-9)), nan=0.0)
    T, N = rt.shape
    out = np.zeros((T, N, 2 * lags), np.float32)
    for l in range(lags):
        out[l:, :, l] = lr[:T - l]; out[l:, :, lags + l] = lm[:T - l]
    return np.clip(out, -10, 10), [f"logrt_lag{l}" for l in range(lags)] + [f"logmcr_lag{l}" for l in range(lags)]


# ------------------------------------------------------------------ proposed feature set
def proposed_feats(panel, Z, a, med, sigma, use_graph=True, use_multiscale=True, use_history=True,
                   use_host=True, use_robust=True):
    X = panel["X"]; F = panel["feats"]
    rt = X[:, :, F.index("prpc_rt")]
    feats, names = {}, []

    def add(name, arr):
        feats[name] = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    Zuse = Z if use_robust else np.nan_to_num(np.stack([classic_z(X[:, :, j]) for j in range(X.shape[2])], -1))
    signals = {"rt": "prpc_rt", "rtmax": "prpc_rtmax", "mcr": "prpc_mcr", "crt": "crpc_rt", "cmcr": "crpc_mcr",
               "dbrt": "db_rt", "mcrt": "mc_rt", "httprt": "http_rt", "mqrt": "mq_rt",
               "cpu": "cpu", "cpumax": "cpu_max", "mem": "mem", "ninst": "n_inst"}
    for s, f in signals.items():
        add(f"z_{s}", Zuse[:, :, F.index(f)])
    # level and distance to the anomaly threshold (how close the service already is to the boundary)
    add("log_med_rt", np.log(med + EPS)); add("cv_rt", sigma / (med + EPS))
    add("log_rt_ratio", np.clip(np.log((rt + EPS) / (med + EPS)), -5, 5))
    add("headroom", np.clip((rt - med) / sigma, -10, 30))
    if use_multiscale:
        for s in ["rt", "rtmax", "mcr", "crt", "dbrt", "mcrt", "cpu"]:
            z = feats[f"z_{s}"]
            for w in (3, 10, 30):
                add(f"{s}_mean{w}", roll(z, w, "mean")); add(f"{s}_max{w}", roll(z, w, "max"))
            add(f"{s}_std10", roll(z, 10, "std")); add(f"{s}_std30", roll(z, 30, "std"))
            add(f"{s}_slope10", (z - np.vstack([np.zeros((10, z.shape[1]), np.float32), z[:-10]])) / 10)
            add(f"{s}_ewm_gap", ewm(z, 0.5) - ewm(z, 0.05))
        # coupling of latency and load over the last 30 minutes (queueing signature)
        add("corr_rt_mcr30", _df(feats["z_rt"]).rolling(30, min_periods=10).corr(_df(feats["z_mcr"])).values)
        add("corr_rt_cpu30", _df(feats["z_rt"]).rolling(30, min_periods=10).corr(_df(feats["z_cpu"])).values)
        add("corr_rt_crt30", _df(feats["z_rt"]).rolling(30, min_periods=10).corr(_df(feats["z_crt"])).values)
    if use_history:
        af = a.astype(np.float32)
        add("anom_now", af)
        for w in (10, 30, 60):
            add(f"anom_cnt{w}", roll(af, w, "sum"))
        last = np.full(a.shape[1], -10_000.0, np.float32); since = np.zeros(a.shape, np.float32)
        for t in range(a.shape[0]):
            last = np.where(a[t] > 0, t, last); since[t] = np.minimum(t - last, 240)
        add("min_since_anom", since)
        add("near_cnt10", roll(((rt - med) / sigma > 2).astype(np.float32), 10, "sum"))
    if use_host:
        for f in ["node_cpu", "node_mem", "mem_max"]:
            add(f"z_{f}", Zuse[:, :, F.index(f)])
        add("node_cpu_raw", X[:, :, F.index("node_cpu")]); add("cpu_raw", X[:, :, F.index("cpu")])
        add("node_cpu_mean10", roll(feats["z_node_cpu"], 10, "mean"))
    if use_graph:
        add_graph_feats(panel, add)
    names = list(feats.keys())
    return np.stack([feats[n] for n in names], -1), names


def add_graph_feats(panel, add):
    """Propagate stress along the call graph: downstream latency anomalies (callees) and upstream
    load surges (callers), weighted by observed call counts."""
    G = panel["G"]; sel_u = panel["sel_u"]
    rtu = panel["rt_u"]; mcru = panel["mcr_u"]
    med, mad = robust_baseline(rtu); sig = 1.4826 * mad + 0.01 * med + EPS
    zu = np.nan_to_num(np.clip((rtu - med) / sig, -5, 20), nan=0.0)
    au = np.nan_to_num(((rtu > med + 5 * sig) & (rtu > 1.5 * med)).astype(np.float32))
    mmed, mmad = robust_baseline(mcru)
    mz = np.nan_to_num(np.clip((mcru - mmed) / (1.4826 * mmad + 0.05 * mmed + 1e-12), -5, 20), nan=0.0)
    au10 = roll(au, 10, "sum")

    def norm_rows(M):
        d = np.asarray(M.sum(1)).ravel(); d[d == 0] = 1
        return sparse.diags(1 / d) @ M

    D = norm_rows(G[sel_u])            # selected service -> its callees
    Up = norm_rows(G.T.tocsr()[sel_u])  # selected service -> its callers
    add("down_deg", np.repeat(np.log1p(np.asarray((G[sel_u] > 0).sum(1)).ravel())[None], rtu.shape[0], 0))
    add("up_deg", np.repeat(np.log1p(np.asarray((G.T.tocsr()[sel_u] > 0).sum(1)).ravel())[None], rtu.shape[0], 0))
    add("down_z_rt", (D @ zu.T).T); add("down_anom", (D @ au.T).T); add("down_anom10", (D @ au10.T).T)
    add("down_z_rt_mean5", roll((D @ zu.T).T, 5, "mean"))
    Dbin = (G[sel_u] > 0).astype(np.float32)
    add("down_anom_any", ((Dbin @ au.T).T > 0).astype(np.float32))
    add("up_z_mcr", (Up @ mz.T).T); add("up_z_mcr_mean5", roll((Up @ mz.T).T, 5, "mean"))
    add("up_anom", (Up @ au.T).T)


def gather(feat_arr, t_idx, n_idx):
    return feat_arr[t_idx, n_idx]
