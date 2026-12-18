"""Stream-download Alibaba cluster-trace-microservices-v2022 files and aggregate them
to per-(minute, microservice) rows, so that only compact parquet files are kept on disk.

Usage:
  python -I fetch.py rt   <first_idx> <last_idx> <out_dir> <raw_dir>   # MCRRTUpdate (3 min / file)
  python -I fetch.py ms   <first_idx> <last_idx> <out_dir> <raw_dir>   # MSMetricsUpdate (30 min / file)
  python -I fetch.py cg   <first_idx> <last_idx> <out_dir> <raw_dir>   # CallGraph (3 min / file)
  python -I fetch.py node <first_idx> <last_idx> <out_dir> <raw_dir>   # NodeMetricsUpdate (12 h / file)
"""
import os, sys, tarfile, subprocess, threading, queue, time
import numpy as np
import pandas as pd

BASE = os.environ.get("TRACE_BASE", "https://aliopentrace.oss-cn-beijing.aliyuncs.com/v2022MicroservicesTraces")
REMOTE = {"rt": "MCRRTUpdate/MCRRTUpdate", "ms": "MSMetricsUpdate/MSMetricsUpdate",
          "cg": "CallGraph/CallGraph", "node": "NodeMetricsUpdate/NodeMetricsUpdate"}
PARADIGMS = ["providerrpc", "consumerrpc", "http", "readmc", "writemc", "readdb", "writedb",
             "providermq", "consumermq"]
RT_COLS = ["timestamp", "msname", "msinstanceid", "nodeid"] + [f"{p}_{m}" for p in
           ["providerrpc", "consumerrpc", "writemc", "readmc", "writedb", "readdb", "consumermq", "providermq", "http"]
           for m in ("rt", "mcr")]
MS_COLS = ["timestamp", "msname", "msinstanceid", "nodeid", "cpu_utilization", "memory_utilization"]
CG_COLS = ["timestamp", "traceid", "service", "rpc_id", "um", "uminstanceid", "rpctype", "interface",
           "dm", "dminstanceid", "rt"]
NODE_COLS = ["timestamp", "nodeid", "cpu_utilization", "memory_utilization"]
DEFAULT_COLS = {"rt": RT_COLS, "ms": MS_COLS, "cg": CG_COLS, "node": NODE_COLS}


def download(kind, idx, raw_dir):
    existing = os.path.join(raw_dir, f"{kind}_{idx}.tar.gz")
    if os.path.exists(existing) and not os.path.exists(existing + ".part"):
        return existing
    url = f"{BASE}/{REMOTE[kind]}_{idx}.tar.gz"
    path = os.path.join(raw_dir, f"{kind}_{idx}.tar.gz")
    for attempt in range(5):
        r = subprocess.run(["curl", "-sS", "-f", "--retry", "3", "--connect-timeout", "30", "--max-time", "600", "-C", "-", "-o", path + ".part", url])
        if r.returncode == 0:
            os.replace(path + ".part", path)
            return path
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"download failed: {url}")


def iter_csv_chunks(path, kind, chunksize=250_000):
    with tarfile.open(path, "r:gz") as tf:
        for member in tf:
            if not member.isfile() or not member.name.endswith(".csv"):
                continue
            f = tf.extractfile(member)
            head = f.peek(4096)[:4096].decode("utf-8", "ignore").splitlines()[0] if hasattr(f, "peek") else ""
            has_header = any(c.isalpha() for c in head.split(",")[0] + head.split(",")[-1]) if head else True
            reader = pd.read_csv(f, chunksize=chunksize, header=0 if has_header else None,
                                 low_memory=False, on_bad_lines="error")
            for chunk in reader:
                if not has_header:
                    cols = DEFAULT_COLS[kind]
                    if chunk.shape[1] == len(cols) + 1:
                        chunk = chunk.iloc[:, 1:]
                    chunk.columns = cols[: chunk.shape[1]]
                chunk.columns = [str(c).strip().lower() for c in chunk.columns]
                chunk = chunk.loc[:, [c for c in chunk.columns if not c.startswith("unnamed")]]
                yield chunk


def agg_rt(path):
    parts = []
    for df in iter_csv_chunks(path, "rt"):
        df = df[df["msname"].notna()]
        out = pd.DataFrame({"minute": (pd.to_numeric(df["timestamp"], errors="coerce") // 60000).astype("int64"),
                            "msname": df["msname"].astype(str)})
        for p in PARADIGMS:
            rt = pd.to_numeric(df.get(f"{p}_rt", 0.0), errors="coerce").fillna(0.0).clip(lower=0)
            mcr = pd.to_numeric(df.get(f"{p}_mcr", 0.0), errors="coerce").fillna(0.0).clip(lower=0)
            out[f"{p}_mcr"] = mcr
            out[f"{p}_rtw"] = rt * mcr                      # for MCR-weighted mean RT
            out[f"{p}_rts"] = rt                            # unweighted sum where active
            out[f"{p}_n"] = (rt > 0).astype("int32")
        out["prpc_rtmax"] = pd.to_numeric(df["providerrpc_rt"], errors="coerce").fillna(0.0)
        out["n_inst"] = 1
        g = out.groupby(["minute", "msname"], sort=False)
        summ = g[[c for c in out.columns if c not in ("minute", "msname", "prpc_rtmax")]].sum()
        summ["prpc_rtmax"] = g["prpc_rtmax"].max()
        parts.append(summ)
    df = pd.concat(parts)
    agg = {c: "sum" for c in df.columns}
    agg["prpc_rtmax"] = "max"
    df = df.groupby(level=[0, 1]).agg(agg)
    for c in [c for c in df.columns if c.endswith("_n") or c == "n_inst"]:
        df[c] = df[c].astype("int32")
    return df.reset_index()


def agg_ms(path):
    parts, ms_nodes = [], []
    for df in iter_csv_chunks(path, "ms"):
        df = df[df["msname"].notna()]
        out = pd.DataFrame({"minute": (pd.to_numeric(df["timestamp"], errors="coerce") // 60000).astype("int64"),
                            "msname": df["msname"].astype(str),
                            "cpu": pd.to_numeric(df["cpu_utilization"], errors="coerce"),
                            "mem": pd.to_numeric(df["memory_utilization"], errors="coerce")})
        g = out.groupby(["minute", "msname"], sort=False)
        a = g.agg(cpu_sum=("cpu", "sum"), cpu_max=("cpu", "max"), mem_sum=("mem", "sum"),
                  mem_max=("mem", "max"), n_pod=("cpu", "count"))
        parts.append(a)
        ms_nodes.append(df[["msname", "nodeid"]].drop_duplicates())
    df = pd.concat(parts).groupby(level=[0, 1]).agg(
        {"cpu_sum": "sum", "cpu_max": "max", "mem_sum": "sum", "mem_max": "max", "n_pod": "sum"}).reset_index()
    nodes = pd.concat(ms_nodes).drop_duplicates()
    return df, nodes


def agg_cg(path):
    parts = []
    for df in iter_csv_chunks(path, "cg"):
        df = df[["um", "dm", "rpctype", "rt"]].copy()
        df = df[df["um"].astype(str).str.startswith("MS_") & df["dm"].astype(str).str.startswith("MS_")]
        df["rt"] = pd.to_numeric(df["rt"], errors="coerce").abs()
        parts.append(df.groupby(["um", "dm", "rpctype"]).agg(calls=("rt", "size"), rt_sum=("rt", "sum")))
    return pd.concat(parts).groupby(level=[0, 1, 2]).sum().reset_index()


def agg_node(path):
    parts = []
    for df in iter_csv_chunks(path, "node"):
        parts.append(pd.DataFrame({"minute": (pd.to_numeric(df["timestamp"]) // 60000).astype("int64"),
                                   "nodeid": df["nodeid"].astype(str),
                                   "node_cpu": pd.to_numeric(df["cpu_utilization"], errors="coerce"),
                                   "node_mem": pd.to_numeric(df["memory_utilization"], errors="coerce")}))
    return pd.concat(parts)


def atomic_parquet(self, path, *args, **kwargs):
    tmp = str(path) + ".tmp"
    original_to_parquet(self, tmp, *args, **kwargs)
    os.replace(tmp, path)

original_to_parquet = pd.DataFrame.to_parquet
pd.DataFrame.to_parquet = atomic_parquet

def main():
    kind, a, b, out_dir, raw_dir = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
    os.makedirs(out_dir, exist_ok=True); os.makedirs(raw_dir, exist_ok=True)
    todo = [i for i in range(a, b + 1) if not os.path.exists(os.path.join(out_dir, f"{kind}_{i}.parquet"))]
    q = queue.Queue(maxsize=2)

    def producer():
        for i in todo:
            try:
                q.put((i, download(kind, i, raw_dir)))
            except Exception as e:  # keep going; report at the end
                q.put((i, e))
        q.put(None)

    threading.Thread(target=producer, daemon=True).start()
    while True:
        item = q.get()
        if item is None:
            break
        i, path = item
        if isinstance(path, Exception):
            print(f"[{kind} {i}] FAILED {path}", flush=True); continue
        t0 = time.time()
        success = False
        try:
            if kind == "rt":
                agg_rt(path).to_parquet(os.path.join(out_dir, f"rt_{i}.parquet"))
            elif kind == "ms":
                df, nodes = agg_ms(path)
                df.to_parquet(os.path.join(out_dir, f"ms_{i}.parquet"))
                nodes.to_parquet(os.path.join(out_dir, f"msnodes_{i}.parquet"))
            elif kind == "cg":
                agg_cg(path).to_parquet(os.path.join(out_dir, f"cg_{i}.parquet"))
            elif kind == "node":
                agg_node(path).to_parquet(os.path.join(out_dir, f"node_{i}.parquet"))
            success = True
            print(f"[{kind} {i}] ok {os.path.getsize(path)/1e6:.0f}MB in {time.time()-t0:.0f}s", flush=True)
        except Exception as e:
            print(f"[{kind} {i}] PARSE FAILED {e!r}", flush=True)
        finally:
            if success:
                os.remove(path)
    missing = [i for i in range(a,b+1) if not os.path.exists(os.path.join(out_dir, f"{kind}_{i}.parquet"))]
    if missing:
        raise RuntimeError(f"Missing {kind} archives: {missing}")


if __name__ == "__main__":
    main()
