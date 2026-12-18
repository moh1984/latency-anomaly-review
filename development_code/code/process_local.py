"""Aggregate locally supplied archives with the same code used for downloads.
python -I process_local.py <kind> <archive> <out_parquet>"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fetch
kind, path, out = sys.argv[1:4]
t0 = time.time()
if kind == "rt":
    df = fetch.agg_rt(path); df.to_parquet(out)
    print(f"rows={len(df)} minutes={sorted(df.minute.unique())} ms={df.msname.nunique()}")
    print(df.groupby("minute").size().to_string())
elif kind == "ms":
    df, nodes = fetch.agg_ms(path); df.to_parquet(out); nodes.to_parquet(out.replace("ms_", "msnodes_"))
    print(f"rows={len(df)} minutes {df.minute.min()}..{df.minute.max()} n_minutes={df.minute.nunique()} ms={df.msname.nunique()} pods/min={df.groupby('minute').n_pod.sum().median():.0f}")
print(f"{time.time()-t0:.0f}s")
