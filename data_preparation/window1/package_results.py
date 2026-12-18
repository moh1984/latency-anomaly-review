"""Validate complete trace coverage and build independent ZIPs smaller than 400 MB."""
from pathlib import Path
import json,hashlib,zipfile,shutil,csv,datetime
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.compute as pc
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'deliverables';OUT.mkdir(exist_ok=True)
# A dataset directory remains readable with pd.read_parquet("agg/node_0.parquet")
# while letting each transport ZIP stay below 400 MB.
node_path=ROOT/'agg/node_0.parquet'
if node_path.is_file() and node_path.stat().st_size>350_000_000:
 tmp=node_path.with_name('node_dataset_building');tmp.mkdir(exist_ok=True)
 pf=pq.ParquetFile(node_path);rows=0
 for i,b in enumerate(pf.iter_batches(batch_size=5_000_000)):
  table=pa.Table.from_batches([b]);pq.write_table(table,tmp/f'part{i:02d}.parquet',compression='zstd');rows+=len(table)
 assert rows==pf.metadata.num_rows
 node_path.unlink();tmp.rename(node_path)

expected=[('rt',i) for i in range(240)]+[('ms',i) for i in range(24)]+[('node',0)]+[('cg',i) for i in [0,60,120,180]]
manifest=[];minute_sets={'rt':set(),'ms':set(),'node':set()};errors=[]
for kind,i in expected:
 p=ROOT/'agg'/f'{kind}_{i}.parquet';mp=ROOT/'meta'/f'{kind}_{i}.json'
 if not p.exists() or not mp.exists():errors.append(f'Missing {kind}_{i}');continue
 m=json.loads(mp.read_text());info_rows=sum(pq.ParquetFile(f).metadata.num_rows for f in p.rglob('*.parquet')) if p.is_dir() else pq.ParquetFile(p).metadata.num_rows
 if info_rows!=m['output_rows']:errors.append(f'Row mismatch {p.name}')
 if kind in minute_sets:
  ts=pq.read_table(p,columns=['minute'])['minute']
  unique=set(pc.unique(ts).to_pylist());minute_sets[kind].update(unique)
  width={'rt':3,'ms':30,'node':720}[kind]
  if unique!=(set(range(1,720)) if kind=='node' else set(range(i*width,(i+1)*width))):errors.append(f'Missing/unexpected minutes {p.name}: {sorted(unique)[:3]}..{sorted(unique)[-3:]}')
 members=sorted(p.rglob('*.parquet')) if p.is_dir() else [p]
 m['parquet_members']=[]
 for member in members:
  with member.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
  m['parquet_members'].append({'file':str(member.relative_to(ROOT)), 'bytes':member.stat().st_size,'sha256':sha})
 m['parquet_file']='agg/'+p.name;m['parquet_bytes']=sum(f.stat().st_size for f in members)
 manifest.append(m)
 if kind=='ms':
  np=ROOT/'agg'/f'msnodes_{i}.parquet'
  if not np.exists():errors.append(f'Missing mapping {np.name}')
  else:pq.ParquetFile(np)
for kind,s in minute_sets.items():
 if s!=(set(range(1,720)) if kind=='node' else set(range(720))):errors.append(f'{kind}: time coverage incomplete')
if errors:
 (ROOT/'validation_errors.json').write_text(json.dumps(errors,indent=2));raise RuntimeError(errors)
(ROOT/'archive_manifest.json').write_text(json.dumps(manifest,indent=2))
summary={
 'dataset':'Alibaba cluster-trace-microservices-v2022',
 'source':'https://github.com/alibaba/clusterdata/tree/master/cluster-trace-microservices-v2022',
 'real_observations_only':True,'minute_start':0,'minute_end_inclusive':719,
 'original_archives':len(manifest),'parquet_files':len([p for p in (ROOT/'agg').rglob('*.parquet') if p.is_file()]),
 'original_compressed_bytes':sum(m['compressed_bytes'] for m in manifest),
 'original_input_rows':sum(m['input_rows'] for m in manifest),
 'aggregate_bytes':sum(p.stat().st_size for p in (ROOT/'agg').rglob('*.parquet') if p.is_file()),
 'coverage_minutes':{k:len(v) for k,v in minute_sets.items()},
 'failed_archives':[], 'source_missing_node_minutes':[0], 'quarantined_malformed_callgraph_rows':sum(m.get('quarantined_malformed_rows',0) for m in manifest),
 'by_kind':{k:{'archives':sum(m['kind']==k for m in manifest),'input_rows':sum(m['input_rows'] for m in manifest if m['kind']==k),'output_rows':sum(m['output_rows'] for m in manifest if m['kind']==k)} for k in ['rt','ms','node','cg']}}
(ROOT/'summary.json').write_text(json.dumps(summary,indent=2))
readme=f'''# Alibaba Microservices v2022 — 12-hour aggregated real trace

This delivery contains actual Alibaba production-trace observations for minutes 0–719 inclusive. No synthetic data, labels, baselines, model results, or inferred missing values were generated.

## Opening the files

Extract ALL `Alibaba_v2022_12h_partXX.zip` archives into the SAME directory. They are independent ZIP files, not a multipart archive requiring a special join command. They collectively recreate a single `agg/` directory. All data files use Apache Parquet; read with pandas and pyarrow, e.g. `pd.read_parquet("agg/rt_0.parquet")`.

## Contents

- 240 `rt_0.parquet` … `rt_239.parquet`: per-minute, per-service RPC/HTTP/database/cache/message-queue metrics. Each partition covers 3 minutes.
- 24 `ms_0.parquet` … `ms_23.parquet`: per-minute, per-service CPU/memory sums/maxima and pod row counts. Each partition covers 30 minutes.
- 24 `msnodes_0.parquet` … `msnodes_23.parquet`: distinct service-to-node mappings observed across each 30-minute partition. These mappings DO NOT preserve the exact minute of each placement.
- `node_0.parquet/`: a standard Parquet dataset directory containing minute, nodeid, node_cpu, node_mem. It covers minutes 1–719; minute 0 is absent in the original archive. Read the directory normally using `pd.read_parquet("agg/node_0.parquet")`. It is split into smaller Parquet files for transfer; all files in that directory are required.
- `cg_0.parquet`, `cg_60.parquet`, `cg_120.parquet`, `cg_180.parquet`: aggregated caller/callee/type edges sampled from minutes 0–2, 180–182, 360–362, and 540–542. These are four graph windows, NOT continuous 12-hour call-graph coverage. Exact event timestamps are reduced within each known archive window.

## Definitions retained from the supplied fetch.py

For each paradigm p: `p_mcr` is summed nonnegative normalized call rate; `p_rtw` is sum(rt*mcr); `p_rts` is sum(nonnegative rt); `p_n` is count(rt>0). To derive MCR-weighted RT use p_rtw/p_mcr when the denominator is positive. A fallback positive-RT mean can be computed with p_rts/p_n when appropriate. `prpc_rtmax` is the maximum provider-RPC RT. `n_inst` counts input rows, NOT distinct instance IDs. `n_pod` counts non-null CPU rows, NOT distinct pods. Raw instance IDs are reduced by the requested aggregation. CPU/memory sums are not percentages for the whole service. Call rates are already min-max normalized by the dataset publisher and cannot be interpreted as absolute requests per second.

Negative RT/MCR values in RT files are clipped to zero, and null/NaN RT/MCR values are filled with zero as in the supplied script. Call-graph RT uses absolute value as in that script. Other numerical values are retained. Duplicate rows are not removed, preserving the supplied aggregation semantics. This package is an aggregation of the source, not the original raw CSVs.

## Validation and provenance

All 269 source archives were parsed. Malformed rows in call-graph files were explicitly quarantined with their original text (see quarantine/), matching the supplied script’s exclusion of malformed CSV rows. Malformed rows in RT/resource/node files are treated as errors; failed processing retains the raw archive. Parquet writes are atomic. The manifest records source URL, original SHA-256, original compressed bytes, source row count, timestamp bounds, aggregate row count, and aggregate SHA-256. All RT/resource minute sets were checked against exactly 0–719. Node metrics were verified against 1–719; minute 0 is missing in the source and is not imputed. No archive failures remain.

Malformed call-graph rows excluded: {summary['quarantined_malformed_callgraph_rows']:,}; their original records are included in quarantine/.\n\nThe optimized streaming implementation was compared with the supplied pandas aggregation on both original index-0 archives: all keys matched, numeric arrays passed rtol=1e-10 and atol=1e-10 comparison, and the service-node mappings matched. Floating-point summation order may produce small rounding differences; see equivalence_check.json. The call-graph aggregation was also compared against the supplied script on the original index-0 call-graph archive. Node output schemas, preserved row count, and minute coverage were checked on the actual downloaded node data.

## Evaluation precautions

This delivery does not establish that a 12-hour trace is sufficient for a publication or that a proposed model improves on any baseline. Fit service selection, normalization, thresholds, imputation, and graph construction using the permitted training/past windows only. Do not merge graph samples from future/test windows into a graph used for training or earlier predictions. Treat the 30-minute service-node mapping as a window-level mapping; exact deployment-time causality cannot be recovered from it. No anomaly ground-truth labels are supplied here. Any anomaly labels constructed downstream must be clearly described as derived labels.

## Size

{summary['original_archives']} raw archives ({summary['original_compressed_bytes']/1e9:.3f} GB compressed) were reduced to {summary['parquet_files']} Parquet files ({summary['aggregate_bytes']/1e9:.3f} GB). Each ZIP is smaller than 400,000,000 bytes.

## Reproducing the preparation

The companion preparation package includes the original submitted script, the corrected downloader, the streaming aggregation, orchestration, validation, source URL list, and pinned library versions. Run `python run_full.py` and then `python package_results.py` with pandas, numpy, pyarrow and polars installed. The process downloads real data, writes parquet files, records provenance, and deletes each successful raw download to bound disk use.
'''
(ROOT/'README_DELIVERY.md').write_text(readme)
# Copy modest metadata and source files to one reproducibility ZIP.
metadata_names=['README_DELIVERY.md','ALIBABA_OFFICIAL_README.md','summary.json','archive_manifest.json','equivalence_check.json','fetch_original.py','fetch.py','fast_aggregate.py','run_full.py','package_results.py','prepare_trace.sh','needed_archives_12h.txt','requirements.txt','progress.jsonl','failures.json']
with zipfile.ZipFile(OUT/'Alibaba_v2022_12h_preparation_and_report.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
 for qp in sorted((ROOT/'quarantine').glob('*.json')):
  z.write(qp,'quarantine/'+qp.name)
 for name in metadata_names:
  p=ROOT/name
  if p.exists():z.write(p,name)
# Parquet is already compressed; store it without recompressing to preserve predictable part sizes.
limit=380_000_000;part=0;z=None;used=0
files=sorted(p for p in (ROOT/'agg').rglob('*.parquet') if p.is_file())
for p in files:
 if p.stat().st_size>limit:raise RuntimeError(f'Single file too large: {p.name}')
 if z is None or used+p.stat().st_size+1024>limit:
  if z:z.close()
  part+=1;z=zipfile.ZipFile(OUT/f'Alibaba_v2022_12h_part{part:02d}.zip','w',compression=zipfile.ZIP_STORED);used=0
 z.write(p,str(p.relative_to(ROOT)));used+=p.stat().st_size+1024
if z:z.close()
index=[]
for p in sorted(OUT.glob('*.zip')):
 assert p.stat().st_size<400_000_000
 with zipfile.ZipFile(p) as z:
  assert z.testzip() is None
 with p.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
 index.append({'file':p.name,'bytes':p.stat().st_size,'sha256':sha})
(OUT/'download_index.json').write_text(json.dumps(index,indent=2))
shutil.copy2(ROOT/'README_DELIVERY.md',OUT/'README_DELIVERY.md')
print(json.dumps({'summary':summary,'parts':index},indent=2))
