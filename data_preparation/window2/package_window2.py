"""Validate second-window aggregates and produce independent ZIPs below 400 MB."""
import json,hashlib,zipfile,os,shutil,collections
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.compute as pc
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'deliverables';OUT.mkdir(exist_ok=True)
EXPECTED=[('rt',i) for i in range(240,480)]+[('ms',i) for i in range(24,48)]+[('node',1)]+[('cg',i) for i in [240,300,360,420]]
# Keep the conventional node_1.parquet path readable with pd.read_parquet while
# splitting its storage into modest individual files for transport.
node=ROOT/'agg/node_1.parquet'
if node.is_file() and node.stat().st_size>350_000_000:
 build=node.with_name('node_dataset_building');build.mkdir(exist_ok=True)
 pf=pq.ParquetFile(node);n=0
 for i,b in enumerate(pf.iter_batches(batch_size=5_000_000)):
  pq.write_table(pa.Table.from_batches([b]),build/f'part{i:02d}.parquet',compression='zstd');n+=len(b)
 assert n==pf.metadata.num_rows
 node.unlink();build.rename(node)
from audit_coverage import audit
quality=audit(ROOT)
manifest=[];errors=[];coverage={k:set() for k in ['rt','ms','node']};schemas={};row_counts=collections.Counter()
for kind,i in EXPECTED:
 label=f'{kind}_{i}';path=ROOT/'agg'/f'{label}.parquet';mp=ROOT/'meta'/f'{label}.json'
 if not path.exists() or not mp.exists():errors.append(f'Missing {label}');continue
 m=json.loads(mp.read_text());members=sorted(path.rglob('*.parquet')) if path.is_dir() else [path]
 n=sum(pq.ParquetFile(p).metadata.num_rows for p in members)
 if n!=m['output_rows']:errors.append(f'Row count mismatch {label}')
 m['parquet_members']=[]
 for member in members:
  pf=pq.ParquetFile(member);schema=pf.schema_arrow
  if kind in schemas and not schema.equals(schemas[kind]):errors.append(f'Schema mismatch {member.name}')
  schemas[kind]=schema
  with member.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
  m['parquet_members'].append({'path':str(member.relative_to(ROOT)),'bytes':member.stat().st_size,'sha256':sha,'rows':pf.metadata.num_rows})
 if kind in coverage:
  times=set(pc.unique(pq.read_table(path,columns=['minute'])['minute']).to_pylist());coverage[kind].update(times)
  width={'rt':3,'ms':30,'node':720}[kind];want=set(range(i*width,(i+1)*width))
  m['missing_source_minutes']=sorted(want-times)
  if times-want:errors.append(f'Out-of-range minutes {label}')
  if kind!='node' and times!=want:errors.append(f'Missing minutes {label}: {sorted(want-times)}')
  # Node missing minutes are reported, never fabricated or silently filled.
  if kind=='node' and not times:errors.append(f'Empty node coverage {label}')
 if kind=='cg':
  low=i*3*60000;high=(i*3+3)*60000
  if not (low<=m['min_timestamp_ms']<=m['max_timestamp_ms']<high):errors.append(f'Invalid graph timestamps {label}')
 if kind=='ms':
  mapping=ROOT/'agg'/f'msnodes_{i}.parquet'
  if not mapping.exists():errors.append(f'Missing mapping {mapping.name}')
  else:
   pf=pq.ParquetFile(mapping)
   with mapping.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
   m['mapping']={'path':str(mapping.relative_to(ROOT)),'rows':pf.metadata.num_rows,'bytes':mapping.stat().st_size,'sha256':sha}
 row_counts[kind]+=n;manifest.append(m)
for kind in ['rt','ms']:
 if coverage[kind]!=set(range(720,1440)):errors.append(f'Incomplete {kind} window coverage')
if errors:
 (ROOT/'validation_errors.json').write_text(json.dumps(errors,indent=2));raise RuntimeError(errors)
(ROOT/'validation_errors.json').unlink(missing_ok=True)
files=sorted(p for p in (ROOT/'agg').rglob('*.parquet') if p.is_file())
summary={'dataset':'Alibaba cluster-trace-microservices-v2022','window':2,'minute_start':720,'minute_end_inclusive':1439,
 'source_archives':len(manifest),'parquet_files':len(files),'original_compressed_bytes':sum(m['compressed_bytes'] for m in manifest),
 'parsed_input_rows':sum(m['input_rows'] for m in manifest),'aggregate_bytes':sum(p.stat().st_size for p in files),
 'coverage_minutes':{k:len(v) for k,v in coverage.items()},'missing_node_minutes':sorted(set(range(720,1440))-coverage['node']),
 'quarantined_malformed_callgraph_rows':sum(m.get('quarantined_malformed_rows',0) for m in manifest),
 'failed_archives':[], 'provider_rt_zero_positive_ranges':quality['zero_positive_provider_rt_ranges'], 'provider_rt_zero_positive_minutes':len(quality['zero_positive_provider_rt_minutes']), 'aggregate_rows':dict(row_counts),
 'source':'https://github.com/alibaba/clusterdata/tree/master/cluster-trace-microservices-v2022',
 'by_kind':{k:{'archives':sum(m['kind']==k for m in manifest),'input_rows':sum(m['input_rows'] for m in manifest if m['kind']==k),'output_rows':sum(m['output_rows'] for m in manifest if m['kind']==k)} for k in ['rt','ms','node','cg']}}
(ROOT/'archive_manifest_window2.json').write_text(json.dumps(manifest,indent=2));(ROOT/'summary_window2.json').write_text(json.dumps(summary,indent=2))
readme=f'''# Alibaba Microservices v2022 — second 12-hour window

Real production-trace aggregates for global minutes 720–1439 inclusive (hours 12–24 of trace day 0). Indices and timestamps are NOT reset. The same streaming aggregation implementation as the first delivery is used. This package contains data preparation outputs, not model training, anomaly labels, model predictions, or evaluation results.

## Download and extraction

Download every `Alibaba_v2022_window2_partXX.zip` and extract them all into the SAME directory. They are independent ZIP archives; no binary concatenation or special multipart tool is needed. They collectively recreate one `agg/` directory. Every ZIP is below 400,000,000 bytes. Check download_index_window2.json for byte sizes and SHA-256 values.

## Contents

- 240 `agg/rt_240.parquet` … `agg/rt_479.parquet`: per-minute, per-service RT and call-rate aggregates, 3 minutes per source archive.
- 24 `agg/ms_24.parquet` … `agg/ms_47.parquet`: per-minute CPU/memory aggregates, 30 minutes per archive.
- 24 `agg/msnodes_24.parquet` … `agg/msnodes_47.parquet`: distinct service-to-node mappings across each 30-minute window; exact placement minutes are not retained.
- `agg/node_1.parquet`: minute, nodeid, node_cpu, node_mem. If this path is a directory it is a standard Parquet dataset split for transport; read normally with `pd.read_parquet("agg/node_1.parquet")`. All child files are required. Observed minute coverage: {summary['coverage_minutes']['node']} of 720. Missing source minute ranges: {quality['missing_node_ranges']}; no imputation is performed.
- `agg/cg_240.parquet`, `cg_300.parquet`, `cg_360.parquet`, `cg_420.parquet`: caller/callee/type graph aggregates from minutes 720–722, 900–902, 1080–1082, 1260–1262. These are four sampled windows, not continuous 12-hour call-graph coverage.

## Joining with the first delivery

The file indices do not collide with the first window. Copy the contents of both `agg/` folders into a common `agg/` folder to obtain RT/resource minutes 0–1439. The first delivery's node metrics omit minute 0; that remains missing. Ensure downstream builders use the actual global `minute` values rather than treating row indices as timestamps. Folder-style node Parquet datasets can be read by pandas/pyarrow at their conventional paths.

For previous-window host placement at the start of window 2, keep `msnodes_23.parquet` from window 1. For causal history at the boundary, read the permitted trailing data from window 1. Do not rename global timestamps to zero unless all streams and graph sample timing are shifted consistently.

## Important source data availability gaps

The files and global minute indices exist, but no positive provider-RPC RT is observed in these global minute ranges: {quality['zero_positive_provider_rt_ranges']}. Total affected minutes: {len(quality['zero_positive_provider_rt_minutes'])}. See minute_coverage_window2.csv and data_quality_window2.json. Zero positive provider RT is a data-availability limitation for the existing positive-RT panel/label definition; it is NOT evidence that services were healthy. No observations were manufactured or interpolated to hide this gap.

A separate node-metrics gap occurs in global minute ranges {quality['missing_node_ranges']}. Node metrics cover {quality['observed_node_minutes']} minutes, while RT/resource file timestamps cover 720 minutes. Missing node input features are a different issue from missing provider-RT outcomes; specify an input imputation/availability policy separately. Minutes with both a positive provider-RT observation somewhere in the source and node metrics: {quality['minutes_with_positive_provider_rt_and_node_metrics']}. This is a global availability count, not a guarantee of per-service completeness.

Before any new test scoring, freeze an explicit missing-data policy. Exclude prediction samples whose required future outcome window is unobserved instead of automatically labeling missing future RT as normal. A trailing baseline/history crossing a gap needs sufficient observed history or a predeclared reset/warm-up policy. Do not compress the time axis by deleting missing minutes and then treating adjacent rows as consecutive minutes.

The original 95% service-coverage filter may reject all candidates if a common outage lies in its fit window. Do not silently relax it after viewing test performance. For a prospective frozen-model test, keep the original service IDs and report eligible observed outcome coverage. Any independently justified adaptation of the evaluation/coverage policy must be fixed before scoring and reported.

## Aggregation definitions

For each paradigm p, `p_mcr` sums nonnegative normalized call rates, `p_rtw` sums rt*mcr, `p_rts` sums nonnegative RT, and `p_n` counts RT>0. Derive the MCR-weighted RT as p_rtw/p_mcr when the denominator is positive; an unweighted positive-RT mean is p_rts/p_n. `prpc_rtmax` is maximum provider-RPC RT. `n_inst` counts source rows, not distinct instance IDs. Resource `n_pod` counts non-null CPU rows, not distinct pod IDs. Duplicate rows are retained to preserve the original supplied aggregation semantics. Raw instance IDs are reduced by aggregation. CPU/memory sums are not whole-service percentages; the publisher's min-max-normalized call rates are not absolute requests per second.

As in the supplied script, negative/null RT/MCR values are clipped/filled to zero in the RT aggregates, and call-graph RT uses absolute value. Non-numeric call-graph RT is coerced to null. Malformed call-graph rows with incorrect field counts are excluded and their original records are retained in quarantine/ for audit. Excluded malformed rows in these four graph samples: {summary['quarantined_malformed_callgraph_rows']:,}. RT/resource/node malformed records cause errors rather than being silently skipped.

## Validation and reproducibility

All {summary['source_archives']} source archives completed successfully. RT/resource minute sets are exactly 720–1439. Source timestamp bounds, parsed input rows, original archive SHA-256, aggregate row counts, per-file SHA-256 and schema consistency were verified. Node coverage is reported separately above. Each resulting ZIP passed its CRC check.

The aggregation implementation was restored unchanged from the verified first-window preparation package (its SHA-256 is recorded in provenance_window2.json). The first-window equivalence checks against the original pandas implementation are included as prior_equivalence_check_window1.json; these are prior-window tests, not a claim that a new full pandas comparison was repeated on every second-window archive. Per-archive structural/time checks were performed on all second-window outputs.

Reproduction: install requirements_window2.txt, run `python run_window2.py`, then `python package_window2.py`. Successful raw archives are deleted only after atomic output writes and provenance recording; failed inputs are retained. The supplied Bash wrapper and original URL list are included for reference. Use run_window2.py for the audited streaming/quarantine workflow.

## Evaluation handoff

Preserve the frozen GRAF-v2 design and evaluation protocol before inspecting new test results. A frozen model trained/selected on window 1 and applied prospectively to window 2 tests temporal transfer; retraining and re-selecting within window 2 answers a different question and should be reported separately. Computing causal trailing baselines from newly observed past metrics is compatible with prospective use when specified in advance. The supplied experiment code used a hard-coded panel selection cutoff fit_end=450 for window 1. That value is in global minute units; using it unchanged on minutes 720+ yields an empty selection. For frozen prospective transfer, reuse the original service IDs and trained model. For a separately declared window-2 retraining experiment, use a training-only cutoff expressed in the correct global coordinates and keep array positions distinct from global timestamps. Service inclusion, model preprocessing, graph construction and hyperparameters must use only the allowed past/training information. Samples from later graph windows must not be used for earlier predictions. This delivery makes no claim about accuracy, statistical significance or anomaly ground truth.

## Size summary

{summary['original_compressed_bytes']/1e9:.3f} GB of compressed original archives ({summary['parsed_input_rows']:,} parsed input rows) were reduced to {summary['parquet_files']} Parquet files totaling {summary['aggregate_bytes']/1e9:.3f} GB.
'''
(ROOT/'README_WINDOW2.md').write_text(readme)
# Record source-code identity independently from changing source indices.
code_hashes={}
for name in ['fetch.py','fetch_original.py','fast_aggregate.py','run_window2.py','package_window2.py']:
 with (ROOT/name).open('rb') as f:code_hashes[name]=hashlib.file_digest(f,'sha256').hexdigest()
(ROOT/'provenance_window2.json').write_text(json.dumps({'first_window_preparation_zip_sha256':'cdcd610b72061fbf85dc4ba974490c1f010ae71fb2ba841143f73eeab80b30d0','code_sha256':code_hashes,'model_evaluation_performed':False},indent=2))
# Independent data ZIPs. Parquet is already Zstandard-compressed.
z=None;part=0;used=0;limit=380_000_000
for p in files:
 if p.stat().st_size>limit:raise RuntimeError(f'Single file exceeds transport target: {p}')
 if z is None or used+p.stat().st_size+1024>limit:
  if z:z.close()
  part+=1;z=zipfile.ZipFile(OUT/f'Alibaba_v2022_window2_part{part:02d}.zip','w',compression=zipfile.ZIP_STORED);used=0
 z.write(p,str(p.relative_to(ROOT)));used+=p.stat().st_size+1024
if z:z.close()
meta=['README_WINDOW2.md','summary_window2.json','archive_manifest_window2.json','provenance_window2.json','data_quality_window2.json','minute_coverage_window2.csv','audit_coverage.py','prior_equivalence_check_window1.json','fetch.py','fetch_original.py','fast_aggregate.py','run_window2.py','package_window2.py','prepare_trace_window2.sh','needed_archives_window2.txt','requirements_window2.txt','ALIBABA_OFFICIAL_README.md','progress.jsonl','failures.json']
with zipfile.ZipFile(OUT/'Alibaba_v2022_window2_preparation_and_report.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
 for name in meta:
  if (ROOT/name).exists():z.write(ROOT/name,name)
 for p in sorted((ROOT/'quarantine').glob('*.json')):z.write(p,'quarantine/'+p.name)
index=[]
for p in sorted(OUT.glob('*.zip')):
 assert p.stat().st_size<400_000_000
 with zipfile.ZipFile(p) as z:assert z.testzip() is None
 with p.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
 index.append({'file':p.name,'bytes':p.stat().st_size,'sha256':sha})
(OUT/'download_index_window2.json').write_text(json.dumps(index,indent=2));shutil.copy2(ROOT/'README_WINDOW2.md',OUT/'README_WINDOW2.md')
print(json.dumps({'summary':summary,'parts':index},indent=2))
