# Alibaba Microservices v2022 — second 12-hour window

Real production-trace aggregates for global minutes 720–1439 inclusive (hours 12–24 of trace day 0). Indices and timestamps are NOT reset. The same streaming aggregation implementation as the first delivery is used. This package contains data preparation outputs, not model training, anomaly labels, model predictions, or evaluation results.

## Download and extraction

Download every `Alibaba_v2022_window2_partXX.zip` and extract them all into the SAME directory. They are independent ZIP archives; no binary concatenation or special multipart tool is needed. They collectively recreate one `agg/` directory. Every ZIP is below 400,000,000 bytes. Check download_index_window2.json for byte sizes and SHA-256 values.

## Contents

- 240 `agg/rt_240.parquet` … `agg/rt_479.parquet`: per-minute, per-service RT and call-rate aggregates, 3 minutes per source archive.
- 24 `agg/ms_24.parquet` … `agg/ms_47.parquet`: per-minute CPU/memory aggregates, 30 minutes per archive.
- 24 `agg/msnodes_24.parquet` … `agg/msnodes_47.parquet`: distinct service-to-node mappings across each 30-minute window; exact placement minutes are not retained.
- `agg/node_1.parquet`: minute, nodeid, node_cpu, node_mem. If this path is a directory it is a standard Parquet dataset split for transport; read normally with `pd.read_parquet("agg/node_1.parquet")`. All child files are required. Observed minute coverage: 660 of 720. Missing source minute ranges: [[1320, 1379]]; no imputation is performed.
- `agg/cg_240.parquet`, `cg_300.parquet`, `cg_360.parquet`, `cg_420.parquet`: caller/callee/type graph aggregates from minutes 720–722, 900–902, 1080–1082, 1260–1262. These are four sampled windows, not continuous 12-hour call-graph coverage.

## Joining with the first delivery

The file indices do not collide with the first window. Copy the contents of both `agg/` folders into a common `agg/` folder to obtain RT/resource minutes 0–1439. The first delivery's node metrics omit minute 0; that remains missing. Ensure downstream builders use the actual global `minute` values rather than treating row indices as timestamps. Folder-style node Parquet datasets can be read by pandas/pyarrow at their conventional paths.

For previous-window host placement at the start of window 2, keep `msnodes_23.parquet` from window 1. For causal history at the boundary, read the permitted trailing data from window 1. Do not rename global timestamps to zero unless all streams and graph sample timing are shifted consistently.

## Important source data availability gaps

The files and global minute indices exist, but no positive provider-RPC RT is observed in these global minute ranges: [[1080, 1139]]. Total affected minutes: 60. See minute_coverage_window2.csv and data_quality_window2.json. Zero positive provider RT is a data-availability limitation for the existing positive-RT panel/label definition; it is NOT evidence that services were healthy. No observations were manufactured or interpolated to hide this gap.

A separate node-metrics gap occurs in global minute ranges [[1320, 1379]]. Node metrics cover 660 minutes, while RT/resource file timestamps cover 720 minutes. Missing node input features are a different issue from missing provider-RT outcomes; specify an input imputation/availability policy separately. Minutes with both a positive provider-RT observation somewhere in the source and node metrics: 600. This is a global availability count, not a guarantee of per-service completeness.

Before any new test scoring, freeze an explicit missing-data policy. Exclude prediction samples whose required future outcome window is unobserved instead of automatically labeling missing future RT as normal. A trailing baseline/history crossing a gap needs sufficient observed history or a predeclared reset/warm-up policy. Do not compress the time axis by deleting missing minutes and then treating adjacent rows as consecutive minutes.

The original 95% service-coverage filter may reject all candidates if a common outage lies in its fit window. Do not silently relax it after viewing test performance. For a prospective frozen-model test, keep the original service IDs and report eligible observed outcome coverage. Any independently justified adaptation of the evaluation/coverage policy must be fixed before scoring and reported.

## Aggregation definitions

For each paradigm p, `p_mcr` sums nonnegative normalized call rates, `p_rtw` sums rt*mcr, `p_rts` sums nonnegative RT, and `p_n` counts RT>0. Derive the MCR-weighted RT as p_rtw/p_mcr when the denominator is positive; an unweighted positive-RT mean is p_rts/p_n. `prpc_rtmax` is maximum provider-RPC RT. `n_inst` counts source rows, not distinct instance IDs. Resource `n_pod` counts non-null CPU rows, not distinct pod IDs. Duplicate rows are retained to preserve the original supplied aggregation semantics. Raw instance IDs are reduced by aggregation. CPU/memory sums are not whole-service percentages; the publisher's min-max-normalized call rates are not absolute requests per second.

As in the supplied script, negative/null RT/MCR values are clipped/filled to zero in the RT aggregates, and call-graph RT uses absolute value. Non-numeric call-graph RT is coerced to null. Malformed call-graph rows with incorrect field counts are excluded and their original records are retained in quarantine/ for audit. Excluded malformed rows in these four graph samples: 36,604. RT/resource/node malformed records cause errors rather than being silently skipped.

## Validation and reproducibility

All 269 source archives completed successfully. RT/resource minute sets are exactly 720–1439. Source timestamp bounds, parsed input rows, original archive SHA-256, aggregate row counts, per-file SHA-256 and schema consistency were verified. Node coverage is reported separately above. Each resulting ZIP passed its CRC check.

The aggregation implementation was restored unchanged from the verified first-window preparation package (its SHA-256 is recorded in provenance_window2.json). The first-window equivalence checks against the original pandas implementation are included as prior_equivalence_check_window1.json; these are prior-window tests, not a claim that a new full pandas comparison was repeated on every second-window archive. Per-archive structural/time checks were performed on all second-window outputs.

Reproduction: install requirements_window2.txt, run `python run_window2.py`, then `python package_window2.py`. Successful raw archives are deleted only after atomic output writes and provenance recording; failed inputs are retained. The supplied Bash wrapper and original URL list are included for reference. Use run_window2.py for the audited streaming/quarantine workflow.

## Evaluation handoff

Preserve the frozen GRAF-v2 design and evaluation protocol before inspecting new test results. A frozen model trained/selected on window 1 and applied prospectively to window 2 tests temporal transfer; retraining and re-selecting within window 2 answers a different question and should be reported separately. Computing causal trailing baselines from newly observed past metrics is compatible with prospective use when specified in advance. The supplied experiment code used a hard-coded panel selection cutoff fit_end=450 for window 1. That value is in global minute units; using it unchanged on minutes 720+ yields an empty selection. For frozen prospective transfer, reuse the original service IDs and trained model. For a separately declared window-2 retraining experiment, use a training-only cutoff expressed in the correct global coordinates and keep array positions distinct from global timestamps. Service inclusion, model preprocessing, graph construction and hyperparameters must use only the allowed past/training information. Samples from later graph windows must not be used for earlier predictions. This delivery makes no claim about accuracy, statistical significance or anomaly ground truth.

## Size summary

45.790 GB of compressed original archives (2,203,405,228 parsed input rows) were reduced to 298 Parquet files totaling 2.523 GB.
