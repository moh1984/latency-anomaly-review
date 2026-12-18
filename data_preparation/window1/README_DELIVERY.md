# Alibaba Microservices v2022 — 12-hour aggregated real trace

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

Malformed call-graph rows excluded: 12,650; their original records are included in quarantine/.

The optimized streaming implementation was compared with the supplied pandas aggregation on both original index-0 archives: all keys matched, numeric arrays passed rtol=1e-10 and atol=1e-10 comparison, and the service-node mappings matched. Floating-point summation order may produce small rounding differences; see equivalence_check.json. The call-graph aggregation was also compared against the supplied script on the original index-0 call-graph archive. Node output schemas, preserved row count, and minute coverage were checked on the actual downloaded node data.

## Evaluation precautions

This delivery does not establish that a 12-hour trace is sufficient for a publication or that a proposed model improves on any baseline. Fit service selection, normalization, thresholds, imputation, and graph construction using the permitted training/past windows only. Do not merge graph samples from future/test windows into a graph used for training or earlier predictions. Treat the 30-minute service-node mapping as a window-level mapping; exact deployment-time causality cannot be recovered from it. No anomaly ground-truth labels are supplied here. Any anomaly labels constructed downstream must be clearly described as derived labels.

## Size

269 raw archives (47.981 GB compressed) were reduced to 299 Parquet files (2.566 GB). Each ZIP is smaller than 400,000,000 bytes.

## Reproducing the preparation

The companion preparation package includes the original submitted script, the corrected downloader, the streaming aggregation, orchestration, validation, source URL list, and pinned library versions. Run `python run_full.py` and then `python package_results.py` with pandas, numpy, pyarrow and polars installed. The process downloads real data, writes parquet files, records provenance, and deletes each successful raw download to bound disk use.
