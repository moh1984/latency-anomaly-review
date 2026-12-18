# GRAF-v2 reproduction package (anonymized copy for peer review)

This copy is prepared for double-anonymous review: it contains no author names or affiliations, and local times are given as UTC+3. It is otherwise identical to the reproduction package that will be made public in a GitHub repository on acceptance.

Reproduction materials for *Forecasting Microservice Latency Anomalies under Temporal Transfer: A Frozen-Protocol
Evaluation on the Alibaba v2022 Production Trace*. With the prediction archives, every AP, F1, precision, recall and
bootstrap interval reported in the paper can be recomputed exactly without retraining.

## Contents

| Item | Content |
|---|---|
| `GRAF_A1_predictions_H1.zip`, `GRAF_A1_predictions_common_H5.zip`, `GRAF_A1_predictions_H10.zip` | In `prediction_archives/`, split into parts of 20 MB because GitHub limits the size of files uploaded through the browser (rejoin them as shown below). Per-method and per-seed scores (window-1 validation and test, window 2), labels, evaluable masks, global minutes, service indices, the nine comparison files and `recompute_from_predictions.py`. Extract all three into one folder, `predictions/`; `predictions/README_PREDICTIONS.md` describes the files. |
| `verification/` | Recomputation of the nine comparison files (16-17 Dec 2026), the comparison with the shipped files, and the scripts to repeat it. |
| `data_preparation/window1/`, `data_preparation/window2/` | How the public trace was downloaded and aggregated: scripts, source-archive lists, manifests with source SHA-256 values, coverage and equivalence checks, library versions. |
| `development_code/` | Snapshot of the development code and window-1 results **before** the freeze (GRAF-v1/v2 development, including `results_data.json`, the source of Supplementary Table S3). It is not the frozen code. The review copy makes local working-directory paths configurable for portability and omits the local creator metadata from the project-log generator. Set `GRAF_WORK_ROOT` to the working directory containing `data/` and `results/` (default: `~/graf_work`). These packaging edits do not alter the shipped predictions, reported results, or recorded frozen A1 hashes. |
| `frozen_A1_hashes/` | The SHA-256 values recorded for the twelve frozen A1 files (code, protocol, amendment). The files themselves were not retained. |
| `SHA256SUMS` | Hashes of every file in this package and of the three prediction archives. |

## Rejoining the prediction archives

The three prediction archives are stored in `prediction_archives/` as numbered parts (`.part00`, `.part01`, ...).
Rejoin each archive before extracting it, then check it against `SHA256SUMS`.

Linux or macOS:

    cd prediction_archives
    for f in GRAF_A1_predictions_H1 GRAF_A1_predictions_common_H5 GRAF_A1_predictions_H10; do cat $f.zip.part* > $f.zip; done
    cd ..
    sha256sum -c SHA256SUMS        # on macOS: shasum -a 256 -c SHA256SUMS

Windows (Command Prompt):

    cd prediction_archives
    copy /b GRAF_A1_predictions_H1.zip.part00+GRAF_A1_predictions_H1.zip.part01+GRAF_A1_predictions_H1.zip.part02+GRAF_A1_predictions_H1.zip.part03+GRAF_A1_predictions_H1.zip.part04+GRAF_A1_predictions_H1.zip.part05 GRAF_A1_predictions_H1.zip
    copy /b GRAF_A1_predictions_common_H5.zip.part00+GRAF_A1_predictions_common_H5.zip.part01+GRAF_A1_predictions_common_H5.zip.part02+GRAF_A1_predictions_common_H5.zip.part03+GRAF_A1_predictions_common_H5.zip.part04+GRAF_A1_predictions_common_H5.zip.part05 GRAF_A1_predictions_common_H5.zip
    copy /b GRAF_A1_predictions_H10.zip.part00+GRAF_A1_predictions_H10.zip.part01+GRAF_A1_predictions_H10.zip.part02+GRAF_A1_predictions_H10.zip.part03+GRAF_A1_predictions_H10.zip.part04 GRAF_A1_predictions_H10.zip
    certutil -hashfile GRAF_A1_predictions_H1.zip SHA256

## Recomputing the results

    pip install numpy scikit-learn
    unzip prediction_archives/GRAF_A1_predictions_H1.zip -d predictions
    unzip prediction_archives/GRAF_A1_predictions_common_H5.zip -d predictions
    unzip prediction_archives/GRAF_A1_predictions_H10.zip -d predictions
    bash verification/run_all_recompute.sh

The script recomputes window 2 at H = 1, 5 and 10, the window-1 test at H = 1, 5 and 10, and the sensitivity analyses
S1, S2 and S3 at H = 5 (1,000 bootstrap replicates each; about 3 minutes per file on two CPU cores). It then compares
all 126 numerical fields of each output with the shipped `compare_*.json` file.

Result of the check run on 16-17 Dec 2026 (Python 3.13, numpy 2.5.3, scikit-learn 1.9.1): all nine files identical,
maximum absolute difference 0 (`verification/recompute_vs_shipped.txt`).

Onset recall, lead time and the fresh-versus-recurring analysis need the full panel and are not recomputed by
`recompute_from_predictions.py`.

## Source data

Alibaba cluster-trace-microservices-v2022, <https://github.com/alibaba/clusterdata/tree/master/cluster-trace-microservices-v2022>.
Window 1 (minutes 0-719): 269 archives, 47.98 GB compressed, 2.52 billion rows. Window 2 (minutes 720-1439):
269 archives, 45.79 GB, 2.20 billion rows. The aggregated Parquet files (about 2 x 2.5 GB) are not included;
`data_preparation/` rebuilds them from the public archives. Malformed call-graph rows that were excluded are counted
in the summaries; their original text is kept with the authors.

## Not included

- The frozen A1 files, which were not retained; only their recorded hashes are included, and two of them
  (`features.py`, `fetch.py`) are identical to files in `development_code/` (see `frozen_A1_hashes/README.md`).
- The aggregated trace and the panel (`panel.npz`).
- Fitted models, which were not saved.

[Authors: licence, citation and contact.]
