# Frozen A1 files: recorded SHA-256 values

The evaluation was frozen on 21 November 2026 (16:18, UTC+3) and amended (A1) at 16:53, before any window-2 scoring.
The twelve A1 files were `build_panel_fixed.py`, `common.py`, `compare.py`, `features.py`, `fetch.py`, `graf_v2.py`,
`models_deep.py`, `run_experiments.py`, `run_retrain_w2.sh`, `run_transfer.sh`, `PROTOCOL.md` and
`PROTOCOL_AMENDMENT_A1.md`. Their SHA-256 values, as recorded in the project log (Section 9.7), are in
`SHA256SUMS_A1_recorded.txt`.

The files themselves were not retained and are not part of this deposit, so the values cannot be checked against
them. Two of them are identical to files in `../development_code/code/`: `features.py` and `fetch.py`
(`fetch.py` is also `../data_preparation/*/fetch_original.py`). The results do not depend on these files being
available: every number in the comparison files is recomputed from the deposited predictions
(see `../verification/`).
