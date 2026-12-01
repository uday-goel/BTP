# AGENTS.md - Permanent project rules (v2)

Read this file at the start of **every phase**, before touching code or data.
These rules are permanent unless the project owner explicitly changes them in writing.

**Continuity:** All rules from `AGENTS_v1_frozen.md` that are not explicitly changed or superseded by this v2 document remain in force. Consult `AGENTS_v1_frozen.md` for the full v1 text.

## Project

Two-dataset semi-supervised (healthy-only) fault and anomaly detection in solar PV systems:
1. **Dataset 1: GPVS-Faults** (emulator-based, 10 kHz, IPPT/MPPT modes, lab benchmark).
2. **Dataset 2: FHC Twin-Plant** (real-world twin-plant installation, 30 s resolution, reference plant vs modified plant with physical and injected anomalies).

Phases 1-6 outputs are frozen and must remain fully reproducible. New work operates under Phases 7-15, producing outputs under new names and `results/v2/`.

The original notebook `Untitled0.ipynb` is a historical artifact and must remain untouched.

## 1. Dataset Contracts

### Dataset 1: GPVS-Faults
- 16 CSV files: `F0L` ... `F7L` (IPPT) and `F0M` ... `F7M` (MPPT) located in `data/raw/CSV_Files/` (accessed also via `data/raw/dataset1_gpvs/`).
- `F0` is healthy; `F1` ... `F7` are faults.
- 13 electrical features + `Time` column. Native sampling 10 kHz.
- Decimated to 1 kHz with Chebyshev Type I filter (order 8, 400 Hz cutoff, zero-phase). 100-sample windows, stride 10.
- Healthy split: 60/20/20 chronological with two 10-window buffer gaps dropped at split boundaries.
- Threshold $\tau = Q_{0.99}(\text{val})$.

### Dataset 2: FHC Twin-Plant
- 2 CSV files: `train.csv` (unmodified reference plant, 100% normal class 0, 72,000 rows) and `test.csv` (modified plant, 72,000 rows, 5.33% contamination, classes 0-9) located in `data/raw/dataset2_fhc/`.
- 14 columns: `timestamp, S1_A, S1_V, S2_A, S2_V, S3_A, S3_V, S4_A, S4_V, SolRad, T_o, W_Dir, W_Speed, anomaly_class`.
- 30 s sampling interval. Timestamps contain two multi-day gaps. **No window may span a timestamp gap larger than 30 s.**
- In `train.csv`, `S1_V == S2_V` and `S3_V == S4_V` in 100% of rows (deduplicate voltage is a configurable option).
- All training and threshold selection must come exclusively from `train.csv`. `test.csv` has no fault-free split.

## 2. Healthy-Only Training (Non-Negotiable)

Models are trained **ONLY on healthy data** (`F0` in Dataset 1, `train.csv` in Dataset 2).

Fault files (`F1` ... `F7`) and `test.csv` labels are **NEVER** used for:
- training or fine-tuning,
- fitting scalers, encoders, or normalization statistics,
- choosing thresholds or decision rules,
- hyperparameter choices, early stopping, or model selection,
- feature selection, calibration, or any other modeling decision.

Labels are used **only inside final metric evaluation functions**. Labels are never inputs to any detector.

Every fitted transform must be fitted on healthy training data only (with calibration splits used for score statistics).

## 2a. Frozen Phases and Evaluation Label Convention (from v1, decided 2026-10-27)

Phase 1 and Phase 2 are frozen. Their code, preprocessing choices, and saved outputs are not changed by later phases; later work builds on them.

The final evaluation has two label views, in this order:

- **Primary: `whole_file`.** Every window of every fault file `F1`...`F7` is labelled faulty (1), and every healthy `F0` window is labelled healthy (0). This matches the reference paper's Fig. 4 labelling and the original notebook, and is the headline comparison.
- **Secondary: `time_resolved`.** `-1` before 7 s, `-2` for windows overlapping 7-8 s (dropped), `1` after 8 s. The secondary analysis is a within-run change test: pre-injection windows (end < 7 s, excluding the first 0.5 s) versus post-8 s windows of the *same* fault file. It is not a pooled healthy-versus-fault classifier metric.
- `F3M` has no post-injection data because it ends before 7 s. It is always reported as such and is never included in the post-injection change test.

Fault files remain evaluation-only. Neither label view may be used for training, fitting, threshold selection, or model selection.

## 3. What "Nothing Hard-Coded" Means Here (Verbatim)

1. No result number typed anywhere (code, tables, figures, text). Everything is read from saved CSV/JSON.
2. No threshold, window length, feature set, model, score type, smoothing, or seed chosen by looking at fault/anomaly labels of the evaluation data. Selection uses only healthy validation data and **synthetic anomalies injected into healthy validation data**.
3. No label column (`anomaly_class`, fault-file identity, injection time) is ever a model input. Labels are used only inside metric functions.
4. No best-seed picking. Report mean and SD over all seeds; a failed or degenerate seed is reported, not dropped.
5. No test-set statistics in any fitted transform (scaler, PCA, per-feature error stats, thresholds).
6. No special-casing of files, days, classes or timestamps in the pipeline.
7. Hyperparameter search spaces and selection criteria are written to a config file **before** any evaluation on labelled data and saved with the results.
8. Any design decision made while having seen fault results is listed in a `DISCLOSURES.md`.

## 4. Evaluation Protocols

### Dataset 2 (Primary New Work)
- **Protocol S (Strict, Headline)**:
  - Fit everything on `train.csv` only.
  - 3-way split: Train (~60%), Calibration (~20%), Threshold-Validation (~20%) by whole days, with gap windows removed.
  - Scaler, model weights, error statistics: train (and calibration for score statistics). Threshold: threshold-validation split only.
  - Model and hyperparameter selection: healthy validation reconstruction loss plus a synthetic-anomaly validation set (injected into validation days using Bradl recipes, isolated seeds, electrical channels only).
  - Test: `test.csv` evaluated once after full configuration is frozen and saved.
  - Score mapping: window scores mapped to point-level scores by averaging overlapping windows covering each timestamp.
- **Protocol R (Reference Replication, clearly labelled "optimistic, test-tuned")**:
  - Reproduces Bradl et al. selection rule (best PR-AUC over a predefined grid directly on test labels) without external TimeEval dependencies.
  - Reported in separate tables; never mixed with Protocol S.

### Dataset 1 (Re-use and Improve)
- Primary view: `whole_file`. Secondary view: within-run pre/post test.
- Healthy-test false-alarm rate shown beside every table.
- Port modeling choices developed on Dataset 2 to Dataset 1 with zero retuning on fault data.
- Shared codebase with dataset adapter; no pooling of incompatible datasets.

## 5. Source Layout and Notebook (from v1)

- **Do not delete or modify `Untitled0.ipynb`.**
- All new code lives in `src/` as `.py` files.
- `run_all.py` in the project root reruns the entire pipeline from raw data to final tables and figures.
- Use `pathlib` and paths relative to the project root. Do not use absolute paths that only work on one machine.
- Keep the pipeline runnable from a clean checkout after the dataset archive is placed in the project root.

## 6. Reproducibility, Seeds, and Version Control

- Set seeds everywhere: Python `random`, NumPy, and TensorFlow.
- Dataset 1 uses 3 seeds (0, 1, 2); Dataset 2 uses 5 seeds (0, 1, 2, 3, 4).
- Record seed, package versions, config hash, and wall-clock time with every result row.
- `git_commit`: recorded as `"none"` in metadata if not inside a git repository (do not initialize a repository without explicit user instructions).
- Avoid unseeded shuffling or initialization.

## 7. Honest Reporting (from v1, Section 7)

- Report bad, null, or surprising results honestly.
- Do not tune anything to improve fault-detection numbers.
- Do not hide failed seeds, degenerate baselines, or results that contradict the hypothesis.
- Clearly separate descriptive dataset statistics from model evaluation.

## 8. Windows Compatibility and Tooling

- Platform: Windows. Pure Python and PowerShell commands only.
- Paths: use `pathlib.Path`, never hard-coded path strings.
- Console output: plain ASCII only (no unencoded Unicode symbols).
- Libraries: strictly adhere to `requirements.txt`. No new external packages without gate approval.

## 9. Final Reporting and Model Variants

- In Dataset 1 tables, the deep model appears as two variants: `Proposed (plain)` and `Proposed (featnorm)` alongside healthy false-alarm rates.
- The healthy false-alarm rate (or false alarms per healthy day) must accompany every performance metric.
- Noise robustness (Gaussian sensor noise at 0, 1, 2, 5, 10% std) and ablations are un-skipped.

## 10. Directory Conventions (from v1, Section 10)

- `src/` - all pipeline code.
- `results/` - frozen outputs from Phases 1-6.
- `results/v2/` - outputs for Phases 7-15.
- `figures/` - generated figures (PDF/PNG).
- `models/` - trained model checkpoints.
- `data/raw/` - extracted raw CSVs; never edit raw data.
- `STATUS.md` - chronological phase log.
- `results/summary.md` - chronological summary report.

## 11. Phase Summary Report Format (from v1, Section 11)

After finishing **every** phase, update `results/summary.md`. Never overwrite earlier sections; append a new section for the phase. Each section must use this format:

```
## Phase N: <title>   (date and time)
What was done: 3 to 6 plain-language sentences for a non-ML reader.
Files created or changed: list with one-line purpose each.
Key numbers: a simple markdown table with the important values, all read from saved csv/json files or printed by code (never typed from memory).
Checks passed: bullet list (e.g. no NaN, scaler fitted on train only, no overlap between splits).
Problems or warnings: anything unexpected, or "none".
Decision needed from me: yes/no, and what.
Next phase: one line.
```

Also append the same short entry to `STATUS.md`. The summary must be created even if the phase had problems. If something failed, say exactly what failed.

## 12. Claim Rule (Replaces v1 Section 13)

- Report all results, including null and negative ones. Never hide a failed seed, a weak baseline, or a result that contradicts the hypothesis.
- A statement that a model "outperforms" another is allowed only if it holds under **Protocol S**, across all seeds, with a paired bootstrap interval that excludes zero, **and** the healthy false-alarm rate (or false alarms per day) is shown and not worse. Otherwise use descriptive wording ("reaches", "does not exceed").
- Comparisons with Bradl et al. must state that their numbers are test-tuned (Protocol R is the fair comparison, Protocol S is the honest one). Comparisons with Harrou et al. and Patel et al. must state that protocols and datasets differ.
- Do not tune anything to reach or beat a reference number.

