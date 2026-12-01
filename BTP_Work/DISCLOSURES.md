# DISCLOSURES.md - Prior Exposure and Design Disclosures

This document openly records all prior exposures, exploratory insights, and design choices made where evaluation data (specifically Dataset 1 fault files and reference literature) were previously inspected. In accordance with AGENTS.md v2 Section 3, all design decisions inheriting prior exposure are disclosed here.

Statements that cannot be verified from the uploaded files (code, results, notebooks, PDFs) are marked **[TO BE CONFIRMED BY OWNER]**. The project owner will complete or correct these before submission.

---

### 1. Dataset 1 (GPVS-Faults) Prior Exposure

1. **Exploratory Notebook (`Untitled0.ipynb`)**:
   - The original exploratory work developed and tested initial models on the GPVS-Faults dataset, inspecting both healthy (`F0`) and fault (`F1`-`F7`) recordings.
   - Architectural parameters for the TCN-BiLSTM autoencoder (filter counts 32/32/64, kernel size 3, dilations 1/2/4, BiLSTM hidden dimensions 64/32, dropout 0.1) were established during this exploratory phase. These values are verifiable in `src/model.py`.
   - The sliding window configuration (100 samples = 100 ms at 1 kHz, stride 10 = 90% overlap) was adopted during exploratory work.

2. **Feature-Normalized Anomaly Score (`featnorm`)**:
   - **[TO BE CONFIRMED BY OWNER]** The motivation for the top-3 feature normalization error scoring function (why `featnorm` was designed, which fault types or channels motivated it, and whether the design was informed by seeing fault results before freezing) cannot be verified from the uploaded files. The project owner should confirm or correct this.
   - The validation false-alarm rate for `featnorm` in Phases 1-6 suffered from in-sample estimation because error statistics and the 99th-percentile threshold were computed on the same healthy validation window set. This limitation and its negative result (high healthy test FAR) are explicitly documented in `STATUS.md` Phase 4 and in `results/`. They motivate the strict 3-way split in Dataset 2 and cross-fitting in Dataset 1.

3. **Pre-Injection Distribution Shifts**:
   - Inspection of Dataset 1 found that every fault file deviates from the healthy recording prior to the nominal 7-8 s injection interval. This is documented in `results/`. The within-run change test protocol (comparing pre- vs post-injection windows within each fault file) is a secondary analysis that evaluates this directly.

---

### 2. Dataset 2 (FHC Twin-Plant) Prior Knowledge & Protocol Hygiene

1. **Reference Literature Exposure (Bradl et al. 2026)**:
   - The baseline anomaly recipes (dropout, scaling, spikes, stuck sensor, additive noise) and segment duration ranges (10-180 samples, plus 100-900 samples for long daytime current-reduction shading/tilt segments) were informed by the descriptions and segment durations in Bradl et al. Table 1.
   - We know in advance that Bradl et al. achieved high PR-AUC using Autoencoders and DAE by selecting hyperparameters directly on the test set. To prevent leakage, our headline evaluation is **Protocol S** (strictly tuned on healthy train + synthetic validation), while Bradl's test-tuned protocol is evaluated separately as **Protocol R (bounded replication)** (clearly labeled as optimistic and test-tuned).

2. **Zero Peeking at Test Labels During Modeling**:
   - All models, feature extractors, scalers, and thresholds for Dataset 2 are developed exclusively on `train.csv` and synthetic anomalies injected into validation days.
   - `test.csv` labels are never accessed during model development, hyperparameter tuning, or threshold selection.

3. **B2 Balanced Synthetic Selection Criterion (Post-Phase 10 Validation Amendment)**:
   - After observing Phase 10 validation results (never `test.csv`), we noticed the synthetic mix (85% sensor-type anomalies vs 15% physical current-reduction anomalies) favored sensor-fault detectors.
   - To avoid biasing model selection toward sensor faults, we updated `configs/d2_selection_criteria.json` to use `balanced_group_pr_auc_mean = 0.5 * mean(sensor_group PR-AUC) + 0.5 * mean(physical_group PR-AUC)` where `sensor_group = {dropout, scale, spike, stuck, noise}` and `physical_group = {current_dip, daytime_shading_tilt}`. This change was informed solely by synthetic validation results.

---

### 3. Hardware & Reference Literature Disclosures

1. **Harrou et al. 2026**:
   - Uses single-sample (10 kHz) whole-file labeling on GPVS-Faults. Our window-level (1 kHz, 100-sample window) protocol is structurally distinct and addresses temporal dynamics rather than instantaneous static point anomalies.

2. **Patel et al. 2026**:
   - Evaluates a supervised multi-class classifier on proprietary OPAL-RT + Raspberry Pi data (not Dataset 2). It provides no reproducible baseline for our semi-supervised setting, but informs our evaluation of 5% Gaussian noise robustness and computational latency benchmarking.
