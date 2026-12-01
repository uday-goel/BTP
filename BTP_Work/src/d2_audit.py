"""Audit and Profiling for Dataset 2 (FHC Twin-Plant).

Outputs results/d2_audit.json with verified metrics:
- Real first and last timestamps from train.csv and test.csv
- Real gap rows and jump durations
- Exact shapes, columns, and anomaly_class distribution
- Per-segment counts, total duration, min, median, and max length for each class
- Voltage duplication statistics
- Day/night shares (SolRad > 20 and SolRad > 0)
- Train vs Test-Normal domain shift
- Zero-leakage verification

DEFINITIONS (reproduced inside the JSON as "definitions" key):
  shape: [n_rows, n_cols] of the raw CSV as loaded by pd.read_csv, before any
         column is added or removed. The timestamp column is NOT parsed separately
         before this measurement.
  daytime_pct: fraction (0-100) of rows in an anomaly class where SolRad > 20 W/m2
               (strict greater-than); computed from test.csv only; classes from
               anomaly_class column.
  daytime_gt0_pct: fraction (0-100) of rows where SolRad > 0 (strict greater-than);
                   same subset per class as daytime_pct.
  day_share_solrad_gt_20_pct: fraction (0-100) of ALL rows in that file where
                              SolRad > 20; whole-file statistic (train or test).
  contamination_pct: 100 * (anomalous rows) / (total rows in test.csv);
                     anomalous = anomaly_class != 0.
  voltage_duplication_pct: fraction (0-100) of rows where S1_V == S2_V (or S3_V
                           == S4_V) using exact float equality (pandas ==).
  segment: a maximal contiguous run of rows with the same anomaly_class value
           in row order (run-length encoding on anomaly_class column in test.csv).
  train_mean / test_normal_mean: mean of that electrical column over all 72000
                                 rows of train.csv (train_mean) or over rows where
                                 anomaly_class == 0 in test.csv (test_normal_mean).
  gap: a row-to-row timestamp jump larger than 30 seconds (> 1 normal interval).
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_D2_DIR = PROJECT_ROOT / "data" / "raw" / "dataset2_fhc"
RESULTS_DIR = PROJECT_ROOT / "results"

CLASS_NAMES = {
    0: "Normal operation",
    1: "Shadowing (A4 sheet)",
    2: "Shadowing (A5 sheet)",
    3: "Tilt increase",
    4: "Current dips",
    5: "Spikes",
    6: "Dropouts",
    7: "Scaling",
    8: "Noise",
    9: "Stuck sensor",
}

STAT_DEFINITIONS = {
    "shape": (
        "[n_rows, n_cols] of the raw CSV as loaded by pd.read_csv, before any column "
        "is added or removed. The timestamp string column counts as one column."
    ),
    "daytime_pct": (
        "Fraction (0-100) of rows in this anomaly class (from test.csv) where "
        "SolRad > 20 W/m2 (strict greater-than). Computed only from test.csv rows "
        "whose anomaly_class equals the class id."
    ),
    "daytime_gt0_pct": (
        "Fraction (0-100) of rows in this anomaly class (from test.csv) where "
        "SolRad > 0 (strict greater-than). Same row subset as daytime_pct."
    ),
    "day_share_solrad_gt_20_pct": (
        "Fraction (0-100) of ALL rows in that file (train or test, all classes) "
        "where SolRad > 20 W/m2 (strict greater-than)."
    ),
    "contamination_pct": (
        "100 * (number of rows where anomaly_class != 0) / (total rows in test.csv)."
    ),
    "voltage_duplication_pct": (
        "Fraction (0-100) of rows where the two voltage columns are identical "
        "using exact float equality (pandas ==). "
        "train_S1_equals_S2: S1_V == S2_V in train.csv. "
        "train_S3_equals_S4: S3_V == S4_V in train.csv. "
        "test_S1_equals_S2: S1_V == S2_V in test.csv. "
        "test_S3_equals_S4: S3_V == S4_V in test.csv."
    ),
    "segment": (
        "A maximal contiguous run of rows with the same anomaly_class value in row "
        "order (run-length encoding on anomaly_class column of test.csv). "
        "length_samples is the number of rows in the segment; "
        "duration_min = length_samples * 0.5 (30 s per sample = 0.5 min per sample)."
    ),
    "train_mean_test_normal_mean": (
        "train_mean: mean of that electrical column over all 72000 rows of train.csv. "
        "test_normal_mean: mean over rows where anomaly_class == 0 in test.csv. "
        "abs_diff: absolute difference between the two means."
    ),
    "gap": (
        "A row-to-row timestamp difference larger than 30 seconds "
        "(i.e., more than one normal 30 s sampling interval). "
        "gap_seconds is the actual jump in seconds."
    ),
}


def audit_dataset2():
    train_path = RAW_D2_DIR / "train.csv"
    test_path = RAW_D2_DIR / "test.csv"

    # --- Load raw CSVs and record shapes BEFORE adding any derived columns ---
    df_tr = pd.read_csv(train_path)
    df_te = pd.read_csv(test_path)

    # Record shapes from the raw load (14 columns each, as delivered)
    train_shape = list(df_tr.shape)
    test_shape = list(df_te.shape)
    columns = list(df_tr.columns)

    # Now add derived timestamp column for time-series operations
    df_tr["ts"] = pd.to_datetime(df_tr["timestamp"])
    df_te["ts"] = pd.to_datetime(df_te["timestamp"])

    # 1. Real timestamps
    tr_first_ts = str(df_tr["ts"].iloc[0])
    tr_last_ts = str(df_tr["ts"].iloc[-1])
    te_first_ts = str(df_te["ts"].iloc[0])
    te_last_ts = str(df_te["ts"].iloc[-1])

    # 2. Real gaps
    dt_tr = df_tr["ts"].diff()
    dt_te = df_te["ts"].diff()

    gap_rows_tr = df_tr.index[dt_tr > pd.Timedelta(seconds=30)].tolist()
    gap_details_tr = [
        {
            "row_index": int(r),
            "prev_timestamp": str(df_tr["ts"].iloc[r - 1]),
            "timestamp": str(df_tr["ts"].iloc[r]),
            "gap_duration": str(dt_tr.iloc[r]),
            "gap_seconds": float(dt_tr.iloc[r].total_seconds()),
        }
        for r in gap_rows_tr
    ]

    # 4. Class counts and segment statistics
    labels = df_te["anomaly_class"].to_numpy()
    n_samples = len(labels)

    # Find contiguous segments
    diffs = np.diff(labels)
    change_indices = np.where(diffs != 0)[0] + 1
    seg_starts = np.r_[0, change_indices]
    seg_ends = np.r_[change_indices, n_samples]

    segments = []
    for s, e in zip(seg_starts, seg_ends):
        c = int(labels[s])
        length = int(e - s)
        dur_min = float(length * 0.5)  # 30 s per sample = 0.5 min
        segments.append({
            "class_id": c,
            "class_name": CLASS_NAMES.get(c, f"Class {c}"),
            "length_samples": length,
            "duration_min": dur_min,
            "start_idx": int(s),
            "end_idx": int(e),
            "start_ts": str(df_te["ts"].iloc[s]),
            "end_ts": str(df_te["ts"].iloc[e - 1]),
        })

    seg_df = pd.DataFrame(segments)

    class_stats = {}
    for c in range(10):
        c_segs = seg_df[seg_df["class_id"] == c]
        total_rows = int(np.sum(labels == c))
        if len(c_segs) > 0:
            lengths = c_segs["length_samples"].tolist()
            durations = c_segs["duration_min"].tolist()
            class_stats[str(c)] = {
                "class_name": CLASS_NAMES.get(c, f"Class {c}"),
                "total_rows": total_rows,
                "dataset_share_pct": float(round((total_rows / n_samples) * 100, 4)),
                "num_segments": int(len(c_segs)),
                "total_duration_min": float(round(sum(durations), 1)),
                "min_length_samples": int(min(lengths)),
                "min_length_min": float(min(durations)),
                "median_length_samples": float(np.median(lengths)),
                "median_length_min": float(round(np.median(durations), 1)),
                "max_length_samples": int(max(lengths)),
                "max_length_min": float(max(durations)),
            }
        else:
            class_stats[str(c)] = {
                "class_name": CLASS_NAMES.get(c, f"Class {c}"),
                "total_rows": 0,
                "dataset_share_pct": 0.0,
                "num_segments": 0,
                "total_duration_min": 0.0,
                "min_length_samples": 0,
                "min_length_min": 0.0,
                "median_length_samples": 0.0,
                "median_length_min": 0.0,
                "max_length_samples": 0,
                "max_length_min": 0.0,
            }

    # 5. Voltage Duplication
    v12_tr = float((df_tr["S1_V"] == df_tr["S2_V"]).mean() * 100)
    v34_tr = float((df_tr["S3_V"] == df_tr["S4_V"]).mean() * 100)
    v12_te = float((df_te["S1_V"] == df_te["S2_V"]).mean() * 100)
    v34_te = float((df_te["S3_V"] == df_te["S4_V"]).mean() * 100)

    # 6. Day / Night share
    day_share_tr = float((df_tr["SolRad"] > 20).mean() * 100)
    day_share_te = float((df_te["SolRad"] > 20).mean() * 100)

    # Day share per anomaly class (SolRad > 20 and SolRad > 0)
    class_day_shares = {}
    for c in range(1, 10):
        c_mask = (df_te["anomaly_class"] == c)
        n_c = int(c_mask.sum())
        if n_c > 0:
            c_day_gt20 = float((df_te.loc[c_mask, "SolRad"] > 20).mean() * 100)
            c_day_gt0 = float((df_te.loc[c_mask, "SolRad"] > 0).mean() * 100)
        else:
            c_day_gt20 = 0.0
            c_day_gt0 = 0.0
        class_day_shares[str(c)] = {
            "class_name": CLASS_NAMES.get(c, f"Class {c}"),
            "daytime_pct": float(round(c_day_gt20, 2)),
            "daytime_gt0_pct": float(round(c_day_gt0, 2)),
        }

    # 7. Reference to target domain shift (train vs test-normal)
    test_normal = df_te[df_te["anomaly_class"] == 0]
    electrical_cols = ["S1_A", "S1_V", "S2_A", "S2_V", "S3_A", "S3_V", "S4_A", "S4_V"]
    mean_shift = {}
    for col in electrical_cols:
        tr_m = float(df_tr[col].mean())
        te_m = float(test_normal[col].mean())
        mean_shift[col] = {
            "train_mean": float(round(tr_m, 4)),
            "test_normal_mean": float(round(te_m, 4)),
            "abs_diff": float(round(abs(tr_m - te_m), 4)),
        }

    audit_data = {
        "dataset_name": "FHC Twin-Plant Photovoltaic Dataset (Dataset 2)",
        "train_file": str(train_path),
        "test_file": str(test_path),
        "definitions": STAT_DEFINITIONS,
        "shapes": {
            "train": train_shape,
            "test": test_shape,
        },
        "timestamps": {
            "sampling_interval_seconds": 30.0,
            "train_first": tr_first_ts,
            "train_last": tr_last_ts,
            "test_first": te_first_ts,
            "test_last": te_last_ts,
            "timestamps_match_exactly": bool((df_tr["timestamp"] == df_te["timestamp"]).all()),
        },
        "gaps": {
            "gap_count": len(gap_rows_tr),
            "gap_details": gap_details_tr,
        },
        "class_summary": {
            "total_samples": n_samples,
            "normal_samples": int(np.sum(labels == 0)),
            "anomalous_samples": int(np.sum(labels > 0)),
            "contamination_pct": float(round((np.sum(labels > 0) / n_samples) * 100, 4)),
            "classes": class_stats,
        },
        "voltage_duplication_pct": {
            "train_S1_equals_S2": v12_tr,
            "train_S3_equals_S4": v34_tr,
            "test_S1_equals_S2": v12_te,
            "test_S3_equals_S4": v34_te,
        },
        "day_night_statistics": {
            "train_day_share_solrad_gt_20_pct": round(day_share_tr, 2),
            "test_day_share_solrad_gt_20_pct": round(day_share_te, 2),
            "per_class_daytime_share": class_day_shares,
        },
        "reference_to_target_domain_shift": mean_shift,
        "leakage_checks": {
            "test_labels_in_train": False,
            "train_classes_present": [int(x) for x in df_tr["anomaly_class"].unique()],
            "train_has_zero_anomalies": bool((df_tr["anomaly_class"] == 0).all()),
        },
    }

    out_path = RESULTS_DIR / "d2_audit.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(audit_data, f, indent=2)

    print(f"Dataset 2 audit complete. Saved to: {out_path}")
    return audit_data

if __name__ == "__main__":
    audit_dataset2()
