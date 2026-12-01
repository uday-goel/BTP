"""Dataset 2 (FHC Twin-Plant) pipeline: features, windowing, synthetic anomalies,
window-to-timestamp score mapping, cross-fitted threshold selection, and Phase 10 detectors.

Conforms to AGENTS.md v2 and Phase 9/10 amendments A1-A8:
- Never accesses test.csv (validation-only pipeline).
- Sets TF_ENABLE_ONEDNN_OPTS=0, TF_CPP_MIN_LOG_LEVEL=2, KERAS_HOME before importing TF,
  and calls tf.config.experimental.enable_op_determinism().
- Supports all 5 feature sets (including physics), window lengths {12, 30, 60},
  10-seed point-level synthetic validation (9001-9010), window_mean vs per_timestep_error
  mapping, and leave-one-day-out 5-fold cross-fitting over the 5 validation days.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("KERAS_HOME", str(PROJECT_ROOT / ".keras_cache"))

import hashlib  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import time  # noqa: E402
from typing import Any, Dict, List, Optional, Sequence, Tuple  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tensorflow as tf  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.covariance import EllipticEnvelope  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.ensemble import IsolationForest  # noqa: E402
from sklearn.metrics import average_precision_score, f1_score  # noqa: E402
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from src.d2_data import ELECTRICAL_CHANNELS, WEATHER_CHANNELS, partition_into_continuous_segments  # noqa: E402
from src.dataset_adapter import BaseAnomalyDetector, compute_physics_features  # noqa: E402
from src.model import tcn_residual_block  # noqa: E402

CONFIGS_DIR = PROJECT_ROOT / "configs"
RAW_D2_DIR = PROJECT_ROOT / "data" / "raw" / "dataset2_fhc"
CURRENT_CHANNELS = ["S1_A", "S2_A", "S3_A", "S4_A"]


def set_all_seeds(seed: int, enable_determinism: bool = True) -> None:
    """Set Python, NumPy, and TensorFlow seeds and enable op determinism."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    tf.keras.utils.set_random_seed(seed)
    if enable_determinism:
        tf.config.experimental.enable_op_determinism()


def compute_config_hash(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def load_configs() -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    splits = json.loads((CONFIGS_DIR / "d2_splits.json").read_text(encoding="utf-8"))
    spaces = json.loads((CONFIGS_DIR / "d2_search_spaces.json").read_text(encoding="utf-8"))
    criteria = json.loads((CONFIGS_DIR / "d2_selection_criteria.json").read_text(encoding="utf-8"))
    return splits, spaces, criteria


def load_d2_train_only() -> pd.DataFrame:
    """Load ONLY train.csv and verify zero anomalies."""
    train_path = RAW_D2_DIR / "train.csv"
    if not train_path.exists():
        raise FileNotFoundError(f"Missing {train_path}")
    df_tr = pd.read_csv(train_path)
    if not bool((df_tr["anomaly_class"] == 0).all()):
        raise RuntimeError("train.csv contains non-zero anomaly_class rows.")
    df_tr["timestamp"] = pd.to_datetime(df_tr["timestamp"])
    df_tr["_date_str"] = df_tr["timestamp"].dt.date.astype(str)
    return df_tr


def _extract_windows_with_indices(
    df_split_scaled: pd.DataFrame,
    feature_names: Sequence[str],
    window_length: int,
    stride: int,
    max_gap_seconds: float = 30.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract gap-aware windows and their exact (n_windows, window_length) local row indices.

    df_split_scaled must already be sorted by timestamp and have reset index 0..N-1.
    """
    df_work = df_split_scaled.copy()
    df_work["_local_idx"] = np.arange(len(df_work), dtype=np.int64)
    segments = partition_into_continuous_segments(df_work, max_gap_seconds=max_gap_seconds)

    xs: List[np.ndarray] = []
    idx_list: List[np.ndarray] = []
    for seg in segments:
        n_seg = len(seg)
        if n_seg < window_length:
            continue
        vals = seg[list(feature_names)].to_numpy(dtype=np.float32)
        loc_idx = seg["_local_idx"].to_numpy(dtype=np.int64)
        starts = np.arange(0, n_seg - window_length + 1, stride, dtype=np.int64)
        offsets = np.arange(window_length, dtype=np.int64)
        win_idx = starts[:, None] + offsets[None, :]
        xs.append(vals[win_idx])
        idx_list.append(loc_idx[win_idx])

    if not xs:
        return (
            np.empty((0, window_length, len(feature_names)), dtype=np.float32),
            np.empty((0, window_length), dtype=np.int64),
        )
    return np.concatenate(xs, axis=0), np.concatenate(idx_list, axis=0)


def prepare_split_bundle(
    df_tr_raw: pd.DataFrame,
    feature_set_name: str,
    window_length: int,
    splits_cfg: Dict[str, Any],
    spaces_cfg: Dict[str, Any],
    split_scheme: str = "chronological",
) -> Dict[str, Any]:
    """Build train/cal/val windows, train-only scaler, and raw val DataFrame for synthetic injection."""
    feature_names = list(spaces_cfg["feature_sets"][feature_set_name])
    stride_frac = float(spaces_cfg["stride_fraction"])
    stride = max(1, int(round(window_length * stride_frac)))
    max_gap = float(splits_cfg["max_gap_seconds"])
    split_spec = splits_cfg["splits"][split_scheme]

    df_work = df_tr_raw.copy()
    if feature_set_name == "physics":
        phys = compute_physics_features(df_work)
        for col in phys.columns:
            df_work[col] = phys[col]

    df_train_raw = (
        df_work[df_work["_date_str"].isin(set(split_spec["train_days"]))]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    df_cal_raw = (
        df_work[df_work["_date_str"].isin(set(split_spec["calibration_days"]))]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    df_val_raw = (
        df_work[df_work["_date_str"].isin(set(split_spec["val_days"]))]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    scaler = StandardScaler().fit(df_train_raw[feature_names].to_numpy(dtype=np.float64))

    def _scale_and_window(df_sub: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        df_s = df_sub.copy()
        df_s[feature_names] = scaler.transform(df_sub[feature_names].to_numpy(dtype=np.float64))
        return _extract_windows_with_indices(df_s, feature_names, window_length, stride, max_gap)

    train_X, train_row_idx = _scale_and_window(df_train_raw)
    cal_X, cal_row_idx = _scale_and_window(df_cal_raw)
    val_X, val_row_idx = _extract_windows_with_indices(
        df_val_raw.assign(**{
            c: vals for c, vals in zip(
                feature_names,
                scaler.transform(df_val_raw[feature_names].to_numpy(dtype=np.float64)).T,
            )
        }),
        feature_names,
        window_length,
        stride,
        max_gap,
    )

    return {
        "feature_set_name": feature_set_name,
        "feature_names": feature_names,
        "window_length": window_length,
        "stride": stride,
        "max_gap_seconds": max_gap,
        "scaler": scaler,
        "train_X": train_X,
        "train_row_idx": train_row_idx,
        "cal_X": cal_X,
        "cal_row_idx": cal_row_idx,
        "val_X": val_X,
        "val_row_idx": val_row_idx,
        "df_val_raw": df_tr_raw[df_tr_raw["_date_str"].isin(set(split_spec["val_days"]))]
        .sort_values("timestamp")
        .reset_index(drop=True),
        "val_days": list(split_spec["val_days"]),
    }


def generate_point_synthetic_val(
    df_val_raw: pd.DataFrame,
    feature_set_name: str,
    feature_names: Sequence[str],
    scaler: StandardScaler,
    window_length: int,
    stride: int,
    syn_spec: Dict[str, Any],
    seed: int,
    max_gap_seconds: float = 30.0,
) -> Dict[str, Any]:
    """Inject a priori synthetic anomalies on raw validation days, then featurize, scale, and window.

    Returns dict with syn_X, syn_row_idx, point_labels (len=len(df_val_raw)).
    """
    rng = np.random.default_rng(seed)
    df_syn = df_val_raw.copy().reset_index(drop=True)
    n_rows = len(df_syn)
    point_labels = np.zeros(n_rows, dtype=np.int8)
    point_type_names = np.full(n_rows, "normal", dtype=object)

    # Empirical std of raw electrical channels on clean validation days
    emp_std = {col: float(df_syn[col].std() + 1e-6) for col in ELECTRICAL_CHANNELS}
    solrad = df_syn["SolRad"].to_numpy(dtype=np.float64)

    target_anom_rows = int(round(n_rows * float(syn_spec["target_contamination_fraction"])))
    anom_types = syn_spec["anomaly_types"]
    type_names = list(anom_types.keys())
    proportions = np.array([float(anom_types[k]["proportion"]) for k in type_names], dtype=np.float64)
    proportions /= proportions.sum()

    # Contiguous segments in df_syn so synthetic segments don't jump across gaps
    dt = df_syn["timestamp"].diff().dt.total_seconds().fillna(30.0).to_numpy()
    gap_breaks = set(np.where(dt > max_gap_seconds)[0].tolist())

    occupied = np.zeros(n_rows, dtype=bool)
    injected_rows = 0
    attempts = 0
    max_attempts = 500

    while injected_rows < target_anom_rows and attempts < max_attempts:
        attempts += 1
        atype = str(rng.choice(type_names, p=proportions))
        spec = anom_types[atype]
        min_len, max_len = int(spec["segment_len_range"][0]), int(spec["segment_len_range"][1])
        seg_len = int(rng.integers(min_len, max_len + 1))

        if atype == "daytime_shading_tilt":
            gt20 = solrad > float(spec["daytime_only_solrad_gt"])
            valid_starts = np.where(gt20)[0]
            if len(valid_starts) == 0:
                continue
            start = int(rng.choice(valid_starts))
            # Restrict segment to daytime (SolRad > 20) and no timestamp gap
            end = start
            while end < min(n_rows, start + seg_len) and solrad[end] > 20.0:
                if end > start and end in gap_breaks:
                    break
                end += 1
            if end - start < min(min_len, 30):
                continue
        else:
            if n_rows - seg_len <= 0:
                continue
            start = int(rng.integers(0, n_rows - seg_len))
            end = start + seg_len
            # Trim at any gap break
            for b in range(start + 1, end):
                if b in gap_breaks:
                    end = b
                    break
            if end <= start:
                continue

        if np.any(occupied[start:end]):
            continue

        occupied[start:end] = True
        point_labels[start:end] = 1
        point_type_names[start:end] = atype
        actual_len = end - start
        injected_rows += actual_len

        min_ch, max_ch = int(spec["channels_range"][0]), int(spec["channels_range"][1])
        if spec.get("channel_scope") == "current_only":
            pool = CURRENT_CHANNELS
        else:
            pool = ELECTRICAL_CHANNELS
        k_ch = int(rng.integers(min_ch, min(max_ch, len(pool)) + 1))
        chosen_cols = list(rng.choice(pool, size=k_ch, replace=False))

        for col in chosen_cols:
            vals = df_syn[col].to_numpy(dtype=np.float64).copy()
            if atype == "dropout":
                vals[start:end] = float(spec["value"])
            elif atype == "scale":
                f = float(rng.uniform(spec["factor_range"][0], spec["factor_range"][1]))
                vals[start:end] *= f
            elif atype == "spike":
                signs = rng.choice([-1.0, 1.0], size=actual_len)
                vals[start:end] += signs * float(spec["std_multiplier"]) * emp_std[col]
            elif atype == "stuck":
                vals[start:end] = vals[start]
            elif atype == "noise":
                vals[start:end] += rng.normal(0.0, float(spec["std_multiplier"]) * emp_std[col], size=actual_len)
            elif atype in ("current_dip", "daytime_shading_tilt"):
                f = float(rng.uniform(spec["factor_range"][0], spec["factor_range"][1]))
                vals[start:end] *= f
            df_syn[col] = vals

    if feature_set_name == "physics":
        phys = compute_physics_features(df_syn)
        for col in phys.columns:
            df_syn[col] = phys[col]

    df_syn_scaled = df_syn.copy()
    df_syn_scaled[list(feature_names)] = scaler.transform(df_syn[list(feature_names)].to_numpy(dtype=np.float64))
    syn_X, syn_row_idx = _extract_windows_with_indices(
        df_syn_scaled, feature_names, window_length, stride, max_gap_seconds
    )

    return {
        "syn_X": syn_X,
        "syn_row_idx": syn_row_idx,
        "point_labels": point_labels,
        "point_type_names": point_type_names,
        "date_str": df_syn["_date_str"].to_numpy(),
        "solrad": solrad,
    }


def map_window_scores_to_points(
    scores: np.ndarray,
    window_row_idx: np.ndarray,
    n_points: int,
    mode: str = "window_mean",
) -> np.ndarray:
    """Map window-level or per-timestep-in-window scores to point-level timestamps.

    - window_mean: scores has shape (n_windows,). Broadcasts each window score to all L
      timestamps in window_row_idx and averages overlaps.
    - per_timestep_error: scores has shape (n_windows, L). Maps each (w, t) error to
      its exact timestamp window_row_idx[w, t] and averages overlaps.
    """
    acc = np.zeros(n_points, dtype=np.float64)
    cnt = np.zeros(n_points, dtype=np.int64)

    if mode == "window_mean":
        win_scores = np.asarray(scores, dtype=np.float64)
        if win_scores.ndim != 1:
            raise ValueError(f"window_mean expects 1D scores, got {win_scores.shape}")
        flat_idx = window_row_idx.ravel()
        flat_val = np.repeat(win_scores, window_row_idx.shape[1])
    elif mode == "per_timestep_error":
        ts_scores = np.asarray(scores, dtype=np.float64)
        if ts_scores.shape != window_row_idx.shape:
            raise ValueError(f"per_timestep_error shape {ts_scores.shape} != {window_row_idx.shape}")
        flat_idx = window_row_idx.ravel()
        flat_val = ts_scores.ravel()
    else:
        raise ValueError(f"Unknown score mapping mode: {mode!r}")

    np.add.at(acc, flat_idx, flat_val)
    np.add.at(cnt, flat_idx, 1)

    out = np.zeros(n_points, dtype=np.float64)
    covered = cnt > 0
    out[covered] = acc[covered] / cnt[covered]

    # Forward-fill any uncovered tail timestamps (at most stride - 1 points at segment end)
    if not np.all(covered) and np.any(covered):
        last_val = float(out[covered][0])
        for i in range(n_points):
            if covered[i]:
                last_val = float(out[i])
            else:
                out[i] = last_val
    return out


def apply_smoothing(point_scores: np.ndarray, smoothing: str) -> np.ndarray:
    if smoothing == "none":
        return point_scores
    if smoothing == "moving_median_5":
        return pd.Series(point_scores).rolling(window=5, min_periods=1, center=True).median().to_numpy(dtype=np.float64)
    raise ValueError(f"Unknown smoothing: {smoothing!r}")


def fit_threshold_rule(
    healthy_scores: np.ndarray,
    rule: str,
    solrad: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Fit a threshold rule strictly on healthy point-level scores."""
    s = np.asarray(healthy_scores, dtype=np.float64)
    if rule == "percentile_99":
        return {"rule": rule, "tau": float(np.quantile(s, 0.99))}
    if rule == "percentile_99_5":
        return {"rule": rule, "tau": float(np.quantile(s, 0.995))}
    if rule == "evt_pot_99":
        # Peaks-over-threshold using Pareto tail above u = Q_0.95
        u = float(np.quantile(s, 0.95))
        exceed = s[s > u] - u
        if exceed.size < 10 or np.std(exceed) < 1e-12:
            tau = float(np.quantile(s, 0.99))
        else:
            # Exponential/POT upper tail approximation at 1% exceedance
            p_u = float(np.mean(s > u))
            scale = float(np.mean(exceed))
            tau = u + scale * float(np.log(max(p_u / 0.01, 1.0)))
        return {"rule": rule, "tau": tau}
    if rule == "day_night_percentile_99":
        if solrad is None:
            return {"rule": rule, "tau_day": float(np.quantile(s, 0.99)), "tau_night": float(np.quantile(s, 0.99))}
        day_mask = solrad > 20.0
        night_mask = ~day_mask
        tau_day = float(np.quantile(s[day_mask], 0.99)) if np.any(day_mask) else float(np.quantile(s, 0.99))
        tau_night = float(np.quantile(s[night_mask], 0.99)) if np.any(night_mask) else float(np.quantile(s, 0.99))
        return {"rule": rule, "tau_day": tau_day, "tau_night": tau_night}
    raise ValueError(f"Unknown threshold rule: {rule!r}")


def apply_threshold_rule(
    scores: np.ndarray,
    thresh_spec: Dict[str, Any],
    solrad: Optional[np.ndarray] = None,
) -> np.ndarray:
    if thresh_spec["rule"] == "day_night_percentile_99" and solrad is not None:
        day_mask = solrad > 20.0
        flags = np.zeros(len(scores), dtype=np.int8)
        flags[day_mask] = (scores[day_mask] > thresh_spec["tau_day"]).astype(np.int8)
        flags[~day_mask] = (scores[~day_mask] > thresh_spec["tau_night"]).astype(np.int8)
        return flags
    tau = float(thresh_spec.get("tau", thresh_spec.get("tau_day", 0.0)))
    return (scores > tau).astype(np.int8)


def count_false_alarm_events(flags: np.ndarray) -> int:
    """Count contiguous runs of 1s in a binary flag sequence (B4)."""
    arr = np.asarray(flags, dtype=np.int8)
    if arr.size == 0:
        return 0
    return int((arr[0] == 1) + np.sum((arr[1:] == 1) & (arr[:-1] == 0)))


def compute_per_type_and_balanced_pr_auc(
    point_type_names: np.ndarray,
    point_labels: np.ndarray,
    point_scores: np.ndarray,
    sensor_group: Sequence[str],
    physical_group: Sequence[str],
) -> Dict[str, float]:
    """Compute overall PR-AUC, per-anomaly-type PR-AUC (vs normal), and B2 balanced PR-AUC."""
    out: Dict[str, float] = {
        "overall_pr_auc": float(average_precision_score(point_labels, point_scores)),
    }
    sensor_vals: List[float] = []
    for t in sensor_group:
        mask = (point_type_names == "normal") | (point_type_names == t)
        y_t = (point_type_names[mask] == t).astype(np.int8)
        val = float(average_precision_score(y_t, point_scores[mask])) if np.sum(y_t) > 0 else 0.0
        out[f"pr_auc_{t}"] = val
        sensor_vals.append(val)

    phys_vals: List[float] = []
    for t in physical_group:
        mask = (point_type_names == "normal") | (point_type_names == t)
        y_t = (point_type_names[mask] == t).astype(np.int8)
        val = float(average_precision_score(y_t, point_scores[mask])) if np.sum(y_t) > 0 else 0.0
        out[f"pr_auc_{t}"] = val
        phys_vals.append(val)

    s_mean = float(np.mean(sensor_vals)) if sensor_vals else 0.0
    p_mean = float(np.mean(phys_vals)) if phys_vals else 0.0
    out["sensor_group_pr_auc"] = s_mean
    out["physical_group_pr_auc"] = p_mean
    out["balanced_pr_auc"] = 0.5 * s_mean + 0.5 * p_mean
    return out


def cross_fit_decision_rule(
    healthy_val_point_scores: np.ndarray,
    syn_point_scores_by_seed: List[np.ndarray],
    syn_labels_by_seed: List[np.ndarray],
    val_dates: np.ndarray,
    val_solrad: np.ndarray,
    unique_val_days: List[str],
    threshold_rules: Sequence[str],
    smoothing_candidates: Sequence[str],
) -> Dict[str, Any]:
    """A3 + B4: Leave-one-day-out 5-fold cross-fitting over the 5 validation days.

    For each candidate (threshold_rule, smoothing), fits threshold on 4 healthy days,
    evaluates F1 on the 5th day with synthetic anomalies (averaged over 5 folds x 10 seeds),
    and evaluates healthy_val_far, healthy_val_fa_events_per_day, and healthy_val_fa_points_per_day.
    """
    best_entry: Optional[Dict[str, Any]] = None

    for smoothing in smoothing_candidates:
        h_smooth = apply_smoothing(healthy_val_point_scores, smoothing)
        syn_smooth_list = [apply_smoothing(s, smoothing) for s in syn_point_scores_by_seed]

        for rule in threshold_rules:
            fold_f1s: List[float] = []
            fold_fars: List[float] = []
            fold_fa_events: List[float] = []
            fold_fa_points: List[float] = []

            for held_out_day in unique_val_days:
                train_mask = val_dates != held_out_day
                eval_mask = val_dates == held_out_day

                thresh_spec = fit_threshold_rule(
                    h_smooth[train_mask], rule=rule, solrad=val_solrad[train_mask]
                )
                h_flags = apply_threshold_rule(
                    h_smooth[eval_mask], thresh_spec, solrad=val_solrad[eval_mask]
                )
                fold_fars.append(float(np.mean(h_flags)))
                fold_fa_events.append(float(count_false_alarm_events(h_flags)))
                fold_fa_points.append(float(np.sum(h_flags)))

                for s_scores, s_labels in zip(syn_smooth_list, syn_labels_by_seed):
                    s_flags = apply_threshold_rule(
                        s_scores[eval_mask], thresh_spec, solrad=val_solrad[eval_mask]
                    )
                    y_e = s_labels[eval_mask]
                    if np.sum(y_e) == 0:
                        continue
                    fold_f1s.append(float(f1_score(y_e, s_flags, zero_division=0)))

            mean_f1 = float(np.mean(fold_f1s)) if fold_f1s else 0.0
            mean_far = float(np.mean(fold_fars)) if fold_fars else 0.0
            mean_events = float(np.mean(fold_fa_events)) if fold_fa_events else 0.0
            mean_pts = float(np.mean(fold_fa_points)) if fold_fa_points else 0.0
            entry = {
                "threshold_rule": rule,
                "smoothing": smoothing,
                "cross_fit_syn_f1": mean_f1,
                "cross_fit_healthy_far": mean_far,
                "cross_fit_healthy_fa_events_per_day": mean_events,
                "cross_fit_healthy_fa_points_per_day": mean_pts,
            }
            if best_entry is None:
                best_entry = entry
            elif entry["cross_fit_syn_f1"] > best_entry["cross_fit_syn_f1"] + 1e-12:
                best_entry = entry
            elif abs(entry["cross_fit_syn_f1"] - best_entry["cross_fit_syn_f1"]) <= 1e-12:
                if entry["cross_fit_healthy_fa_events_per_day"] < best_entry["cross_fit_healthy_fa_events_per_day"]:
                    best_entry = entry

    assert best_entry is not None
    h_best = apply_smoothing(healthy_val_point_scores, best_entry["smoothing"])
    best_entry["full_val_threshold_spec"] = fit_threshold_rule(
        h_best, rule=best_entry["threshold_rule"], solrad=val_solrad
    )
    return best_entry


def _window_summary_features(X: np.ndarray) -> np.ndarray:
    """Summarize (n_win, L, F) into (n_win, 4*F) [mean, std, min, max] for tabular baselines."""
    m = np.mean(X, axis=1)
    s = np.std(X, axis=1)
    mn = np.min(X, axis=1)
    mx = np.max(X, axis=1)
    return np.concatenate([m, s, mn, mx], axis=1).astype(np.float64)


class EllipticEnvelopeDetector(BaseAnomalyDetector):
    def __init__(self, support_fraction: float = 0.85, contamination: float = 0.01, seed: int = 0) -> None:
        super().__init__(name="EllipticEnvelope")
        self.support_fraction = support_fraction
        self.contamination = contamination
        self.seed = seed
        self.model_: Optional[EllipticEnvelope] = None
        self.n_params_: int = 0

    def fit(self, X_train: np.ndarray, **kwargs: Any) -> "EllipticEnvelopeDetector":
        feats = _window_summary_features(X_train)
        self.model_ = EllipticEnvelope(
            support_fraction=self.support_fraction,
            contamination=self.contamination,
            random_state=self.seed,
        ).fit(feats)
        d = feats.shape[1]
        self.n_params_ = d + d * (d + 1) // 2
        self.is_fitted_ = True
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        assert self.model_ is not None
        feats = _window_summary_features(X)
        return -self.model_.decision_function(feats).astype(np.float64)


class IsolationForestDetector(BaseAnomalyDetector):
    def __init__(self, n_estimators: int = 100, max_samples: Any = 256, seed: int = 0) -> None:
        super().__init__(name="IsolationForest")
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.seed = seed
        self.model_: Optional[IsolationForest] = None
        self.n_params_: int = 0

    def fit(self, X_train: np.ndarray, **kwargs: Any) -> "IsolationForestDetector":
        feats = _window_summary_features(X_train)
        self.model_ = IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
            random_state=self.seed,
            n_jobs=-1,
        ).fit(feats)
        self.n_params_ = sum(int(est.tree_.node_count) for est in self.model_.estimators_)
        self.is_fitted_ = True
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        assert self.model_ is not None
        feats = _window_summary_features(X)
        return -self.model_.decision_function(feats).astype(np.float64)


class LocalOutlierFactorDetector(BaseAnomalyDetector):
    def __init__(self, n_neighbors: int = 20, novelty: bool = True) -> None:
        super().__init__(name="LocalOutlierFactor")
        self.n_neighbors = n_neighbors
        self.novelty = novelty
        self.model_: Optional[LocalOutlierFactor] = None
        self.n_params_: int = 0

    def fit(self, X_train: np.ndarray, **kwargs: Any) -> "LocalOutlierFactorDetector":
        feats = _window_summary_features(X_train)
        self.model_ = LocalOutlierFactor(
            n_neighbors=self.n_neighbors,
            novelty=self.novelty,
            n_jobs=-1,
        ).fit(feats)
        self.n_params_ = int(feats.size)
        self.is_fitted_ = True
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        assert self.model_ is not None
        feats = _window_summary_features(X)
        return -self.model_.decision_function(feats).astype(np.float64)


class HBOSDetector(BaseAnomalyDetector):
    """Histogram-Based Outlier Score implemented in NumPy (no extra libraries)."""

    def __init__(self, n_bins: int = 20, alpha: float = 0.1) -> None:
        super().__init__(name="HBOS")
        self.n_bins = n_bins
        self.alpha = alpha
        self.edges_: List[np.ndarray] = []
        self.log_probs_: List[np.ndarray] = []
        self.n_params_: int = 0

    def fit(self, X_train: np.ndarray, **kwargs: Any) -> "HBOSDetector":
        feats = _window_summary_features(X_train)
        n, d = feats.shape
        self.edges_ = []
        self.log_probs_ = []
        for j in range(d):
            col = feats[:, j]
            hist, edges = np.histogram(col, bins=self.n_bins)
            # Laplace-like smoothing with alpha
            probs = (hist.astype(np.float64) + self.alpha) / (n + self.alpha * self.n_bins)
            self.edges_.append(edges)
            self.log_probs_.append(-np.log(probs))
        self.n_params_ = d * (2 * self.n_bins + 1)
        self.is_fitted_ = True
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        feats = _window_summary_features(X)
        n, d = feats.shape
        scores = np.zeros(n, dtype=np.float64)
        for j in range(d):
            edges = self.edges_[j]
            bin_idx = np.clip(np.searchsorted(edges[1:-1], feats[:, j], side="right"), 0, self.n_bins - 1)
            scores += self.log_probs_[j][bin_idx]
        return scores


class KNNDetector(BaseAnomalyDetector):
    def __init__(self, n_neighbors: int = 10, metric: str = "euclidean") -> None:
        super().__init__(name="KNN")
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.model_: Optional[NearestNeighbors] = None
        self.n_params_: int = 0

    def fit(self, X_train: np.ndarray, **kwargs: Any) -> "KNNDetector":
        feats = _window_summary_features(X_train)
        self.model_ = NearestNeighbors(n_neighbors=self.n_neighbors, metric=self.metric, n_jobs=-1).fit(feats)
        self.n_params_ = int(feats.size)
        self.is_fitted_ = True
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        assert self.model_ is not None
        feats = _window_summary_features(X)
        dists, _ = self.model_.kneighbors(feats)
        return np.mean(dists, axis=1).astype(np.float64)


class KMeansDetector(BaseAnomalyDetector):
    def __init__(self, n_clusters: int = 10, seed: int = 0) -> None:
        super().__init__(name="KMeans")
        self.n_clusters = n_clusters
        self.seed = seed
        self.model_: Optional[KMeans] = None
        self.n_params_: int = 0

    def fit(self, X_train: np.ndarray, **kwargs: Any) -> "KMeansDetector":
        feats = _window_summary_features(X_train)
        self.model_ = KMeans(n_clusters=self.n_clusters, random_state=self.seed, n_init=10).fit(feats)
        self.n_params_ = int(self.model_.cluster_centers_.size)
        self.is_fitted_ = True
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        assert self.model_ is not None
        feats = _window_summary_features(X)
        dists = self.model_.transform(feats)
        return np.min(dists, axis=1).astype(np.float64)


class MahalanobisDetector(BaseAnomalyDetector):
    """Window-mean Mahalanobis distance with relative ridge."""

    def __init__(self, ridge_rel: float = 1e-6) -> None:
        super().__init__(name="Mahalanobis")
        self.ridge_rel = ridge_rel
        self.mean_: Optional[np.ndarray] = None
        self.inv_cov_: Optional[np.ndarray] = None
        self.n_params_: int = 0

    def fit(self, X_train: np.ndarray, **kwargs: Any) -> "MahalanobisDetector":
        feats = np.mean(X_train, axis=1).astype(np.float64)
        self.mean_ = np.mean(feats, axis=0)
        cov = np.cov(feats, rowvar=False)
        if cov.ndim == 0:
            cov = np.array([[float(cov)]])
        trace_mean = float(np.trace(cov)) / cov.shape[0]
        reg = cov + (self.ridge_rel * max(trace_mean, 1e-12)) * np.eye(cov.shape[0])
        self.inv_cov_ = np.linalg.pinv(reg)
        d = feats.shape[1]
        self.n_params_ = d + d * (d + 1) // 2
        self.is_fitted_ = True
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.inv_cov_ is not None
        feats = np.mean(X, axis=1).astype(np.float64)
        diff = feats - self.mean_[None, :]
        return np.sum((diff @ self.inv_cov_) * diff, axis=1).astype(np.float64)


class RandomDetector(BaseAnomalyDetector):
    def __init__(self, seed: int = 0) -> None:
        super().__init__(name="Random")
        self.seed = seed
        self.call_count_: int = 0
        self.n_params_: int = 0

    def fit(self, X_train: np.ndarray, **kwargs: Any) -> "RandomDetector":
        self.is_fitted_ = True
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(self.seed + self.call_count_)
        self.call_count_ += 1
        return rng.uniform(0.0, 1.0, size=len(X)).astype(np.float64)


class PCAReconstructionDetector(BaseAnomalyDetector):
    """Pointwise PCA reconstruction supporting both window_mean and per_timestep_error."""

    def __init__(self, n_components_ratio: float = 0.7) -> None:
        super().__init__(name="PCA_Reconstruction")
        self.n_components_ratio = n_components_ratio
        self.pca_: Optional[PCA] = None
        self.n_params_: int = 0

    def fit(self, X_train: np.ndarray, **kwargs: Any) -> "PCAReconstructionDetector":
        n_win, win_len, n_feat = X_train.shape
        flat = X_train.reshape(-1, n_feat).astype(np.float64)
        n_comp = max(1, min(n_feat - 1, int(round(n_feat * self.n_components_ratio))))
        self.pca_ = PCA(n_components=n_comp, random_state=0).fit(flat)
        self.n_params_ = int(self.pca_.components_.size + self.pca_.mean_.size)
        self.is_fitted_ = True
        return self

    def score_per_timestep(self, X: np.ndarray) -> np.ndarray:
        assert self.pca_ is not None
        n_win, win_len, n_feat = X.shape
        flat = X.reshape(-1, n_feat).astype(np.float64)
        recon = self.pca_.inverse_transform(self.pca_.transform(flat))
        sq = np.mean(np.square(flat - recon), axis=1)
        return sq.reshape(n_win, win_len)

    def score(self, X: np.ndarray) -> np.ndarray:
        return np.mean(self.score_per_timestep(X), axis=1)


class _BaseKerasAEDetector(BaseAnomalyDetector):
    """Shared base for DenseAE and DAE with deterministic TF training."""

    def __init__(
        self,
        name: str,
        latent_dim: int = 8,
        noise_std: float = 0.0,
        learning_rate: float = 0.001,
        epochs: int = 50,
        batch_size: int = 64,
        seed: int = 0,
    ) -> None:
        super().__init__(name=name)
        self.latent_dim = latent_dim
        self.noise_std = noise_std
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.model_: Optional[tf.keras.Model] = None
        self.n_params_: int = 0

    def _build_model(self, input_dim: int) -> tf.keras.Model:
        mid_dim = max(self.latent_dim * 2, min(128, input_dim // 2))
        inp = tf.keras.Input(shape=(input_dim,))
        x = inp
        if self.noise_std > 0.0:
            x = tf.keras.layers.GaussianNoise(self.noise_std)(x)
        x = tf.keras.layers.Dense(mid_dim, activation="relu")(x)
        z = tf.keras.layers.Dense(self.latent_dim, activation="relu")(x)
        x = tf.keras.layers.Dense(mid_dim, activation="relu")(z)
        out = tf.keras.layers.Dense(input_dim, activation="linear")(x)
        model = tf.keras.Model(inp, out)
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=self.learning_rate), loss="mse")
        return model

    def fit(self, X_train: np.ndarray, X_cal: Optional[np.ndarray] = None, **kwargs: Any) -> "_BaseKerasAEDetector":
        set_all_seeds(self.seed, enable_determinism=True)
        n_win, win_len, n_feat = X_train.shape
        input_dim = win_len * n_feat
        flat_tr = X_train.reshape(n_win, input_dim).astype(np.float32)

        self.model_ = self._build_model(input_dim)
        self.n_params_ = int(self.model_.count_params())

        callbacks = []
        fit_kwargs: Dict[str, Any] = {
            "x": flat_tr,
            "y": flat_tr,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "verbose": 0,
            "shuffle": True,
        }
        if X_cal is not None and len(X_cal) > 0:
            flat_cal = X_cal.reshape(len(X_cal), input_dim).astype(np.float32)
            fit_kwargs["validation_data"] = (flat_cal, flat_cal)
            callbacks.append(
                tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
            )
        fit_kwargs["callbacks"] = callbacks
        self.model_.fit(**fit_kwargs)
        self.is_fitted_ = True
        return self

    def score_per_timestep(self, X: np.ndarray) -> np.ndarray:
        assert self.model_ is not None
        n_win, win_len, n_feat = X.shape
        flat = X.reshape(n_win, win_len * n_feat).astype(np.float32)
        recon = self.model_.predict(flat, batch_size=256, verbose=0).reshape(n_win, win_len, n_feat)
        sq = np.square(X.astype(np.float64) - recon.astype(np.float64))
        return np.mean(sq, axis=2)

    def score(self, X: np.ndarray) -> np.ndarray:
        return np.mean(self.score_per_timestep(X), axis=1)


class DenseAEDetector(_BaseKerasAEDetector):
    def __init__(self, latent_dim: int = 8, learning_rate: float = 0.001, epochs: int = 50, batch_size: int = 64, seed: int = 0) -> None:
        super().__init__(
            name="DenseAE",
            latent_dim=latent_dim,
            noise_std=0.0,
            learning_rate=learning_rate,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
        )


class DAEDetector(_BaseKerasAEDetector):
    def __init__(self, latent_dim: int = 8, noise_std: float = 0.05, learning_rate: float = 0.001, epochs: int = 50, batch_size: int = 64, seed: int = 0) -> None:
        super().__init__(
            name="DAE",
            latent_dim=latent_dim,
            noise_std=noise_std,
            learning_rate=learning_rate,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
        )


def prepare_weather_windows(
    df_tr_raw: pd.DataFrame,
    splits_cfg: Dict[str, Any],
    spaces_cfg: Dict[str, Any],
    window_length: int,
    split_scheme: str = "chronological",
) -> Dict[str, np.ndarray]:
    """Build train-only scaled weather windows (SolRad, T_o, W_Dir, W_Speed) for WeatherConditioned."""
    stride = max(1, int(round(window_length * float(spaces_cfg["stride_fraction"]))))
    max_gap = float(splits_cfg["max_gap_seconds"])
    split_spec = splits_cfg["splits"][split_scheme]

    df_train = df_tr_raw[df_tr_raw["_date_str"].isin(set(split_spec["train_days"]))].sort_values("timestamp").reset_index(drop=True)
    df_cal = df_tr_raw[df_tr_raw["_date_str"].isin(set(split_spec["calibration_days"]))].sort_values("timestamp").reset_index(drop=True)
    df_val = df_tr_raw[df_tr_raw["_date_str"].isin(set(split_spec["val_days"]))].sort_values("timestamp").reset_index(drop=True)

    w_scaler = StandardScaler().fit(df_train[WEATHER_CHANNELS].to_numpy(dtype=np.float64))

    def _w(df_sub: pd.DataFrame) -> np.ndarray:
        df_s = df_sub.copy()
        df_s[WEATHER_CHANNELS] = w_scaler.transform(df_sub[WEATHER_CHANNELS].to_numpy(dtype=np.float64))
        wx, _ = _extract_windows_with_indices(df_s, WEATHER_CHANNELS, window_length, stride, max_gap)
        return wx

    return {
        "train_W": _w(df_train),
        "cal_W": _w(df_cal),
        "val_W": _w(df_val),
    }


class _BaseSeqKerasDetector(BaseAnomalyDetector):
    """Shared training and per-timestep scoring for sequence deep models."""

    def __init__(self, name: str, learning_rate: float = 0.001, epochs: int = 50, batch_size: int = 64, seed: int = 0) -> None:
        super().__init__(name=name)
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.model_: Optional[tf.keras.Model] = None
        self.n_params_: int = 0

    def _build_seq_model(self, win_len: int, n_feat: int) -> tf.keras.Model:
        raise NotImplementedError

    def fit(self, X_train: np.ndarray, X_cal: Optional[np.ndarray] = None, **kwargs: Any) -> "_BaseSeqKerasDetector":
        set_all_seeds(self.seed, enable_determinism=True)
        _, win_len, n_feat = X_train.shape
        x_tr = X_train.astype(np.float32)
        self.model_ = self._build_seq_model(win_len, n_feat)
        self.n_params_ = int(self.model_.count_params())

        callbacks = []
        fit_kwargs: Dict[str, Any] = {
            "x": x_tr,
            "y": x_tr,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "verbose": 0,
            "shuffle": True,
        }
        if X_cal is not None and len(X_cal) > 0:
            x_cal = X_cal.astype(np.float32)
            fit_kwargs["validation_data"] = (x_cal, x_cal)
            callbacks.append(
                tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
            )
        fit_kwargs["callbacks"] = callbacks
        self.model_.fit(**fit_kwargs)
        self.is_fitted_ = True
        return self

    def score_per_timestep(self, X: np.ndarray) -> np.ndarray:
        assert self.model_ is not None
        x_in = X.astype(np.float32)
        recon = self.model_.predict(x_in, batch_size=256, verbose=0)
        sq = np.square(X.astype(np.float64) - recon.astype(np.float64))
        return np.mean(sq, axis=2)

    def score(self, X: np.ndarray) -> np.ndarray:
        return np.mean(self.score_per_timestep(X), axis=1)


class LSTM_AEDetector(_BaseSeqKerasDetector):
    def __init__(self, hidden_dim: int = 32, learning_rate: float = 0.001, epochs: int = 50, batch_size: int = 64, seed: int = 0) -> None:
        super().__init__(name="LSTM_AE", learning_rate=learning_rate, epochs=epochs, batch_size=batch_size, seed=seed)
        self.hidden_dim = hidden_dim

    def _build_seq_model(self, win_len: int, n_feat: int) -> tf.keras.Model:
        inp = tf.keras.Input(shape=(win_len, n_feat))
        z = tf.keras.layers.LSTM(self.hidden_dim, return_sequences=False)(inp)
        x = tf.keras.layers.RepeatVector(win_len)(z)
        x = tf.keras.layers.LSTM(self.hidden_dim, return_sequences=True)(x)
        out = tf.keras.layers.TimeDistributed(tf.keras.layers.Dense(n_feat))(x)
        model = tf.keras.Model(inp, out)
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=self.learning_rate), loss="mse")
        return model


class TCN_BiLSTM_AEDetector(_BaseSeqKerasDetector):
    """Adapts src/model.py's tcn_residual_block without modifying src/model.py."""

    def __init__(self, tcn_filters: Sequence[int] = (16, 16, 32), bilstm_units: int = 32, learning_rate: float = 0.001, epochs: int = 50, batch_size: int = 64, seed: int = 0) -> None:
        super().__init__(name="TCN_BiLSTM_AE", learning_rate=learning_rate, epochs=epochs, batch_size=batch_size, seed=seed)
        self.tcn_filters = list(tcn_filters)
        self.bilstm_units = bilstm_units

    def _build_seq_model(self, win_len: int, n_feat: int) -> tf.keras.Model:
        inp = tf.keras.Input(shape=(win_len, n_feat))
        x = tcn_residual_block(inp, filters=self.tcn_filters[0], kernel_size=3, dilation_rate=1)
        x = tcn_residual_block(x, filters=self.tcn_filters[1], kernel_size=3, dilation_rate=2)
        x = tcn_residual_block(x, filters=self.tcn_filters[2], kernel_size=3, dilation_rate=4)
        x = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(self.bilstm_units, return_sequences=True))(x)
        latent_units = max(16, self.bilstm_units // 2)
        z = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(latent_units, return_sequences=False))(x)
        x = tf.keras.layers.RepeatVector(win_len)(z)
        x = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(latent_units, return_sequences=True))(x)
        x = tf.keras.layers.Bidirectional(tf.keras.layers.LSTM(self.bilstm_units, return_sequences=True))(x)
        x = tcn_residual_block(x, filters=self.tcn_filters[2], kernel_size=3, dilation_rate=4)
        x = tcn_residual_block(x, filters=self.tcn_filters[1], kernel_size=3, dilation_rate=2)
        out = tf.keras.layers.TimeDistributed(tf.keras.layers.Dense(n_feat))(x)
        model = tf.keras.Model(inp, out)
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=self.learning_rate), loss="mse")
        return model


class _KLLossLayer(tf.keras.layers.Layer):
    def __init__(self, kl_weight: float, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.kl_weight = kl_weight

    def call(self, inputs: Tuple[tf.Tensor, tf.Tensor, tf.Tensor]) -> tf.Tensor:
        z_mean, z_log_var, recon = inputs
        kl = -0.5 * tf.reduce_mean(
            tf.reduce_sum(1.0 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var), axis=-1)
        )
        self.add_loss(self.kl_weight * kl)
        return recon


class VAEDetector(_BaseSeqKerasDetector):
    def __init__(self, latent_dim: int = 4, kl_weight: float = 0.01, learning_rate: float = 0.001, epochs: int = 50, batch_size: int = 64, seed: int = 0) -> None:
        super().__init__(name="VAE", learning_rate=learning_rate, epochs=epochs, batch_size=batch_size, seed=seed)
        self.latent_dim = latent_dim
        self.kl_weight = kl_weight

    def _build_seq_model(self, win_len: int, n_feat: int) -> tf.keras.Model:
        input_dim = win_len * n_feat
        mid_dim = max(self.latent_dim * 2, min(128, input_dim // 2))
        inp = tf.keras.Input(shape=(win_len, n_feat))
        flat = tf.keras.layers.Flatten()(inp)
        h = tf.keras.layers.Dense(mid_dim, activation="relu")(flat)
        z_mean = tf.keras.layers.Dense(self.latent_dim)(h)
        z_log_var = tf.keras.layers.Dense(self.latent_dim)(h)

        def _sample(args: Tuple[tf.Tensor, tf.Tensor]) -> tf.Tensor:
            zm, zv = args
            eps = tf.random.normal(shape=tf.shape(zm), seed=self.seed)
            return zm + tf.exp(0.5 * zv) * eps

        z = tf.keras.layers.Lambda(_sample)([z_mean, z_log_var])
        dec = tf.keras.layers.Dense(mid_dim, activation="relu")(z)
        dec = tf.keras.layers.Dense(input_dim, activation="linear")(dec)
        recon = tf.keras.layers.Reshape((win_len, n_feat))(dec)
        out = _KLLossLayer(self.kl_weight)([z_mean, z_log_var, recon])
        model = tf.keras.Model(inp, out)
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=self.learning_rate), loss="mse")
        return model


class TransformerAEDetector(_BaseSeqKerasDetector):
    def __init__(self, d_model: int = 16, num_heads: int = 2, learning_rate: float = 0.001, epochs: int = 50, batch_size: int = 64, seed: int = 0) -> None:
        super().__init__(name="Transformer_AE", learning_rate=learning_rate, epochs=epochs, batch_size=batch_size, seed=seed)
        self.d_model = d_model
        self.num_heads = num_heads

    def _build_seq_model(self, win_len: int, n_feat: int) -> tf.keras.Model:
        inp = tf.keras.Input(shape=(win_len, n_feat))
        x = tf.keras.layers.Dense(self.d_model)(inp)
        pos_idx = tf.range(start=0, limit=win_len, delta=1)
        pos_emb = tf.keras.layers.Embedding(input_dim=win_len, output_dim=self.d_model)(pos_idx)
        x = x + pos_emb
        attn = tf.keras.layers.MultiHeadAttention(
            num_heads=self.num_heads, key_dim=max(4, self.d_model // self.num_heads)
        )(x, x)
        x = tf.keras.layers.LayerNormalization(epsilon=1e-6)(x + attn)
        ffn = tf.keras.layers.Dense(self.d_model * 2, activation="relu")(x)
        ffn = tf.keras.layers.Dense(self.d_model)(ffn)
        x = tf.keras.layers.LayerNormalization(epsilon=1e-6)(x + ffn)
        out = tf.keras.layers.Dense(n_feat, activation="linear")(x)
        model = tf.keras.Model(inp, out)
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=self.learning_rate), loss="mse")
        return model


class WeatherConditionedDetector(BaseAnomalyDetector):
    """Predicts electrical/physics channels from weather channels (SolRad, T_o, W_Dir, W_Speed)."""

    def __init__(self, hidden_units: Sequence[int] = (32, 16), learning_rate: float = 0.001, epochs: int = 50, batch_size: int = 64, seed: int = 0) -> None:
        super().__init__(name="WeatherConditioned")
        self.hidden_units = list(hidden_units)
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.model_: Optional[tf.keras.Model] = None
        self.n_params_: int = 0

    def _build_wc_model(self, win_len: int, n_weather: int, n_target: int) -> tf.keras.Model:
        inp = tf.keras.Input(shape=(win_len, n_weather))
        x = inp
        for hu in self.hidden_units:
            x = tf.keras.layers.TimeDistributed(tf.keras.layers.Dense(int(hu), activation="relu"))(x)
        out = tf.keras.layers.TimeDistributed(tf.keras.layers.Dense(n_target, activation="linear"))(x)
        model = tf.keras.Model(inp, out)
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=self.learning_rate), loss="mse")
        return model

    def fit(self, X_train: np.ndarray, W_train: Optional[np.ndarray] = None, X_cal: Optional[np.ndarray] = None, W_cal: Optional[np.ndarray] = None, **kwargs: Any) -> "WeatherConditionedDetector":
        if W_train is None:
            raise ValueError("WeatherConditionedDetector requires W_train weather windows.")
        set_all_seeds(self.seed, enable_determinism=True)
        _, win_len, n_target = X_train.shape
        n_weather = W_train.shape[2]
        self.model_ = self._build_wc_model(win_len, n_weather, n_target)
        self.n_params_ = int(self.model_.count_params())

        callbacks = []
        fit_kwargs: Dict[str, Any] = {
            "x": W_train.astype(np.float32),
            "y": X_train.astype(np.float32),
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "verbose": 0,
            "shuffle": True,
        }
        if X_cal is not None and W_cal is not None and len(X_cal) > 0:
            fit_kwargs["validation_data"] = (W_cal.astype(np.float32), X_cal.astype(np.float32))
            callbacks.append(
                tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
            )
        fit_kwargs["callbacks"] = callbacks
        self.model_.fit(**fit_kwargs)
        self.is_fitted_ = True
        return self

    def score_per_timestep(self, X: np.ndarray, W: Optional[np.ndarray] = None) -> np.ndarray:
        if W is None:
            raise ValueError("WeatherConditionedDetector requires W weather windows.")
        assert self.model_ is not None
        pred = self.model_.predict(W.astype(np.float32), batch_size=256, verbose=0)
        sq = np.square(X.astype(np.float64) - pred.astype(np.float64))
        return np.mean(sq, axis=2)

    def score(self, X: np.ndarray, W: Optional[np.ndarray] = None) -> np.ndarray:
        return np.mean(self.score_per_timestep(X, W=W), axis=1)
