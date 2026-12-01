"""Shared dataset-adapter and anomaly-detector interfaces for Dataset 1 and Dataset 2.

Conforms to AGENTS.md v2:
- BasePVDataset: uniform interface for train, calibration, threshold-validation,
  synthetic-anomaly validation, and test windows.
- BaseAnomalyDetector: fit(healthy_train) -> score(windows) -> fit_threshold(healthy_val).
  Labels are never inputs to any detector.
- GPVSAdapter: wraps frozen src/data.py without modifying it.
- FHCAdapter: loads Dataset 2 (train.csv only by default), enforces gap-aware
  per-split windowing from configs/d2_splits.json, fits StandardScaler on
  healthy train rows only, and blocks test.csv unless allow_test is True.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src import data as gpvs_data
from src.d2_data import (
    ALL_FEATURES as D2_ALL_FEATURES,
    ELECTRICAL_CHANNELS as D2_ELECTRICAL_CHANNELS,
    extract_windows_from_segment,
    generate_synthetic_anomalies,
    partition_into_continuous_segments,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = PROJECT_ROOT / "configs"
RAW_D2_DIR = PROJECT_ROOT / "data" / "raw" / "dataset2_fhc"

D1_MODEL_SEEDS = frozenset({0, 1, 2})
D2_MODEL_SEEDS = frozenset({0, 1, 2, 3, 4})


class BaseAnomalyDetector(ABC):
    """Common interface for all classical and deep PV anomaly detectors.

    Labels are NEVER accepted by fit(), score(), fit_threshold(), or predict().
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self.threshold_: Optional[float] = None
        self.is_fitted_: bool = False

    @abstractmethod
    def fit(self, X_train: np.ndarray, **kwargs: Any) -> "BaseAnomalyDetector":
        """Fit detector parameters on healthy training windows only."""

    @abstractmethod
    def score(self, X: np.ndarray) -> np.ndarray:
        """Return 1D array of window anomaly scores (higher = more anomalous)."""

    def fit_threshold(self, X_val: np.ndarray, quantile: float = 0.99) -> float:
        """Fit decision threshold ONLY on healthy threshold-validation windows."""
        if not self.is_fitted_:
            raise RuntimeError(f"{self.name}: must call fit() before fit_threshold().")
        val_scores = np.asarray(self.score(X_val), dtype=np.float64)
        if val_scores.ndim != 1 or val_scores.size == 0:
            raise ValueError(f"{self.name}: invalid validation scores shape {val_scores.shape}")
        self.threshold_ = float(np.quantile(val_scores, quantile))
        return self.threshold_

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return binary flags (1 = anomaly, 0 = normal) using fitted threshold."""
        if self.threshold_ is None:
            raise RuntimeError(f"{self.name}: must call fit_threshold() before predict().")
        scores = np.asarray(self.score(X), dtype=np.float64)
        return (scores > self.threshold_).astype(np.int8)


class BasePVDataset(ABC):
    """Abstract dataset adapter shared by Dataset 1 (GPVS) and Dataset 2 (FHC)."""

    @abstractmethod
    def get_train_windows(self, **kwargs: Any) -> Tuple[np.ndarray, np.ndarray]:
        """Return (windows, timestamps) for healthy training."""

    @abstractmethod
    def get_calibration_windows(self, **kwargs: Any) -> Tuple[np.ndarray, np.ndarray]:
        """Return (windows, timestamps) for score calibration."""

    @abstractmethod
    def get_val_windows(self, **kwargs: Any) -> Tuple[np.ndarray, np.ndarray]:
        """Return (windows, timestamps) for healthy threshold validation."""

    @abstractmethod
    def get_synthetic_val_windows(
        self, seed: int = 9001, contamination: float = 0.05, **kwargs: Any
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (synthetic_windows, binary_labels) injected into healthy val."""

    @abstractmethod
    def get_test_windows(self, **kwargs: Any) -> Any:
        """Return test windows and evaluation labels."""


class GPVSAdapter(BasePVDataset):
    """Dataset 1 (GPVS-Faults) adapter wrapping frozen src/data.py without editing it."""

    MODE_TO_SUFFIX = {
        "IPPT": "L",
        "MPPT": "M",
        "L": "L",
        "M": "M",
    }

    def __init__(self, verbose: bool = False) -> None:
        self._dataset = gpvs_data.build_dataset(verbose=verbose)
        self.features: List[str] = list(self._dataset["features"])

    def _suffix(self, mode: str) -> str:
        if mode not in self.MODE_TO_SUFFIX:
            raise ValueError(f"Unknown GPVS mode {mode!r}; expected one of {list(self.MODE_TO_SUFFIX)}")
        return self.MODE_TO_SUFFIX[mode]

    def get_train_windows(self, mode: str = "IPPT") -> Tuple[np.ndarray, np.ndarray]:
        suffix = self._suffix(mode)
        stem = gpvs_data.HEALTHY_STEMS[suffix]
        idx = self._dataset["splits"][suffix]["train"]
        return self._dataset["windows"][stem][idx], self._dataset["times"][stem][idx]

    def get_calibration_windows(self, mode: str = "IPPT") -> Tuple[np.ndarray, np.ndarray]:
        # In frozen Phases 1-6, val was used for both calibration and thresholding.
        # Phase 13 introduces leak-free cross-fitting on top of these windows.
        return self.get_val_windows(mode=mode)

    def get_val_windows(self, mode: str = "IPPT") -> Tuple[np.ndarray, np.ndarray]:
        suffix = self._suffix(mode)
        stem = gpvs_data.HEALTHY_STEMS[suffix]
        idx = self._dataset["splits"][suffix]["val"]
        return self._dataset["windows"][stem][idx], self._dataset["times"][stem][idx]

    def get_synthetic_val_windows(
        self,
        seed: int = 9001,
        contamination: float = 0.05,
        mode: str = "IPPT",
    ) -> Tuple[np.ndarray, np.ndarray]:
        if seed in D1_MODEL_SEEDS:
            raise ValueError(f"Synthetic validation seed {seed} must be isolated from model seeds {sorted(D1_MODEL_SEEDS)}")
        val_x, _ = self.get_val_windows(mode=mode)
        rng = np.random.default_rng(seed)
        n_win, win_len, n_feat = val_x.shape
        syn_x = val_x.copy()
        syn_y = np.zeros(n_win, dtype=np.int8)
        n_anom = max(1, int(np.round(n_win * contamination)))
        anom_idx = rng.choice(n_win, size=n_anom, replace=False)
        feat_std = np.std(val_x, axis=(0, 1))
        for idx in anom_idx:
            syn_y[idx] = 1
            ch = int(rng.integers(0, n_feat))
            kind = rng.choice(["dropout", "scale", "spike", "stuck", "noise"])
            if kind == "dropout":
                syn_x[idx, :, ch] = 0.0
            elif kind == "scale":
                syn_x[idx, :, ch] *= rng.uniform(0.5, 0.8)
            elif kind == "spike":
                loc = int(rng.integers(0, win_len))
                syn_x[idx, loc, ch] += rng.choice([-1, 1]) * 6.0 * (feat_std[ch] + 1e-6)
            elif kind == "stuck":
                syn_x[idx, :, ch] = syn_x[idx, 0, ch]
            elif kind == "noise":
                syn_x[idx, :, ch] += rng.normal(0.0, 0.5 * (feat_std[ch] + 1e-6), size=win_len)
        return syn_x, syn_y

    def get_test_windows(
        self,
        mode: str = "IPPT",
        label_mode: str = "whole_file",
    ) -> Dict[str, Any]:
        suffix = self._suffix(mode)
        healthy_stem = gpvs_data.HEALTHY_STEMS[suffix]
        test_idx = self._dataset["splits"][suffix]["test"]

        mode_stems = [s for s in gpvs_data.STEMS if s.endswith(suffix)]
        all_windows: Dict[str, np.ndarray] = {}
        all_times: Dict[str, np.ndarray] = {}
        all_labels: Dict[str, np.ndarray] = {}
        for stem in mode_stems:
            w = self._dataset["windows"][stem]
            t = self._dataset["times"][stem]
            all_windows[stem] = w
            all_times[stem] = t
            all_labels[stem] = gpvs_data.get_labels(stem, label_mode, times=t)

        return {
            "mode": gpvs_data.MODES[suffix],
            "suffix": suffix,
            "healthy_stem": healthy_stem,
            "healthy_test_windows": all_windows[healthy_stem][test_idx],
            "healthy_test_times": all_times[healthy_stem][test_idx],
            "healthy_test_indices": test_idx,
            "all_windows": all_windows,
            "all_times": all_times,
            "all_labels": all_labels,
            "splits": self._dataset["splits"][suffix],
            "scaler": self._dataset["scalers"][suffix],
        }

    @property
    def raw_dataset(self) -> Dict[str, Any]:
        """Expose underlying frozen build_dataset() output for regression verification."""
        return self._dataset


def compute_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the 14 label-free physics-informed features defined in configs/d2_search_spaces.json.

    - P_k = S{k}_A * S{k}_V
    - P_norm_k = P_k / max(SolRad, 20.0)
    - dI_k = S{k}_A - mean(S{j}_A for j != k)
    - dV_12 = S1_V - S2_V, dV_34 = S3_V - S4_V
    """
    out = pd.DataFrame(index=df.index)
    for k in (1, 2, 3, 4):
        out[f"P{k}"] = df[f"S{k}_A"] * df[f"S{k}_V"]
    sol_safe = np.maximum(df["SolRad"].to_numpy(dtype=np.float64), 20.0)
    for k in (1, 2, 3, 4):
        out[f"P_norm_{k}"] = out[f"P{k}"].to_numpy(dtype=np.float64) / sol_safe
    currents = np.column_stack([df[f"S{k}_A"].to_numpy(dtype=np.float64) for k in (1, 2, 3, 4)])
    total_i = np.sum(currents, axis=1)
    for idx, k in enumerate((1, 2, 3, 4)):
        other_mean = (total_i - currents[:, idx]) / 3.0
        out[f"dI_{k}"] = currents[:, idx] - other_mean
    out["dV_12"] = df["S1_V"] - df["S2_V"]
    out["dV_34"] = df["S3_V"] - df["S4_V"]
    return out


class FHCAdapter(BasePVDataset):
    """Dataset 2 (FHC Twin-Plant) adapter with strict train-only fitting and test lock.

    - Reads split days from configs/d2_splits.json and windowing defaults from
      configs/d2_search_spaces.json.
    - Loads ONLY train.csv during initialization.
    - test.csv is NEVER opened unless get_test_windows() receives allow_test set to True
      (permitted only in Phase 12 evaluation scripts).
    - StandardScaler is fitted ONLY on raw rows belonging to train_days.
    - Windows are extracted per contiguous segment within each split so no window
      ever crosses a timestamp gap (> 30 s) or a split boundary.
    """

    def __init__(
        self,
        split_scheme: str = "chronological",
        feature_names: Optional[Sequence[str]] = None,
        window_length: Optional[int] = None,
        stride: Optional[int] = None,
        splits_config_path: Optional[Path] = None,
        search_config_path: Optional[Path] = None,
    ) -> None:
        cfg_path = splits_config_path or (CONFIGS_DIR / "d2_splits.json")
        search_path = search_config_path or (CONFIGS_DIR / "d2_search_spaces.json")
        self.splits_config = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.search_config = json.loads(search_path.read_text(encoding="utf-8"))

        if split_scheme not in self.splits_config["splits"]:
            raise ValueError(
                f"Unknown split_scheme {split_scheme!r}; expected one of "
                f"{list(self.splits_config['splits'].keys())}"
            )
        self.split_scheme = split_scheme
        self.split_spec = self.splits_config["splits"][split_scheme]

        default_wl = int(self.search_config["window_lengths"][0])
        stride_frac = float(self.search_config["stride_fraction"])
        self.window_length = int(window_length) if window_length is not None else default_wl
        self.stride = int(stride) if stride is not None else max(1, int(round(self.window_length * stride_frac)))
        self.max_gap_seconds = float(self.splits_config["max_gap_seconds"])

        self.features: List[str] = list(feature_names) if feature_names is not None else list(D2_ALL_FEATURES)
        if "anomaly_class" in self.features or "timestamp" in self.features:
            raise ValueError("Label or timestamp columns must never be in model features.")

        train_path = RAW_D2_DIR / "train.csv"
        if not train_path.exists():
            raise FileNotFoundError(f"Missing {train_path}")

        df_tr = pd.read_csv(train_path)
        if not bool((df_tr["anomaly_class"] == 0).all()):
            raise RuntimeError("train.csv contains non-zero anomaly_class rows.")
        df_tr["timestamp"] = pd.to_datetime(df_tr["timestamp"])
        df_tr["_date_str"] = df_tr["timestamp"].dt.date.astype(str)
        df_tr["_orig_row_idx"] = np.arange(len(df_tr), dtype=np.int64)

        # Attach physics features if any requested feature is not in raw columns
        if any(f not in df_tr.columns for f in self.features):
            phys = compute_physics_features(df_tr)
            for col in phys.columns:
                df_tr[col] = phys[col]

        train_days = set(self.split_spec["train_days"])
        cal_days = set(self.split_spec["calibration_days"])
        val_days = set(self.split_spec["val_days"])

        if (train_days & cal_days) or (train_days & val_days) or (cal_days & val_days):
            raise RuntimeError("Split day sets in d2_splits.json overlap.")

        df_train_rows = df_tr[df_tr["_date_str"].isin(train_days)].copy()
        df_cal_rows = df_tr[df_tr["_date_str"].isin(cal_days)].copy()
        df_val_rows = df_tr[df_tr["_date_str"].isin(val_days)].copy()

        self.train_raw_row_indices_ = df_train_rows["_orig_row_idx"].to_numpy(dtype=np.int64)
        self.cal_raw_row_indices_ = df_cal_rows["_orig_row_idx"].to_numpy(dtype=np.int64)
        self.val_raw_row_indices_ = df_val_rows["_orig_row_idx"].to_numpy(dtype=np.int64)

        # Fit StandardScaler ONLY on healthy training rows
        self.scaler_ = StandardScaler().fit(df_train_rows[self.features].to_numpy(dtype=np.float64))
        if int(self.scaler_.n_samples_seen_) != len(df_train_rows):
            raise RuntimeError(
                f"Scaler saw {self.scaler_.n_samples_seen_} rows, expected {len(df_train_rows)}"
            )

        # Transform and window each split independently per contiguous timestamp segment
        self._train_X, self._train_times = self._window_split_df(df_train_rows)
        self._cal_X, self._cal_times = self._window_split_df(df_cal_rows)
        self._val_X, self._val_times = self._window_split_df(df_val_rows)

    def _window_split_df(self, df_split: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        df_scaled = df_split.copy()
        df_scaled[self.features] = self.scaler_.transform(
            df_split[self.features].to_numpy(dtype=np.float64)
        )
        # Sort by timestamp and partition where adjacent rows differ by > max_gap_seconds
        df_scaled = df_scaled.sort_values("timestamp").reset_index(drop=True)
        segments = partition_into_continuous_segments(df_scaled, max_gap_seconds=self.max_gap_seconds)

        xs: List[np.ndarray] = []
        ts_list: List[np.ndarray] = []
        for seg in segments:
            wx, _, st, et = extract_windows_from_segment(
                seg,
                features=self.features,
                window_length=self.window_length,
                stride=self.stride,
            )
            if wx.shape[0] > 0:
                xs.append(wx.astype(np.float32))
                ts_list.append(np.column_stack((st, et)))

        if not xs:
            return (
                np.empty((0, self.window_length, len(self.features)), dtype=np.float32),
                np.empty((0, 2), dtype="datetime64[ns]"),
            )
        return np.concatenate(xs, axis=0), np.concatenate(ts_list, axis=0)

    def get_train_windows(self, **kwargs: Any) -> Tuple[np.ndarray, np.ndarray]:
        return self._train_X, self._train_times

    def get_calibration_windows(self, **kwargs: Any) -> Tuple[np.ndarray, np.ndarray]:
        return self._cal_X, self._cal_times

    def get_val_windows(self, **kwargs: Any) -> Tuple[np.ndarray, np.ndarray]:
        return self._val_X, self._val_times

    def get_synthetic_val_windows(
        self, seed: int = 9001, contamination: float = 0.05, **kwargs: Any
    ) -> Tuple[np.ndarray, np.ndarray]:
        if seed in D2_MODEL_SEEDS:
            raise ValueError(
                f"Synthetic validation seed {seed} must be isolated from model seeds {sorted(D2_MODEL_SEEDS)}"
            )
        syn_X, syn_y = generate_synthetic_anomalies(
            self._val_X,
            feature_names=self.features,
            seed=seed,
            contamination=contamination,
        )
        return syn_X.astype(np.float32), syn_y.astype(np.int8)

    def get_test_windows(self, allow_test: bool = False, **kwargs: Any) -> Dict[str, Any]:
        """Load and window test.csv ONLY when allow_test is True (Phase 12 evaluation only)."""
        if allow_test is not True:
            raise PermissionError(
                "FHCAdapter.get_test_windows() is locked until Phase 12 final evaluation. "
                "Only Phase 12 evaluation scripts may unlock test.csv."
            )
        test_path = RAW_D2_DIR / "test.csv"
        if not test_path.exists():
            raise FileNotFoundError(f"Missing {test_path}")

        df_te = pd.read_csv(test_path)
        df_te["timestamp"] = pd.to_datetime(df_te["timestamp"])
        if any(f not in df_te.columns for f in self.features):
            phys = compute_physics_features(df_te)
            for col in phys.columns:
                df_te[col] = phys[col]
        df_te_scaled = df_te.copy()
        df_te_scaled[self.features] = self.scaler_.transform(
            df_te[self.features].to_numpy(dtype=np.float64)
        )
        segments = partition_into_continuous_segments(df_te_scaled, max_gap_seconds=self.max_gap_seconds)

        xs: List[np.ndarray] = []
        ys: List[np.ndarray] = []
        ts_list: List[np.ndarray] = []
        row_starts: List[np.ndarray] = []
        cum_offset = 0
        for seg in segments:
            wx, wy, st, et = extract_windows_from_segment(
                seg,
                features=self.features,
                window_length=self.window_length,
                stride=self.stride,
            )
            if wx.shape[0] > 0:
                xs.append(wx.astype(np.float32))
                ys.append(wy.astype(np.int8))
                ts_list.append(np.column_stack((st, et)))
                starts = np.arange(0, len(seg) - self.window_length + 1, self.stride) + cum_offset
                row_starts.append(starts)
            cum_offset += len(seg)

        return {
            "windows": np.concatenate(xs, axis=0),
            "window_labels": np.concatenate(ys, axis=0),
            "times": np.concatenate(ts_list, axis=0),
            "window_row_starts": np.concatenate(row_starts, axis=0),
            "point_labels": df_te["anomaly_class"].to_numpy(dtype=np.int8),
            "point_timestamps": df_te["timestamp"].to_numpy(),
        }
