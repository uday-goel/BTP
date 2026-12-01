"""Dataset 2 (FHC Twin-Plant) data loader, windowing, splits, and synthetic anomaly generation.

Pure Python & NumPy/Pandas/Scipy implementation.
Conforms to AGENTS.md v2 (healthy-only fitting, chronological whole-day splits,
zero windows spanning time gaps > 30 s).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_D2_DIR = PROJECT_ROOT / "data" / "raw" / "dataset2_fhc"

ELECTRICAL_CHANNELS = ["S1_A", "S1_V", "S2_A", "S2_V", "S3_A", "S3_V", "S4_A", "S4_V"]
WEATHER_CHANNELS = ["SolRad", "T_o", "W_Dir", "W_Speed"]
ALL_FEATURES = ELECTRICAL_CHANNELS + WEATHER_CHANNELS


def load_d2_raw() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw train.csv and test.csv from data/raw/dataset2_fhc."""
    train_path = RAW_D2_DIR / "train.csv"
    test_path = RAW_D2_DIR / "test.csv"
    if not train_path.exists():
        raise FileNotFoundError(f"Missing {train_path}")
    if not test_path.exists():
        raise FileNotFoundError(f"Missing {test_path}")

    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)

    df_train["timestamp"] = pd.to_datetime(df_train["timestamp"])
    df_test["timestamp"] = pd.to_datetime(df_test["timestamp"])
    return df_train, df_test


def partition_into_continuous_segments(df: pd.DataFrame, max_gap_seconds: float = 30.0) -> List[pd.DataFrame]:
    """Split dataframe into contiguous sub-dataframes where adjacent timestamps <= max_gap_seconds."""
    dt = df["timestamp"].diff().dt.total_seconds()
    gap_indices = df.index[dt > max_gap_seconds].tolist()
    segments = []
    start_idx = 0
    for g_idx in gap_indices:
        segments.append(df.iloc[start_idx:g_idx].copy().reset_index(drop=True))
        start_idx = g_idx
    segments.append(df.iloc[start_idx:].copy().reset_index(drop=True))
    return segments


def extract_windows_from_segment(
    segment: pd.DataFrame,
    features: List[str],
    window_length: int = 100,
    stride: int = 10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cut sliding windows from a continuous segment without crossing boundaries."""
    n_samples = len(segment)
    if n_samples < window_length:
        return (
            np.empty((0, window_length, len(features)), dtype=np.float64),
            np.empty((0,), dtype=int),
            np.empty((0,), dtype="datetime64[ns]"),
            np.empty((0,), dtype="datetime64[ns]"),
        )

    starts = list(range(0, n_samples - window_length + 1, stride))
    X_vals = segment[features].to_numpy(dtype=np.float64)
    labels = segment["anomaly_class"].to_numpy(dtype=int) if "anomaly_class" in segment.columns else np.zeros(n_samples, dtype=int)
    ts = segment["timestamp"].to_numpy()

    windows_X = []
    windows_y = []
    start_ts = []
    end_ts = []

    for s in starts:
        e = s + window_length
        windows_X.append(X_vals[s:e])
        # Majority vote label for window
        win_labels = labels[s:e]
        # Any anomaly counts or majority
        maj_label = np.bincount(win_labels).argmax()
        windows_y.append(maj_label)
        start_ts.append(ts[s])
        end_ts.append(ts[e - 1])

    return (
        np.array(windows_X, dtype=np.float64),
        np.array(windows_y, dtype=int),
        np.array(start_ts, dtype="datetime64[ns]"),
        np.array(end_ts, dtype="datetime64[ns]"),
    )


def generate_synthetic_anomalies(
    windows: np.ndarray,
    feature_names: List[str],
    seed: int = 42,
    contamination: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """Inject synthetic anomalies into healthy validation windows following Bradl recipes.
    
    Operates strictly on electrical channels. Emulates:
    - Dropouts: set values to zero
    - Scaling: factor 0.5 to 0.8
    - Spikes: +/- 6 empirical standard deviations
    - Stuck sensor: repeat first value across window
    - Additive noise: Gaussian noise with std = 0.5 empirical std
    """
    rng = np.random.default_rng(seed)
    n_windows, window_len, n_features = windows.shape
    syn_windows = windows.copy()
    syn_labels = np.zeros(n_windows, dtype=int)

    n_anom = int(np.round(n_windows * contamination))
    anom_indices = rng.choice(n_windows, size=n_anom, replace=False)

    # Calculate empirical std per feature from clean windows
    feat_std = np.std(windows, axis=(0, 1))

    elec_indices = [i for i, f in enumerate(feature_names) if f in ELECTRICAL_CHANNELS]
    if not elec_indices:
        elec_indices = list(range(n_features))

    for idx in anom_indices:
        syn_labels[idx] = 1
        anom_type = rng.choice(["dropout", "scale", "spike", "stuck", "noise"])
        # select 1 to 3 electrical channels
        k_channels = rng.integers(1, min(3, len(elec_indices)) + 1)
        selected_channels = rng.choice(elec_indices, size=k_channels, replace=False)

        for ch in selected_channels:
            if anom_type == "dropout":
                syn_windows[idx, :, ch] = 0.0
            elif anom_type == "scale":
                scale_factor = rng.uniform(0.5, 0.8)
                syn_windows[idx, :, ch] *= scale_factor
            elif anom_type == "spike":
                spike_loc = rng.integers(0, window_len)
                sign = rng.choice([-1, 1])
                syn_windows[idx, spike_loc, ch] += sign * 6.0 * feat_std[ch]
            elif anom_type == "stuck":
                syn_windows[idx, :, ch] = syn_windows[idx, 0, ch]
            elif anom_type == "noise":
                noise = rng.normal(0.0, 0.5 * (feat_std[ch] + 1e-6), size=window_len)
                syn_windows[idx, :, ch] += noise

    return syn_windows, syn_labels
