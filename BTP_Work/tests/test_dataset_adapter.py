"""Unit tests for Phase 9 dataset adapters, configs, and leakage guards.

Run with:
    .venv\\Scripts\\python.exe tests\\test_dataset_adapter.py
"""

from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import data as gpvs_data
from src.dataset_adapter import BaseAnomalyDetector, FHCAdapter, GPVSAdapter


class _DummyNormDetector(BaseAnomalyDetector):
    """Minimal detector for testing BaseAnomalyDetector fit/score/threshold scope."""

    def __init__(self) -> None:
        super().__init__(name="DummyNorm")
        self.center_: np.ndarray | None = None

    def fit(self, X_train: np.ndarray, **kwargs) -> "_DummyNormDetector":
        self.center_ = np.mean(X_train, axis=(0, 1))
        self.is_fitted_ = True
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        if self.center_ is None:
            raise RuntimeError("Not fitted")
        diff = X.astype(np.float64) - self.center_[None, None, :]
        return np.mean(np.square(diff), axis=(1, 2))


def test_configs_exist_and_valid():
    configs_dir = PROJECT_ROOT / "configs"
    for fname in ("d2_splits.json", "d2_search_spaces.json", "d2_selection_criteria.json"):
        p = configs_dir / fname
        assert p.exists(), f"Missing config file: {p}"
        json.loads(p.read_text(encoding="utf-8"))


def test_no_window_crosses_timestamp_gap():
    for scheme in ("chronological", "blocked_by_day"):
        fhc = FHCAdapter(split_scheme=scheme)
        expected_span_ns = np.timedelta64((fhc.window_length - 1) * 30, "s")
        for split_name, getter in (
            ("train", fhc.get_train_windows),
            ("calibration", fhc.get_calibration_windows),
            ("val", fhc.get_val_windows),
        ):
            X, times = getter()
            assert X.shape[0] > 0, f"{scheme}/{split_name} produced 0 windows"
            spans = times[:, 1] - times[:, 0]
            assert np.all(spans == expected_span_ns), (
                f"{scheme}/{split_name}: window crossed a timestamp gap! "
                f"Expected span {expected_span_ns}, got min={spans.min()}, max={spans.max()}"
            )


def test_splits_share_no_raw_samples():
    for scheme in ("chronological", "blocked_by_day"):
        fhc = FHCAdapter(split_scheme=scheme)
        t_idx = set(fhc.train_raw_row_indices_.tolist())
        c_idx = set(fhc.cal_raw_row_indices_.tolist())
        v_idx = set(fhc.val_raw_row_indices_.tolist())
        assert len(t_idx & c_idx) == 0, f"{scheme}: train and cal share raw samples"
        assert len(t_idx & v_idx) == 0, f"{scheme}: train and val share raw samples"
        assert len(c_idx & v_idx) == 0, f"{scheme}: cal and val share raw samples"

        # Also check chronological timestamp disjointness for chronological scheme
        if scheme == "chronological":
            _, t_ts = fhc.get_train_windows()
            _, c_ts = fhc.get_calibration_windows()
            _, v_ts = fhc.get_val_windows()
            assert t_ts[:, 1].max() < c_ts[:, 0].min(), "chronological: train overlaps cal timestamps"
            assert c_ts[:, 1].max() < v_ts[:, 0].min(), "chronological: cal overlaps val timestamps"

    gpvs = GPVSAdapter()
    for mode in ("IPPT", "MPPT"):
        _, t_ts = gpvs.get_train_windows(mode=mode)
        _, v_ts = gpvs.get_val_windows(mode=mode)
        te = gpvs.get_test_windows(mode=mode)
        te_ts = te["healthy_test_times"]
        assert t_ts[:, 1].max() < v_ts[:, 0].min(), f"GPVS {mode}: train overlaps val"
        assert v_ts[:, 1].max() < te_ts[:, 0].min(), f"GPVS {mode}: val overlaps test"


def test_scaler_fit_scope_train_only():
    fhc = FHCAdapter(split_scheme="chronological")
    assert int(fhc.scaler_.n_samples_seen_) == len(fhc.train_raw_row_indices_), (
        "Scaler n_samples_seen_ does not match train_raw_row_indices_"
    )
    # Recompute mean directly from train.csv train_raw_row_indices_
    df_tr = pd.read_csv(PROJECT_ROOT / "data" / "raw" / "dataset2_fhc" / "train.csv")
    train_vals = df_tr.iloc[fhc.train_raw_row_indices_][fhc.features].to_numpy(dtype=np.float64)
    expected_mean = np.mean(train_vals, axis=0)
    max_diff = float(np.max(np.abs(fhc.scaler_.mean_ - expected_mean)))
    assert max_diff < 1e-10, f"Scaler mean mismatch vs train-only rows: {max_diff}"


def test_threshold_fit_scope_val_only():
    fhc = FHCAdapter(split_scheme="chronological")
    X_tr, _ = fhc.get_train_windows()
    X_val, _ = fhc.get_val_windows()

    det = _DummyNormDetector()
    try:
        det.fit_threshold(X_val)
        raise AssertionError("Expected RuntimeError when calling fit_threshold before fit")
    except RuntimeError:
        pass

    det.fit(X_tr)
    try:
        det.predict(X_val)
        raise AssertionError("Expected RuntimeError when calling predict before fit_threshold")
    except RuntimeError:
        pass

    tau = det.fit_threshold(X_val, quantile=0.99)
    expected_tau = float(np.quantile(det.score(X_val), 0.99))
    assert abs(tau - expected_tau) < 1e-12, f"Threshold {tau} != val q99 {expected_tau}"


def test_no_label_column_as_detector_input():
    fhc = FHCAdapter(split_scheme="chronological")
    assert "anomaly_class" not in fhc.features
    assert "timestamp" not in fhc.features

    try:
        FHCAdapter(feature_names=["S1_A", "anomaly_class"])
        raise AssertionError("Expected ValueError when anomaly_class is in feature_names")
    except ValueError:
        pass

    for method_name in ("fit", "score", "fit_threshold", "predict"):
        sig = inspect.signature(getattr(BaseAnomalyDetector, method_name))
        param_names = set(sig.parameters.keys())
        assert "y" not in param_names and "labels" not in param_names, (
            f"BaseAnomalyDetector.{method_name} must not accept labels"
        )


def test_synthetic_anomaly_reproducibility_and_seed_isolation():
    fhc = FHCAdapter(split_scheme="chronological")
    syn_x1, syn_y1 = fhc.get_synthetic_val_windows(seed=9001, contamination=0.05)
    syn_x2, syn_y2 = fhc.get_synthetic_val_windows(seed=9001, contamination=0.05)
    syn_x3, syn_y3 = fhc.get_synthetic_val_windows(seed=9002, contamination=0.05)

    assert np.array_equal(syn_x1, syn_x2), "Same seed produced different synthetic windows"
    assert np.array_equal(syn_y1, syn_y2), "Same seed produced different synthetic labels"
    assert not np.array_equal(syn_y1, syn_y3) or not np.array_equal(syn_x1, syn_x3), (
        "Different seeds produced identical synthetic anomalies"
    )

    for model_seed in (0, 1, 2, 3, 4):
        try:
            fhc.get_synthetic_val_windows(seed=model_seed)
            raise AssertionError(f"Expected ValueError for non-isolated model seed {model_seed}")
        except ValueError:
            pass

    gpvs = GPVSAdapter()
    gs1, gy1 = gpvs.get_synthetic_val_windows(seed=9001, mode="IPPT")
    gs2, gy2 = gpvs.get_synthetic_val_windows(seed=9001, mode="IPPT")
    assert np.array_equal(gs1, gs2) and np.array_equal(gy1, gy2)
    for model_seed in (0, 1, 2):
        try:
            gpvs.get_synthetic_val_windows(seed=model_seed, mode="IPPT")
            raise AssertionError(f"Expected ValueError for GPVS model seed {model_seed}")
        except ValueError:
            pass


def test_allow_test_guard_in_src():
    """A1: allow_test=True may appear ONLY in src/d2_eval_test_S.py and src/d2_protocol_R.py."""
    import re
    allowed = {"d2_eval_test_S.py", "d2_protocol_R.py"}
    src_dir = PROJECT_ROOT / "src"
    pattern = re.compile(r"allow_test\s*=\s*True")
    offenders = []
    for py_file in sorted(src_dir.glob("*.py")):
        if py_file.name in allowed:
            continue
        text = py_file.read_text(encoding="utf-8")
        if pattern.search(text):
            offenders.append(py_file.name)
    assert not offenders, f"allow_test=True found in disallowed src files: {offenders}"


def test_fhc_test_csv_blocked_without_allow_test():
    fhc = FHCAdapter(split_scheme="chronological")
    try:
        fhc.get_test_windows()
        raise AssertionError("Expected PermissionError without allow_test=True")
    except PermissionError:
        pass

    try:
        fhc.get_test_windows(allow_test=False)
        raise AssertionError("Expected PermissionError with allow_test=False")
    except PermissionError:
        pass


def test_gpvs_adapter_matches_frozen_data():
    frozen = gpvs_data.build_dataset(verbose=False)
    adapter = GPVSAdapter(verbose=False)

    for mode, suffix in (("IPPT", "L"), ("MPPT", "M")):
        stem = gpvs_data.HEALTHY_STEMS[suffix]
        tr_x, tr_t = adapter.get_train_windows(mode=mode)
        va_x, va_t = adapter.get_val_windows(mode=mode)
        te = adapter.get_test_windows(mode=mode, label_mode="whole_file")

        assert np.array_equal(tr_x, frozen["windows"][stem][frozen["splits"][suffix]["train"]])
        assert np.array_equal(va_x, frozen["windows"][stem][frozen["splits"][suffix]["val"]])
        assert np.array_equal(
            te["healthy_test_windows"],
            frozen["windows"][stem][frozen["splits"][suffix]["test"]],
        )
        for s in [k for k in gpvs_data.STEMS if k.endswith(suffix)]:
            assert np.array_equal(te["all_windows"][s], frozen["windows"][s])
            assert np.array_equal(te["all_times"][s], frozen["times"][s])
            expected_lbl = gpvs_data.get_labels(s, "whole_file", times=frozen["times"][s])
            assert np.array_equal(te["all_labels"][s], expected_lbl)


def run_all_tests():
    tests = [
        ("test_configs_exist_and_valid", test_configs_exist_and_valid),
        ("test_no_window_crosses_timestamp_gap", test_no_window_crosses_timestamp_gap),
        ("test_splits_share_no_raw_samples", test_splits_share_no_raw_samples),
        ("test_scaler_fit_scope_train_only", test_scaler_fit_scope_train_only),
        ("test_threshold_fit_scope_val_only", test_threshold_fit_scope_val_only),
        ("test_no_label_column_as_detector_input", test_no_label_column_as_detector_input),
        (
            "test_synthetic_anomaly_reproducibility_and_seed_isolation",
            test_synthetic_anomaly_reproducibility_and_seed_isolation,
        ),
        (
            "test_allow_test_guard_in_src",
            test_allow_test_guard_in_src,
        ),
        (
            "test_fhc_test_csv_blocked_without_allow_test",
            test_fhc_test_csv_blocked_without_allow_test,
        ),
        ("test_gpvs_adapter_matches_frozen_data", test_gpvs_adapter_matches_frozen_data),
    ]
    passed = 0
    for name, fn in tests:
        fn()
        print(f"[PASS] {name}")
        passed += 1
    print(f"All {passed}/{len(tests)} dataset adapter unit tests PASSED.")


if __name__ == "__main__":
    run_all_tests()
