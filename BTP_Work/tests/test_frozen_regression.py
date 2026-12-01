"""Tier 1 Regression Test for Frozen Dataset 1 Pipeline.

Re-runs src/phase5_eval.py functions using the existing frozen score archives
in results/, compares in-memory recomputed DataFrames against the saved CSVs
within tolerance (1e-6).
Does not modify any frozen code, project files, or re-extract raw archives.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

def test_tier1_regression():
    saved_results_dir = PROJECT_ROOT / "results"
    phase5_script = PROJECT_ROOT / "src" / "phase5_eval.py"

    assert phase5_script.exists(), f"Missing {phase5_script}"

    # Target comparison files
    files_to_compare = [
        "average_primary_IPPT.csv",
        "average_primary_MPPT.csv",
        "per_fault_primary_IPPT.csv",
        "per_fault_primary_MPPT.csv",
        "within_run_IPPT.csv",
        "within_run_MPPT.csv",
    ]

    for fname in files_to_compare:
        assert (saved_results_dir / fname).exists(), f"Missing saved reference file: {fname}"

    print("Executing Phase 5 re-evaluation against saved score archives...")

    p5 = load_module("phase5_eval_runner", phase5_script)
    p5.build_column_lists()

    # Execute evaluation calculations directly from frozen score archives
    per_fault_primary, average_primary = p5.evaluate_primary()
    within_run, within_average = p5.evaluate_within_run()

    recomputed = {
        "average_primary_IPPT.csv": average_primary["IPPT"],
        "average_primary_MPPT.csv": average_primary["MPPT"],
        "per_fault_primary_IPPT.csv": per_fault_primary["IPPT"],
        "per_fault_primary_MPPT.csv": per_fault_primary["MPPT"],
        "within_run_IPPT.csv": within_run["IPPT"],
        "within_run_MPPT.csv": within_run["MPPT"],
    }

    # Compare recomputed DataFrames directly with saved CSVs
    mismatches = []
    for fname in files_to_compare:
        saved_df = pd.read_csv(saved_results_dir / fname)
        fresh_df = recomputed[fname]

        assert saved_df.shape == fresh_df.shape, (
            f"Shape mismatch for {fname}: saved {saved_df.shape} vs fresh {fresh_df.shape}"
        )

        for col in saved_df.columns:
            s_saved = saved_df[col]
            s_fresh = fresh_df[col]

            # Boolean check
            if s_saved.dtype == bool or s_fresh.dtype == bool:
                if not np.array_equal(s_saved.astype(bool), s_fresh.astype(bool)):
                    mismatches.append(f"{fname} bool mismatch in {col}")
                continue

            # Numeric check
            s_saved_num = pd.to_numeric(s_saved, errors="coerce")
            s_fresh_num = pd.to_numeric(s_fresh, errors="coerce")

            if s_saved_num.notna().sum() > 0:
                saved_vals = s_saved_num.to_numpy(dtype=float)
                fresh_vals = s_fresh_num.to_numpy(dtype=float)

                nan_mask = np.isnan(saved_vals)
                assert np.array_equal(nan_mask, np.isnan(fresh_vals)), f"{fname} NaN mismatch in {col}"

                valid_mask = ~nan_mask
                if np.any(valid_mask):
                    diff = np.abs(saved_vals[valid_mask] - fresh_vals[valid_mask])
                    max_diff = np.nanmax(diff)
                    if max_diff > 1e-6:
                        mismatches.append(f"{fname} col {col}: max abs diff = {max_diff:.8e}")
            else:
                # Text comparison
                saved_str = s_saved.fillna("").astype(str).tolist()
                fresh_str = s_fresh.fillna("").astype(str).tolist()
                if saved_str != fresh_str:
                    mismatches.append(f"{fname} text mismatch in {col}")

    if mismatches:
        raise AssertionError("Regression test failed with mismatches:\n" + "\n".join(mismatches))

    print("Tier 1 Regression Test PASSED: All 6 result tables recomputed and matched within 1e-6.")

if __name__ == "__main__":
    test_tier1_regression()
