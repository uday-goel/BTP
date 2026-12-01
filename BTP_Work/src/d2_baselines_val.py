"""Phase 10 (Revised): Dataset 2 baselines, VALIDATION ONLY.

Conforms to AGENTS.md v2 and amendments A1-A9:
- Never opens test.csv.
- Evaluates all 9 classical methods + DenseAE + DAE across all 5 feature sets,
  window lengths {12, 30, 60}, and predefined grids in configs/d2_search_spaces.json.
- Uses 10 synthetic validation seeds (9001-9010) and leave-one-day-out 5-fold
  cross-fitting over the 5 validation days (A2, A3).
- Resumable via results/v2/d2_baselines_grid_cache.jsonl and logs to logs/d2_baselines_val.log.
- Saves results/v2/frozen_baselines_d2.json, results/v2/d2_baselines_validation.csv,
  and validation score archives in results/v2/.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("KERAS_HOME", str(PROJECT_ROOT / ".keras_cache"))

import itertools  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from typing import Any, Dict, List, Tuple  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.d2_pipeline import (  # noqa: E402
    DAEDetector,
    DenseAEDetector,
    EllipticEnvelopeDetector,
    HBOSDetector,
    IsolationForestDetector,
    KMeansDetector,
    KNNDetector,
    LocalOutlierFactorDetector,
    MahalanobisDetector,
    PCAReconstructionDetector,
    RandomDetector,
    compute_config_hash,
    cross_fit_decision_rule,
    generate_point_synthetic_val,
    load_configs,
    load_d2_train_only,
    map_window_scores_to_points,
    prepare_split_bundle,
)

RESULTS_V2_DIR = PROJECT_ROOT / "results" / "v2"
LOGS_DIR = PROJECT_ROOT / "logs"
LOG_PATH = LOGS_DIR / "d2_baselines_val.log"
CACHE_PATH = RESULTS_V2_DIR / "d2_baselines_grid_cache_v2.jsonl"
FROZEN_JSON_PATH = RESULTS_V2_DIR / "frozen_baselines_d2.json"
VAL_CSV_PATH = RESULTS_V2_DIR / "d2_baselines_validation.csv"

STOCHASTIC_METHODS = {"IsolationForest", "KMeans", "DenseAE", "DAE", "Random"}


def log_line(msg: str) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"{stamp} {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")


def expand_grid(grid: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
    keys = list(grid.keys())
    vals = [grid[k] for k in keys]
    return [dict(zip(keys, combo)) for combo in itertools.product(*vals)]


def build_detector(method: str, params: Dict[str, Any], seed: int = 0) -> Any:
    if method == "EllipticEnvelope":
        return EllipticEnvelopeDetector(seed=seed, **params)
    if method == "IsolationForest":
        return IsolationForestDetector(seed=seed, **params)
    if method == "LocalOutlierFactor":
        return LocalOutlierFactorDetector(**params)
    if method == "HBOS":
        return HBOSDetector(**params)
    if method == "KNN":
        return KNNDetector(**params)
    if method == "KMeans":
        return KMeansDetector(seed=seed, **params)
    if method == "PCA_Reconstruction":
        return PCAReconstructionDetector(**params)
    if method == "Mahalanobis":
        return MahalanobisDetector(**params)
    if method == "Random":
        return RandomDetector(seed=seed)
    if method == "DenseAE":
        return DenseAEDetector(seed=seed, **params)
    if method == "DAE":
        return DAEDetector(seed=seed, **params)
    raise ValueError(f"Unknown method: {method}")


def score_detector_points(
    det: Any,
    X: np.ndarray,
    row_idx: np.ndarray,
    n_points: int,
    mapping: str,
) -> Tuple[np.ndarray, float]:
    """Score windows and map to points; returns (point_scores, inference_ms_per_window)."""
    t0 = time.perf_counter()
    if mapping == "per_timestep_error":
        raw_scores = det.score_per_timestep(X)
    else:
        raw_scores = det.score(X)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_win = elapsed_ms / max(len(X), 1)
    pt_scores = map_window_scores_to_points(raw_scores, row_idx, n_points, mode=mapping)
    return pt_scores, ms_per_win


def main() -> None:
    RESULTS_V2_DIR.mkdir(parents=True, exist_ok=True)
    splits_cfg, spaces_cfg, criteria_cfg = load_configs()
    syn_spec = criteria_cfg["protocol_S"]["synthetic_generation_spec"]
    syn_seeds: List[int] = list(criteria_cfg["protocol_S"]["primary_criterion"]["synthetic_seeds"])
    model_seeds: List[int] = list(spaces_cfg["seeds_d2"])
    threshold_rules: List[str] = list(criteria_cfg["protocol_S"]["cross_fitted_decision_selection"]["threshold_rules_candidate_set"])
    smoothing_cands: List[str] = list(criteria_cfg["protocol_S"]["cross_fitted_decision_selection"]["smoothing_candidate_set"])

    log_line("=== Phase 10 (Revised): Dataset 2 Validation-Only Baselines ===")
    df_tr = load_d2_train_only()

    methods_meta: Dict[str, Dict[str, Any]] = {}
    for m, spec in spaces_cfg["classical_methods"].items():
        methods_meta[m] = spec
    for m in ("DenseAE", "DAE"):
        methods_meta[m] = spaces_cfg["deep_methods"][m]

    feature_set_names = list(spaces_cfg["feature_sets"].keys())
    window_lengths = [int(w) for w in spaces_cfg["window_lengths"]]

    # Load resumable grid cache
    cache: Dict[str, Dict[str, Any]] = {}
    if CACHE_PATH.exists():
        for line in CACHE_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                cache[rec["combo_key"]] = rec
        log_line(f"Loaded {len(cache)} cached grid evaluations from {CACHE_PATH.name}.")

    # Prebuild split bundles & 10 synthetic copies per (feature_set, window_length)
    for fs_name in feature_set_names:
        for wl in window_lengths:
            bundle = prepare_split_bundle(df_tr, fs_name, wl, splits_cfg, spaces_cfg, split_scheme="chronological")
            n_val_pts = len(bundle["df_val_raw"])
            syn_bundles = [
                generate_point_synthetic_val(
                    bundle["df_val_raw"],
                    feature_set_name=fs_name,
                    feature_names=bundle["feature_names"],
                    scaler=bundle["scaler"],
                    window_length=wl,
                    stride=bundle["stride"],
                    syn_spec=syn_spec,
                    seed=s_seed,
                    max_gap_seconds=bundle["max_gap_seconds"],
                )
                for s_seed in syn_seeds
            ]
            log_line(
                f"Prepared bundle fs={fs_name}, wl={wl}: "
                f"train={bundle['train_X'].shape}, val={bundle['val_X'].shape}, syn_seeds={len(syn_bundles)}"
            )

            for method, m_spec in methods_meta.items():
                configs = expand_grid(m_spec["grid"])
                is_recon = bool(m_spec.get("reconstruction_based", False))
                mappings = list(spaces_cfg["score_mapping_candidates"]) if is_recon else ["window_mean"]

                for cfg_idx, params in enumerate(configs):
                    # Check if all mappings for this fit are already cached
                    pending_mappings = [
                        mp for mp in mappings
                        if f"{method}|{fs_name}|wl{wl}|cfg{cfg_idx}|{mp}" not in cache
                    ]
                    if not pending_mappings:
                        continue

                    det = build_detector(method, params, seed=0)
                    t_fit0 = time.perf_counter()
                    if method in ("DenseAE", "DAE"):
                        det.fit(bundle["train_X"], X_cal=bundle["cal_X"])
                    else:
                        det.fit(bundle["train_X"])
                    train_time_s = float(time.perf_counter() - t_fit0)

                    for mp in pending_mappings:
                        combo_key = f"{method}|{fs_name}|wl{wl}|cfg{cfg_idx}|{mp}"
                        h_val_pt, inf_ms = score_detector_points(
                            det, bundle["val_X"], bundle["val_row_idx"], n_val_pts, mp
                        )
                        if is_recon:
                            healthy_loss = float(np.mean(h_val_pt))
                        else:
                            q75, q25 = np.percentile(h_val_pt, [75, 25])
                            healthy_loss = float(q75 - q25)

                        pr_aucs: List[float] = []
                        for sb in syn_bundles:
                            s_pt, _ = score_detector_points(
                                det, sb["syn_X"], sb["syn_row_idx"], n_val_pts, mp
                            )
                            pr_aucs.append(float(average_precision_score(sb["point_labels"], s_pt)))

                        rec = {
                            "combo_key": combo_key,
                            "method": method,
                            "feature_set": fs_name,
                            "window_length": wl,
                            "config_idx": cfg_idx,
                            "hyperparams": params,
                            "score_mapping": mp,
                            "syn_pr_auc_mean": float(np.mean(pr_aucs)),
                            "syn_pr_auc_sd": float(np.std(pr_aucs)),
                            "healthy_val_loss": healthy_loss,
                            "param_count": int(getattr(det, "n_params_", 0)),
                            "train_time_s": train_time_s,
                            "inference_ms_per_window": float(inf_ms),
                        }
                        cache[combo_key] = rec
                        with CACHE_PATH.open("a", encoding="utf-8", newline="\n") as cf:
                            cf.write(json.dumps(rec) + "\n")
                        log_line(
                            f"  {combo_key}: PR-AUC={rec['syn_pr_auc_mean']:.4f}+/-{rec['syn_pr_auc_sd']:.4f} "
                            f"({train_time_s:.2f}s)"
                        )

    # Select best configuration per method strictly by criteria_cfg["protocol_S"]
    log_line("--- Selecting top configuration per method (Protocol S, validation-only) ---")
    frozen_methods: Dict[str, Any] = {}
    summary_rows: List[Dict[str, Any]] = []

    # Group cache by method
    for method in methods_meta:
        cands = [r for r in cache.values() if r["method"] == method]
        # Sort: max syn_pr_auc_mean, min healthy_val_loss, min param_count, min config_idx
        cands_sorted = sorted(
            cands,
            key=lambda r: (
                -round(r["syn_pr_auc_mean"], 12),
                round(r["healthy_val_loss"], 12),
                r["param_count"],
                r["config_idx"],
            ),
        )
        best = cands_sorted[0]
        fs_name = best["feature_set"]
        wl = int(best["window_length"])
        mp = best["score_mapping"]
        params = best["hyperparams"]

        # Rebuild bundle & 10 synthetic sets for final 5-seed refit + leave-one-day-out cross-fitting
        bundle = prepare_split_bundle(df_tr, fs_name, wl, splits_cfg, spaces_cfg, split_scheme="chronological")
        n_val_pts = len(bundle["df_val_raw"])
        n_cal_pts = len(
            df_tr[df_tr["_date_str"].isin(set(splits_cfg["splits"]["chronological"]["calibration_days"]))]
        )
        val_dates = bundle["df_val_raw"]["_date_str"].to_numpy()
        val_solrad = bundle["df_val_raw"]["SolRad"].to_numpy(dtype=np.float64)
        syn_bundles = [
            generate_point_synthetic_val(
                bundle["df_val_raw"],
                feature_set_name=fs_name,
                feature_names=bundle["feature_names"],
                scaler=bundle["scaler"],
                window_length=wl,
                stride=bundle["stride"],
                syn_spec=syn_spec,
                seed=s_seed,
                max_gap_seconds=bundle["max_gap_seconds"],
            )
            for s_seed in syn_seeds
        ]

        seeds_to_run = model_seeds if method in STOCHASTIC_METHODS else [0]
        all_pr_aucs: List[float] = []
        all_f1s: List[float] = []
        all_fa_days: List[float] = []
        all_train_t: List[float] = []
        all_inf_ms: List[float] = []
        last_cf: Dict[str, Any] = {}
        param_count = 0

        for m_seed in seeds_to_run:
            det = build_detector(method, params, seed=m_seed)
            t0 = time.perf_counter()
            if method in ("DenseAE", "DAE"):
                det.fit(bundle["train_X"], X_cal=bundle["cal_X"])
            else:
                det.fit(bundle["train_X"])
            all_train_t.append(float(time.perf_counter() - t0))
            param_count = int(getattr(det, "n_params_", 0))

            cal_pt, _ = score_detector_points(det, bundle["cal_X"], bundle["cal_row_idx"], n_cal_pts, mp)
            h_val_pt, inf_ms = score_detector_points(det, bundle["val_X"], bundle["val_row_idx"], n_val_pts, mp)
            all_inf_ms.append(inf_ms)

            syn_pts: List[np.ndarray] = []
            syn_lbls: List[np.ndarray] = []
            for sb in syn_bundles:
                sp, _ = score_detector_points(det, sb["syn_X"], sb["syn_row_idx"], n_val_pts, mp)
                syn_pts.append(sp)
                syn_lbls.append(sb["point_labels"])
                all_pr_aucs.append(float(average_precision_score(sb["point_labels"], sp)))

            cf = cross_fit_decision_rule(
                healthy_val_point_scores=h_val_pt,
                syn_point_scores_by_seed=syn_pts,
                syn_labels_by_seed=syn_lbls,
                val_dates=val_dates,
                val_solrad=val_solrad,
                unique_val_days=bundle["val_days"],
                threshold_rules=threshold_rules,
                smoothing_candidates=smoothing_cands,
            )
            last_cf = cf
            all_f1s.append(float(cf["cross_fit_syn_f1"]))
            all_fa_days.append(float(cf["cross_fit_healthy_fa_per_day"]))

            # Save validation & calibration score archive
            npz_path = RESULTS_V2_DIR / f"scores_d2_val_{method}_seed{m_seed}.npz"
            np.savez(
                npz_path,
                cal_point_scores=cal_pt,
                val_point_scores=h_val_pt,
                method=method,
                seed=m_seed,
                feature_set=fs_name,
                window_length=wl,
                score_mapping=mp,
            )

        cfg_obj = {
            "method": method,
            "feature_set": fs_name,
            "window_length": wl,
            "stride": bundle["stride"],
            "score_mapping": mp,
            "config_idx": best["config_idx"],
            "hyperparams": params,
            "threshold_rule": last_cf["threshold_rule"],
            "smoothing": last_cf["smoothing"],
            "full_val_threshold_spec": last_cf["full_val_threshold_spec"],
        }
        cfg_hash = compute_config_hash(cfg_obj)
        cfg_obj["config_hash"] = cfg_hash
        frozen_methods[method] = cfg_obj

        row = {
            "method": method,
            "feature_set": fs_name,
            "window_length": wl,
            "score_mapping": mp,
            "config_idx": best["config_idx"],
            "hyperparams": json.dumps(params),
            "threshold_rule": last_cf["threshold_rule"],
            "smoothing": last_cf["smoothing"],
            "syn_pr_auc_mean": float(np.mean(all_pr_aucs)),
            "syn_pr_auc_sd": float(np.std(all_pr_aucs)),
            "cross_fit_syn_f1": float(np.mean(all_f1s)),
            "healthy_val_fa_per_day": float(np.mean(all_fa_days)),
            "train_time_s": float(np.mean(all_train_t)),
            "inference_ms_per_window": float(np.mean(all_inf_ms)),
            "param_count": param_count,
            "seeds_evaluated": len(seeds_to_run),
            "config_hash": cfg_hash,
        }
        summary_rows.append(row)
        log_line(
            f"FROZEN {method}: fs={fs_name}, wl={wl}, mp={mp}, PR-AUC={row['syn_pr_auc_mean']:.4f}+/-{row['syn_pr_auc_sd']:.4f}, "
            f"F1={row['cross_fit_syn_f1']:.4f}, FA/day={row['healthy_val_fa_per_day']:.2f}"
        )

    df_out = pd.DataFrame(summary_rows).sort_values("syn_pr_auc_mean", ascending=False)
    df_out.to_csv(VAL_CSV_PATH, index=False)

    frozen_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": "none",
        "python_version": sys.version.split()[0],
        "protocol": "Protocol S (validation-only; test.csv untouched)",
        "methods": frozen_methods,
    }
    FROZEN_JSON_PATH.write_text(json.dumps(frozen_payload, indent=2), encoding="utf-8")
    log_line(f"Saved {VAL_CSV_PATH} and {FROZEN_JSON_PATH}.")


if __name__ == "__main__":
    main()
