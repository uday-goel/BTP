"""Phase 10 B1-B4 Update: Per-type PR-AUC (B1), Balanced Selection (B2),
Per-Feature-Set & Dedup-Voltage Breakdown (B3), and FAR + FA Events/Day (B4).

Validation-only: test.csv is never opened.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("KERAS_HOME", str(PROJECT_ROOT / ".keras_cache"))

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from typing import Any, Dict, List  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.d2_baselines_val import STOCHASTIC_METHODS, build_detector, expand_grid, score_detector_points  # noqa: E402
from src.d2_pipeline import (  # noqa: E402
    compute_config_hash,
    compute_per_type_and_balanced_pr_auc,
    cross_fit_decision_rule,
    generate_point_synthetic_val,
    load_configs,
    load_d2_train_only,
    prepare_split_bundle,
)

RESULTS_V2_DIR = PROJECT_ROOT / "results" / "v2"
LOGS_DIR = PROJECT_ROOT / "logs"
LOG_PATH = LOGS_DIR / "d2_baselines_b1_b4.log"
OLD_CACHE_PATH = RESULTS_V2_DIR / "d2_baselines_grid_cache_v2.jsonl"
B1B4_CACHE_PATH = RESULTS_V2_DIR / "d2_baselines_b1b4_cache.jsonl"


def log_line(msg: str) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"{stamp} {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")


def main() -> None:
    RESULTS_V2_DIR.mkdir(parents=True, exist_ok=True)
    splits_cfg, spaces_cfg, criteria_cfg = load_configs()
    p_crit = criteria_cfg["protocol_S"]["primary_criterion"]
    sensor_group: List[str] = list(p_crit["sensor_group"])
    physical_group: List[str] = list(p_crit["physical_group"])
    all_types = sensor_group + physical_group
    syn_spec = criteria_cfg["protocol_S"]["synthetic_generation_spec"]
    syn_seeds: List[int] = list(p_crit["synthetic_seeds"])
    model_seeds: List[int] = list(spaces_cfg["seeds_d2"])
    threshold_rules = list(criteria_cfg["protocol_S"]["cross_fitted_decision_selection"]["threshold_rules_candidate_set"])
    smoothing_cands = list(criteria_cfg["protocol_S"]["cross_fitted_decision_selection"]["smoothing_candidate_set"])

    log_line("=== Phase 10 B1-B4 Re-evaluation (Validation Only) ===")
    df_tr = load_d2_train_only()

    # Load old Phase 10 cache to know old winners and top DenseAE/DAE per feature set
    old_records = [
        json.loads(line)
        for line in OLD_CACHE_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    old_by_method: Dict[str, List[Dict[str, Any]]] = {}
    for r in old_records:
        old_by_method.setdefault(r["method"], []).append(r)

    old_winners: Dict[str, Dict[str, Any]] = {}
    for m, recs in old_by_method.items():
        old_winners[m] = sorted(
            recs,
            key=lambda r: (-round(r["syn_pr_auc_mean"], 12), round(r["healthy_val_loss"], 12), r["param_count"], r["config_idx"]),
        )[0]

    # Load resumable B1-B4 cache
    b1_cache: Dict[str, Dict[str, Any]] = {}
    if B1B4_CACHE_PATH.exists():
        for line in B1B4_CACHE_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                b1_cache[rec["combo_key"]] = rec
        log_line(f"Loaded {len(b1_cache)} cached B1-B4 records.")

    methods_meta: Dict[str, Dict[str, Any]] = {}
    for m, spec in spaces_cfg["classical_methods"].items():
        methods_meta[m] = spec
    for m in ("DenseAE", "DAE"):
        methods_meta[m] = spaces_cfg["deep_methods"][m]

    feature_set_names = list(spaces_cfg["feature_sets"].keys())
    window_lengths = [int(w) for w in spaces_cfg["window_lengths"]]

    # Determine which (fs, wl, cfg_idx, mapping) to evaluate for DenseAE/DAE:
    # top config per (method, feature_set) from old_records (no full 120-fit retrain)
    deep_fs_targets: Dict[str, set] = {}
    for m in ("DenseAE", "DAE"):
        targets = set()
        for fs in feature_set_names:
            fs_recs = [r for r in old_by_method[m] if r["feature_set"] == fs]
            top_r = sorted(
                fs_recs,
                key=lambda r: (-round(r["syn_pr_auc_mean"], 12), round(r["healthy_val_loss"], 12), r["param_count"], r["config_idx"]),
            )[0]
            targets.add((fs, int(top_r["window_length"]), int(top_r["config_idx"]), top_r["score_mapping"]))
        deep_fs_targets[m] = targets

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

            for method, m_spec in methods_meta.items():
                configs = expand_grid(m_spec["grid"])
                is_recon = bool(m_spec.get("reconstruction_based", False))
                mappings = list(spaces_cfg["score_mapping_candidates"]) if is_recon else ["window_mean"]

                for cfg_idx, params in enumerate(configs):
                    if method in ("DenseAE", "DAE"):
                        pending = [
                            mp for mp in mappings
                            if (fs_name, wl, cfg_idx, mp) in deep_fs_targets[method]
                            and f"{method}|{fs_name}|wl{wl}|cfg{cfg_idx}|{mp}" not in b1_cache
                        ]
                    else:
                        pending = [
                            mp for mp in mappings
                            if f"{method}|{fs_name}|wl{wl}|cfg{cfg_idx}|{mp}" not in b1_cache
                        ]
                    if not pending:
                        continue

                    det = build_detector(method, params, seed=0)
                    t0 = time.perf_counter()
                    if method in ("DenseAE", "DAE"):
                        det.fit(bundle["train_X"], X_cal=bundle["cal_X"])
                    else:
                        det.fit(bundle["train_X"])
                    train_time_s = float(time.perf_counter() - t0)

                    for mp in pending:
                        combo_key = f"{method}|{fs_name}|wl{wl}|cfg{cfg_idx}|{mp}"
                        h_val_pt, inf_ms = score_detector_points(det, bundle["val_X"], bundle["val_row_idx"], n_val_pts, mp)
                        if is_recon:
                            healthy_loss = float(np.mean(h_val_pt))
                        else:
                            q75, q25 = np.percentile(h_val_pt, [75, 25])
                            healthy_loss = float(q75 - q25)

                        seed_metrics: List[Dict[str, float]] = []
                        for sb in syn_bundles:
                            s_pt, _ = score_detector_points(det, sb["syn_X"], sb["syn_row_idx"], n_val_pts, mp)
                            m_dict = compute_per_type_and_balanced_pr_auc(
                                sb["point_type_names"], sb["point_labels"], s_pt, sensor_group, physical_group
                            )
                            seed_metrics.append(m_dict)

                        rec: Dict[str, Any] = {
                            "combo_key": combo_key,
                            "method": method,
                            "feature_set": fs_name,
                            "window_length": wl,
                            "config_idx": cfg_idx,
                            "hyperparams": params,
                            "score_mapping": mp,
                            "balanced_pr_auc_mean": float(np.mean([d["balanced_pr_auc"] for d in seed_metrics])),
                            "balanced_pr_auc_sd": float(np.std([d["balanced_pr_auc"] for d in seed_metrics])),
                            "overall_pr_auc_mean": float(np.mean([d["overall_pr_auc"] for d in seed_metrics])),
                            "overall_pr_auc_sd": float(np.std([d["overall_pr_auc"] for d in seed_metrics])),
                            "sensor_group_pr_auc": float(np.mean([d["sensor_group_pr_auc"] for d in seed_metrics])),
                            "physical_group_pr_auc": float(np.mean([d["physical_group_pr_auc"] for d in seed_metrics])),
                            "healthy_val_loss": healthy_loss,
                            "param_count": int(getattr(det, "n_params_", 0)),
                            "train_time_s": train_time_s,
                            "inference_ms_per_window": float(inf_ms),
                        }
                        for t in all_types:
                            rec[f"pr_auc_{t}"] = float(np.mean([d[f"pr_auc_{t}"] for d in seed_metrics]))

                        b1_cache[combo_key] = rec
                        with B1B4_CACHE_PATH.open("a", encoding="utf-8", newline="\n") as cf:
                            cf.write(json.dumps(rec) + "\n")

            log_line(f"Completed B1-B2 grid eval for fs={fs_name}, wl={wl}")

    # B3(a): Best result per method x feature_set
    by_fs_rows: List[Dict[str, Any]] = []
    for method in methods_meta:
        for fs_name in feature_set_names:
            cands = [r for r in b1_cache.values() if r["method"] == method and r["feature_set"] == fs_name]
            if not cands:
                continue
            top_fs = sorted(
                cands,
                key=lambda r: (-round(r["balanced_pr_auc_mean"], 12), round(r["healthy_val_loss"], 12), r["param_count"], r["config_idx"]),
            )[0]
            by_fs_rows.append(top_fs)
    pd.DataFrame(by_fs_rows).to_csv(RESULTS_V2_DIR / "d2_baselines_by_featureset.csv", index=False)

    # B2: Winner comparison (old overall PR-AUC vs B2 balanced_pr_auc) + final 5-seed refit + B4 FA metrics
    comp_rows: List[Dict[str, Any]] = []
    final_rows: List[Dict[str, Any]] = []
    frozen_methods: Dict[str, Any] = {}

    for method in methods_meta:
        cands = [r for r in b1_cache.values() if r["method"] == method]
        best = sorted(
            cands,
            key=lambda r: (-round(r["balanced_pr_auc_mean"], 12), round(r["healthy_val_loss"], 12), r["param_count"], r["config_idx"]),
        )[0]
        old_w = old_winners[method]
        changed = (
            best["feature_set"] != old_w["feature_set"]
            or int(best["window_length"]) != int(old_w["window_length"])
            or int(best["config_idx"]) != int(old_w["config_idx"])
            or best["score_mapping"] != old_w["score_mapping"]
        )
        comp_rows.append({
            "method": method,
            "old_fs": old_w["feature_set"],
            "old_wl": int(old_w["window_length"]),
            "old_cfg": int(old_w["config_idx"]),
            "old_mapping": old_w["score_mapping"],
            "old_overall_pr_auc": float(old_w["syn_pr_auc_mean"]),
            "b2_fs": best["feature_set"],
            "b2_wl": int(best["window_length"]),
            "b2_cfg": int(best["config_idx"]),
            "b2_mapping": best["score_mapping"],
            "b2_balanced_pr_auc": float(best["balanced_pr_auc_mean"]),
            "winner_changed": bool(changed),
        })

        # Refit B2 winner across 5 seeds (if stochastic) and run B4 LODO cross-fitting
        fs_name = best["feature_set"]
        wl = int(best["window_length"])
        mp = best["score_mapping"]
        params = best["hyperparams"]
        bundle = prepare_split_bundle(df_tr, fs_name, wl, splits_cfg, spaces_cfg, split_scheme="chronological")
        n_val_pts = len(bundle["df_val_raw"])
        n_cal_pts = len(df_tr[df_tr["_date_str"].isin(set(splits_cfg["splits"]["chronological"]["calibration_days"]))])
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
        seed_metrics_all: List[Dict[str, float]] = []
        all_f1s: List[float] = []
        all_fars: List[float] = []
        all_fa_events: List[float] = []
        all_fa_pts: List[float] = []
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
                seed_metrics_all.append(
                    compute_per_type_and_balanced_pr_auc(
                        sb["point_type_names"], sb["point_labels"], sp, sensor_group, physical_group
                    )
                )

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
            all_fars.append(float(cf["cross_fit_healthy_far"]))
            all_fa_events.append(float(cf["cross_fit_healthy_fa_events_per_day"]))
            all_fa_pts.append(float(cf["cross_fit_healthy_fa_points_per_day"]))

            np.savez(
                RESULTS_V2_DIR / f"scores_d2_val_{method}_seed{m_seed}.npz",
                cal_point_scores=cal_pt,
                val_point_scores=h_val_pt,
                syn_point_scores_seed9001=syn_pts[0],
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

        row: Dict[str, Any] = {
            "method": method,
            "feature_set": fs_name,
            "window_length": wl,
            "score_mapping": mp,
            "config_idx": best["config_idx"],
            "hyperparams": json.dumps(params),
            "threshold_rule": last_cf["threshold_rule"],
            "smoothing": last_cf["smoothing"],
            "balanced_pr_auc_mean": float(np.mean([d["balanced_pr_auc"] for d in seed_metrics_all])),
            "balanced_pr_auc_sd": float(np.std([d["balanced_pr_auc"] for d in seed_metrics_all])),
            "overall_pr_auc_mean": float(np.mean([d["overall_pr_auc"] for d in seed_metrics_all])),
            "overall_pr_auc_sd": float(np.std([d["overall_pr_auc"] for d in seed_metrics_all])),
            "sensor_group_pr_auc": float(np.mean([d["sensor_group_pr_auc"] for d in seed_metrics_all])),
            "physical_group_pr_auc": float(np.mean([d["physical_group_pr_auc"] for d in seed_metrics_all])),
        }
        for t in all_types:
            row[f"pr_auc_{t}"] = float(np.mean([d[f"pr_auc_{t}"] for d in seed_metrics_all]))
        row.update({
            "cross_fit_syn_f1": float(np.mean(all_f1s)),
            "healthy_val_far": float(np.mean(all_fars)),
            "healthy_val_fa_events_per_day": float(np.mean(all_fa_events)),
            "healthy_val_fa_points_per_day_note_exp_29_at_q99": float(np.mean(all_fa_pts)),
            "train_time_s": float(np.mean(all_train_t)),
            "inference_ms_per_window": float(np.mean(all_inf_ms)),
            "param_count": param_count,
            "seeds_evaluated": len(seeds_to_run),
            "config_hash": cfg_hash,
        })
        final_rows.append(row)
        log_line(
            f"B2 FROZEN {method}: fs={fs_name}, wl={wl}, bal_PR-AUC={row['balanced_pr_auc_mean']:.4f}, "
            f"FAR={row['healthy_val_far']:.4f}, FA_events/day={row['healthy_val_fa_events_per_day']:.2f}"
        )

    pd.DataFrame(comp_rows).to_csv(RESULTS_V2_DIR / "b1_b2_winner_comparison.csv", index=False)
    pd.DataFrame(final_rows).sort_values("balanced_pr_auc_mean", ascending=False).to_csv(
        RESULTS_V2_DIR / "d2_baselines_validation.csv", index=False
    )
    frozen_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": "none",
        "python_version": sys.version.split()[0],
        "protocol": "Protocol S (validation-only, B2 balanced selection; test.csv untouched)",
        "methods": frozen_methods,
    }
    (RESULTS_V2_DIR / "frozen_baselines_d2.json").write_text(json.dumps(frozen_payload, indent=2), encoding="utf-8")
    log_line("B1-B4 update complete.")


if __name__ == "__main__":
    main()
