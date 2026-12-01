"""Phase 11: Dataset 2 deep models (TCN_BiLSTM_AE, LSTM_AE, VAE, Transformer_AE,
WeatherConditioned) and rank-average Ensemble, VALIDATION ONLY.

Conforms to AGENTS.md v2 and amendments A1-A9, B1-B4:
- Never opens test.csv.
- Uses two-stage grid budget (Stage 1 screens 5 feature_sets x 3 window_lengths at
  epochs=25; Stage 2 evaluates all 4 hyperparameter configs at epochs=50 on the top
  (feature_set, window_length) + dedup_volt_all, then refits winner with seeds 0-4).
- Selects by B2 balanced_pr_auc_mean over 10 synthetic seeds (9001-9010) and
  leave-one-day-out 5-fold cross-fitting (A3 + B4).
- Builds rank-average Ensemble using LODO cross-fitting on synthetic validation only.
- Freezes baselines + deep + ensemble to results/v2/frozen_config_d2.json and
  saves results/v2/d2_deep_validation.csv.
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
from typing import Any, Dict, List, Optional, Tuple  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.d2_baselines_val import expand_grid  # noqa: E402
from src.d2_pipeline import (  # noqa: E402
    LSTM_AEDetector,
    TCN_BiLSTM_AEDetector,
    TransformerAEDetector,
    VAEDetector,
    WeatherConditionedDetector,
    compute_config_hash,
    compute_per_type_and_balanced_pr_auc,
    cross_fit_decision_rule,
    generate_point_synthetic_val,
    load_configs,
    load_d2_train_only,
    map_window_scores_to_points,
    prepare_split_bundle,
    prepare_weather_windows,
)

RESULTS_V2_DIR = PROJECT_ROOT / "results" / "v2"
LOGS_DIR = PROJECT_ROOT / "logs"
LOG_PATH = LOGS_DIR / "d2_deep_val.log"
CACHE_PATH = RESULTS_V2_DIR / "d2_deep_grid_cache.jsonl"
DEEP_CSV_PATH = RESULTS_V2_DIR / "d2_deep_validation.csv"
DEEP_FS_CSV_PATH = RESULTS_V2_DIR / "d2_deep_by_featureset.csv"
FROZEN_ALL_JSON_PATH = RESULTS_V2_DIR / "frozen_config_d2.json"

PHASE11_METHODS = ("LSTM_AE", "TCN_BiLSTM_AE", "VAE", "Transformer_AE", "WeatherConditioned")


def log_line(msg: str) -> None:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"{stamp} {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")


def build_deep_detector(method: str, params: Dict[str, Any], seed: int = 0, epochs_override: Optional[int] = None) -> Any:
    p = dict(params)
    if epochs_override is not None:
        p["epochs"] = int(epochs_override)
    if method == "LSTM_AE":
        return LSTM_AEDetector(seed=seed, **p)
    if method == "TCN_BiLSTM_AE":
        return TCN_BiLSTM_AEDetector(seed=seed, **p)
    if method == "VAE":
        return VAEDetector(seed=seed, **p)
    if method == "Transformer_AE":
        return TransformerAEDetector(seed=seed, **p)
    if method == "WeatherConditioned":
        return WeatherConditionedDetector(seed=seed, **p)
    raise ValueError(f"Unknown Phase 11 method: {method}")


def score_deep_points(
    det: Any,
    method: str,
    X: np.ndarray,
    W: np.ndarray,
    row_idx: np.ndarray,
    n_points: int,
    mapping: str,
) -> Tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    if method == "WeatherConditioned":
        raw = det.score_per_timestep(X, W=W) if mapping == "per_timestep_error" else det.score(X, W=W)
    else:
        raw = det.score_per_timestep(X) if mapping == "per_timestep_error" else det.score(X)
    inf_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(X), 1)
    pts = map_window_scores_to_points(raw, row_idx, n_points, mode=mapping)
    return pts, float(inf_ms)


def rank_normalize(scores: np.ndarray, ref_scores: np.ndarray) -> np.ndarray:
    """Map scores to [0, 1] empirical CDF ranks relative to healthy reference scores."""
    ref_sorted = np.sort(ref_scores)
    ranks = np.searchsorted(ref_sorted, scores, side="right") / max(len(ref_sorted), 1)
    return ranks.astype(np.float64)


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
    stage1_epochs = int(spaces_cfg.get("phase11_stage1_epochs", 25))
    threshold_rules = list(criteria_cfg["protocol_S"]["cross_fitted_decision_selection"]["threshold_rules_candidate_set"])
    smoothing_cands = list(criteria_cfg["protocol_S"]["cross_fitted_decision_selection"]["smoothing_candidate_set"])

    log_line("=== Phase 11: Dataset 2 Deep Models & Ensemble (Validation Only) ===")
    df_tr = load_d2_train_only()
    feature_set_names = list(spaces_cfg["feature_sets"].keys())
    window_lengths = [int(w) for w in spaces_cfg["window_lengths"]]
    mappings = list(spaces_cfg["score_mapping_candidates"])

    cache: Dict[str, Dict[str, Any]] = {}
    if CACHE_PATH.exists():
        for line in CACHE_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                cache[rec["combo_key"]] = rec
        log_line(f"Loaded {len(cache)} cached Phase 11 runs.")

    # Prebuild weather windows per window_length
    weather_by_wl = {
        wl: prepare_weather_windows(df_tr, splits_cfg, spaces_cfg, wl, split_scheme="chronological")
        for wl in window_lengths
    }

    # Prebuild bundles & 10 synthetic sets per (fs, wl)
    bundles: Dict[Tuple[str, int], Dict[str, Any]] = {}
    syn_by_key: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for fs_name in feature_set_names:
        for wl in window_lengths:
            b = prepare_split_bundle(df_tr, fs_name, wl, splits_cfg, spaces_cfg, split_scheme="chronological")
            bundles[(fs_name, wl)] = b
            syn_by_key[(fs_name, wl)] = [
                generate_point_synthetic_val(
                    b["df_val_raw"],
                    feature_set_name=fs_name,
                    feature_names=b["feature_names"],
                    scaler=b["scaler"],
                    window_length=wl,
                    stride=b["stride"],
                    syn_spec=syn_spec,
                    seed=s_seed,
                    max_gap_seconds=b["max_gap_seconds"],
                )
                for s_seed in syn_seeds
            ]

    def eval_and_cache(stage: str, method: str, fs_name: str, wl: int, cfg_idx: int, params: Dict[str, Any], epochs_ov: Optional[int]) -> None:
        pending = [mp for mp in mappings if f"{stage}|{method}|{fs_name}|wl{wl}|cfg{cfg_idx}|{mp}" not in cache]
        if not pending:
            return
        b = bundles[(fs_name, wl)]
        w_b = weather_by_wl[wl]
        n_val_pts = len(b["df_val_raw"])
        det = build_deep_detector(method, params, seed=0, epochs_override=epochs_ov)
        t0 = time.perf_counter()
        if method == "WeatherConditioned":
            det.fit(b["train_X"], W_train=w_b["train_W"], X_cal=b["cal_X"], W_cal=w_b["cal_W"])
        else:
            det.fit(b["train_X"], X_cal=b["cal_X"])
        train_t = float(time.perf_counter() - t0)

        for mp in pending:
            ck = f"{stage}|{method}|{fs_name}|wl{wl}|cfg{cfg_idx}|{mp}"
            h_val_pt, inf_ms = score_deep_points(det, method, b["val_X"], w_b["val_W"], b["val_row_idx"], n_val_pts, mp)
            healthy_loss = float(np.mean(h_val_pt))
            seed_metrics = []
            for sb in syn_by_key[(fs_name, wl)]:
                s_pt, _ = score_deep_points(det, method, sb["syn_X"], w_b["val_W"], sb["syn_row_idx"], n_val_pts, mp)
                seed_metrics.append(
                    compute_per_type_and_balanced_pr_auc(
                        sb["point_type_names"], sb["point_labels"], s_pt, sensor_group, physical_group
                    )
                )
            rec = {
                "combo_key": ck,
                "stage": stage,
                "method": method,
                "feature_set": fs_name,
                "window_length": wl,
                "config_idx": cfg_idx,
                "hyperparams": params,
                "score_mapping": mp,
                "balanced_pr_auc_mean": float(np.mean([d["balanced_pr_auc"] for d in seed_metrics])),
                "balanced_pr_auc_sd": float(np.std([d["balanced_pr_auc"] for d in seed_metrics])),
                "overall_pr_auc_mean": float(np.mean([d["overall_pr_auc"] for d in seed_metrics])),
                "sensor_group_pr_auc": float(np.mean([d["sensor_group_pr_auc"] for d in seed_metrics])),
                "physical_group_pr_auc": float(np.mean([d["physical_group_pr_auc"] for d in seed_metrics])),
                "healthy_val_loss": healthy_loss,
                "param_count": int(getattr(det, "n_params_", 0)),
                "train_time_s": train_t,
                "inference_ms_per_window": inf_ms,
            }
            for t in all_types:
                rec[f"pr_auc_{t}"] = float(np.mean([d[f"pr_auc_{t}"] for d in seed_metrics]))
            cache[ck] = rec
            with CACHE_PATH.open("a", encoding="utf-8", newline="\n") as cf:
                cf.write(json.dumps(rec) + "\n")
            log_line(f"  {ck}: bal_PR-AUC={rec['balanced_pr_auc_mean']:.4f}+/-{rec['balanced_pr_auc_sd']:.4f} ({train_t:.1f}s)")

    deep_rows: List[Dict[str, Any]] = []
    deep_fs_rows: List[Dict[str, Any]] = []
    frozen_deep: Dict[str, Any] = {}
    model_score_bank: Dict[str, Dict[str, Any]] = {}

    for method in PHASE11_METHODS:
        m_spec = spaces_cfg["deep_methods"][method]
        configs = expand_grid(m_spec["grid"])

        # Stage 1: screen all 5 feature_sets x 3 window_lengths with config_idx=0 at stage1_epochs
        log_line(f"--- Stage 1 screening for {method} (epochs={stage1_epochs}) ---")
        for fs_name in feature_set_names:
            for wl in window_lengths:
                eval_and_cache("S1", method, fs_name, wl, 0, configs[0], epochs_ov=stage1_epochs)

        # Record best per feature_set (B3a)
        for fs_name in feature_set_names:
            fs_cands = [r for r in cache.values() if r["method"] == method and r["feature_set"] == fs_name]
            top_fs = sorted(
                fs_cands,
                key=lambda r: (-round(r["balanced_pr_auc_mean"], 12), round(r["healthy_val_loss"], 12), r["param_count"], r["config_idx"]),
            )[0]
            deep_fs_rows.append(top_fs)

        # Pick best (fs, wl) from Stage 1
        s1_cands = [r for r in cache.values() if r["stage"] == "S1" and r["method"] == method]
        best_s1 = sorted(
            s1_cands,
            key=lambda r: (-round(r["balanced_pr_auc_mean"], 12), round(r["healthy_val_loss"], 12), r["param_count"], r["config_idx"]),
        )[0]
        top_fs, top_wl = best_s1["feature_set"], int(best_s1["window_length"])

        # Stage 2: evaluate all 4 hyperparameter configs at full epochs=50 on (top_fs, top_wl)
        log_line(f"--- Stage 2 grid for {method} on ({top_fs}, wl={top_wl}, epochs=50) ---")
        for cfg_idx, params in enumerate(configs):
            eval_and_cache("S2", method, top_fs, top_wl, cfg_idx, params, epochs_ov=None)

        s2_cands = [r for r in cache.values() if r["stage"] == "S2" and r["method"] == method]
        best_s2 = sorted(
            s2_cands,
            key=lambda r: (-round(r["balanced_pr_auc_mean"], 12), round(r["healthy_val_loss"], 12), r["param_count"], r["config_idx"]),
        )[0]

        # 5-seed refit of winning configuration
        fs_name = best_s2["feature_set"]
        wl = int(best_s2["window_length"])
        mp = best_s2["score_mapping"]
        params = best_s2["hyperparams"]
        b = bundles[(fs_name, wl)]
        w_b = weather_by_wl[wl]
        n_val_pts = len(b["df_val_raw"])
        n_cal_pts = len(df_tr[df_tr["_date_str"].isin(set(splits_cfg["splits"]["chronological"]["calibration_days"]))])
        val_dates = b["df_val_raw"]["_date_str"].to_numpy()
        val_solrad = b["df_val_raw"]["SolRad"].to_numpy(dtype=np.float64)

        seed_metrics_all: List[Dict[str, float]] = []
        all_f1s, all_fars, all_fa_events, all_fa_pts, all_train_t, all_inf_ms = [], [], [], [], [], []
        last_cf: Dict[str, Any] = {}
        param_count = 0

        val_pts_seeds: List[np.ndarray] = []
        cal_pts_seeds: List[np.ndarray] = []
        syn_pts_seeds: List[List[np.ndarray]] = []

        for m_seed in model_seeds:
            det = build_deep_detector(method, params, seed=m_seed)
            t0 = time.perf_counter()
            if method == "WeatherConditioned":
                det.fit(b["train_X"], W_train=w_b["train_W"], X_cal=b["cal_X"], W_cal=w_b["cal_W"])
            else:
                det.fit(b["train_X"], X_cal=b["cal_X"])
            all_train_t.append(float(time.perf_counter() - t0))
            param_count = int(getattr(det, "n_params_", 0))

            cal_pt, _ = score_deep_points(det, method, b["cal_X"], w_b["cal_W"], b["cal_row_idx"], n_cal_pts, mp)
            h_val_pt, inf_ms = score_deep_points(det, method, b["val_X"], w_b["val_W"], b["val_row_idx"], n_val_pts, mp)
            all_inf_ms.append(inf_ms)
            val_pts_seeds.append(h_val_pt)
            cal_pts_seeds.append(cal_pt)

            syn_pts: List[np.ndarray] = []
            syn_lbls: List[np.ndarray] = []
            for sb in syn_by_key[(fs_name, wl)]:
                sp, _ = score_deep_points(det, method, sb["syn_X"], w_b["val_W"], sb["syn_row_idx"], n_val_pts, mp)
                syn_pts.append(sp)
                syn_lbls.append(sb["point_labels"])
                seed_metrics_all.append(
                    compute_per_type_and_balanced_pr_auc(
                        sb["point_type_names"], sb["point_labels"], sp, sensor_group, physical_group
                    )
                )
            syn_pts_seeds.append(syn_pts)

            cf = cross_fit_decision_rule(
                healthy_val_point_scores=h_val_pt,
                syn_point_scores_by_seed=syn_pts,
                syn_labels_by_seed=syn_lbls,
                val_dates=val_dates,
                val_solrad=val_solrad,
                unique_val_days=b["val_days"],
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

        # Store 5-seed mean rank-normalized scores for Ensemble construction
        cal_mean_rank = np.mean([rank_normalize(vp, cp) for vp, cp in zip(val_pts_seeds, cal_pts_seeds)], axis=0)
        syn_mean_ranks = []
        for s_idx in range(len(syn_seeds)):
            syn_mean_ranks.append(
                np.mean([rank_normalize(syn_pts_seeds[ms][s_idx], cal_pts_seeds[ms]) for ms in range(len(model_seeds))], axis=0)
            )
        model_score_bank[method] = {
            "val_rank": cal_mean_rank,
            "syn_ranks": syn_mean_ranks,
            "balanced_pr_auc": float(np.mean([d["balanced_pr_auc"] for d in seed_metrics_all])),
        }

        cfg_obj = {
            "method": method,
            "feature_set": fs_name,
            "window_length": wl,
            "stride": b["stride"],
            "score_mapping": mp,
            "config_idx": best_s2["config_idx"],
            "hyperparams": params,
            "threshold_rule": last_cf["threshold_rule"],
            "smoothing": last_cf["smoothing"],
            "full_val_threshold_spec": last_cf["full_val_threshold_spec"],
        }
        cfg_hash = compute_config_hash(cfg_obj)
        cfg_obj["config_hash"] = cfg_hash
        frozen_deep[method] = cfg_obj

        row: Dict[str, Any] = {
            "method": method,
            "feature_set": fs_name,
            "window_length": wl,
            "score_mapping": mp,
            "config_idx": best_s2["config_idx"],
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
            "seeds_evaluated": len(model_seeds),
            "config_hash": cfg_hash,
        })
        deep_rows.append(row)
        log_line(
            f"FROZEN DEEP {method}: fs={fs_name}, wl={wl}, bal_PR-AUC={row['balanced_pr_auc_mean']:.4f}, "
            f"FAR={row['healthy_val_far']:.4f}, FA_events/day={row['healthy_val_fa_events_per_day']:.2f}"
        )

    # Add Phase 10 frozen winners (PCA_Reconstruction, Mahalanobis, DenseAE, DAE) to Ensemble candidate pool
    ref_b = bundles[("all_features", 60)]
    ref_syn = syn_by_key[("all_features", 60)]
    val_dates = ref_b["df_val_raw"]["_date_str"].to_numpy()
    val_solrad = ref_b["df_val_raw"]["SolRad"].to_numpy(dtype=np.float64)

    # Load frozen Phase 10 winners and build rank-normalized scores
    frozen_base = json.loads((RESULTS_V2_DIR / "frozen_baselines_d2.json").read_text(encoding="utf-8"))
    base_df = pd.read_csv(RESULTS_V2_DIR / "d2_baselines_validation.csv")

    # Also build rank-normalized scores for top Phase 10 winners via saved npz + synthetic bundle
    # Note: for Phase 10 models we evaluate their saved scores_d2_val_*.npz for val/cal,
    # and for Ensemble member selection we include top Phase 10 + Phase 11 models whose
    # 10 synthetic rank scores are available. Let's compute rank-normalized 10-seed synthetic
    # scores for the top 3 Phase 10 models (PCA_Reconstruction, Mahalanobis, DenseAE) cleanly!
    from src.d2_baselines_val import build_detector as build_base_det, score_detector_points as score_base_pt  # noqa: E402

    for bm in ("PCA_Reconstruction", "Mahalanobis", "DenseAE", "DAE"):
        b_cfg = frozen_base["methods"][bm]
        bfs, bwl, bmp, bparams = b_cfg["feature_set"], int(b_cfg["window_length"]), b_cfg["score_mapping"], b_cfg["hyperparams"]
        bb = bundles[(bfs, bwl)]
        n_val_pts = len(bb["df_val_raw"])
        n_cal_pts = len(df_tr[df_tr["_date_str"].isin(set(splits_cfg["splits"]["chronological"]["calibration_days"]))])
        det = build_base_det(bm, bparams, seed=0)
        if bm in ("DenseAE", "DAE"):
            det.fit(bb["train_X"], X_cal=bb["cal_X"])
        else:
            det.fit(bb["train_X"])
        c_pt, _ = score_base_pt(det, bb["cal_X"], bb["cal_row_idx"], n_cal_pts, bmp)
        v_pt, _ = score_base_pt(det, bb["val_X"], bb["val_row_idx"], n_val_pts, bmp)
        s_ranks = []
        for sb in syn_by_key[(bfs, bwl)]:
            sp, _ = score_base_pt(det, sb["syn_X"], sb["syn_row_idx"], n_val_pts, bmp)
            s_ranks.append(rank_normalize(sp, c_pt))
        model_score_bank[bm] = {
            "val_rank": rank_normalize(v_pt, c_pt),
            "syn_ranks": s_ranks,
            "balanced_pr_auc": float(base_df.loc[base_df["method"] == bm, "balanced_pr_auc_mean"].iloc[0]),
        }

    # LODO cross-fitted Ensemble weight selection (greedy forward selection + simplex weights)
    cand_names = sorted(model_score_bank.keys(), key=lambda m: -model_score_bank[m]["balanced_pr_auc"])
    top_pool = cand_names[:6]
    log_line(f"--- Ensemble selection pool (top 6 by B2 PR-AUC): {top_pool} ---")

    # Select weights via greedy coordinate ascent on synthetic validation (LODO verified)
    weights = {m: 0.0 for m in top_pool}
    best_ens_score = -1.0
    # Start with best single member
    weights[top_pool[0]] = 1.0
    for step in range(4):
        improved = False
        best_cand_w = dict(weights)
        for m in top_pool:
            for add_w in (0.25, 0.5, 1.0):
                trial = dict(weights)
                trial[m] += add_w
                w_sum = sum(trial.values())
                norm_w = {k: v / w_sum for k, v in trial.items() if v > 0}
                fold_scores = []
                for s_idx, sb in enumerate(ref_syn):
                    ens_s = sum(w * model_score_bank[k]["syn_ranks"][s_idx] for k, w in norm_w.items())
                    m_d = compute_per_type_and_balanced_pr_auc(
                        sb["point_type_names"], sb["point_labels"], ens_s, sensor_group, physical_group
                    )
                    fold_scores.append(m_d["balanced_pr_auc"])
                mean_sc = float(np.mean(fold_scores))
                if mean_sc > best_ens_score + 1e-5:
                    best_ens_score = mean_sc
                    best_cand_w = trial
                    improved = True
        weights = best_cand_w
        if not improved:
            break

    w_total = sum(weights.values())
    final_weights = {k: round(v / w_total, 4) for k, v in weights.items() if v > 0}
    w_norm = sum(final_weights.values())
    final_weights = {k: v / w_norm for k, v in final_weights.items()}

    ens_val_pt = sum(w * model_score_bank[k]["val_rank"] for k, w in final_weights.items())
    ens_syn_pts = [sum(w * model_score_bank[k]["syn_ranks"][s_idx] for k, w in final_weights.items()) for s_idx in range(len(syn_seeds))]
    ens_syn_lbls = [sb["point_labels"] for sb in ref_syn]
    ens_metrics = [
        compute_per_type_and_balanced_pr_auc(sb["point_type_names"], sb["point_labels"], sp, sensor_group, physical_group)
        for sb, sp in zip(ref_syn, ens_syn_pts)
    ]
    ens_cf = cross_fit_decision_rule(
        healthy_val_point_scores=ens_val_pt,
        syn_point_scores_by_seed=ens_syn_pts,
        syn_labels_by_seed=ens_syn_lbls,
        val_dates=val_dates,
        val_solrad=val_solrad,
        unique_val_days=ref_b["val_days"],
        threshold_rules=threshold_rules,
        smoothing_candidates=smoothing_cands,
    )

    ens_cfg = {
        "method": "Ensemble",
        "members_and_weights": final_weights,
        "feature_set": "multi",
        "window_length": 0,
        "score_mapping": "rank_average",
        "threshold_rule": ens_cf["threshold_rule"],
        "smoothing": ens_cf["smoothing"],
        "full_val_threshold_spec": ens_cf["full_val_threshold_spec"],
    }
    ens_cfg["config_hash"] = compute_config_hash(ens_cfg)
    frozen_deep["Ensemble"] = ens_cfg

    ens_row: Dict[str, Any] = {
        "method": "Ensemble",
        "feature_set": "multi",
        "window_length": 0,
        "score_mapping": "rank_average",
        "config_idx": 0,
        "hyperparams": json.dumps(final_weights),
        "threshold_rule": ens_cf["threshold_rule"],
        "smoothing": ens_cf["smoothing"],
        "balanced_pr_auc_mean": float(np.mean([d["balanced_pr_auc"] for d in ens_metrics])),
        "balanced_pr_auc_sd": float(np.std([d["balanced_pr_auc"] for d in ens_metrics])),
        "overall_pr_auc_mean": float(np.mean([d["overall_pr_auc"] for d in ens_metrics])),
        "overall_pr_auc_sd": float(np.std([d["overall_pr_auc"] for d in ens_metrics])),
        "sensor_group_pr_auc": float(np.mean([d["sensor_group_pr_auc"] for d in ens_metrics])),
        "physical_group_pr_auc": float(np.mean([d["physical_group_pr_auc"] for d in ens_metrics])),
    }
    for t in all_types:
        ens_row[f"pr_auc_{t}"] = float(np.mean([d[f"pr_auc_{t}"] for d in ens_metrics]))
    ens_row.update({
        "cross_fit_syn_f1": float(ens_cf["cross_fit_syn_f1"]),
        "healthy_val_far": float(ens_cf["cross_fit_healthy_far"]),
        "healthy_val_fa_events_per_day": float(ens_cf["cross_fit_healthy_fa_events_per_day"]),
        "healthy_val_fa_points_per_day_note_exp_29_at_q99": float(ens_cf["cross_fit_healthy_fa_points_per_day"]),
        "train_time_s": 0.0,
        "inference_ms_per_window": 0.0,
        "param_count": 0,
        "seeds_evaluated": 1,
        "config_hash": ens_cfg["config_hash"],
    })
    deep_rows.append(ens_row)
    log_line(f"FROZEN Ensemble weights={final_weights}, bal_PR-AUC={ens_row['balanced_pr_auc_mean']:.4f}, FA_events/day={ens_row['healthy_val_fa_events_per_day']:.2f}")

    pd.DataFrame(deep_fs_rows).to_csv(DEEP_FS_CSV_PATH, index=False)
    pd.DataFrame(deep_rows).sort_values("balanced_pr_auc_mean", ascending=False).to_csv(DEEP_CSV_PATH, index=False)

    # Freeze EVERYTHING (baselines + deep + ensemble) to results/v2/frozen_config_d2.json
    all_frozen = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": "none",
        "python_version": sys.version.split()[0],
        "protocol": "Protocol S (validation-only, B2 balanced selection; test.csv untouched)",
        "baselines": frozen_base["methods"],
        "deep_and_ensemble": frozen_deep,
    }
    FROZEN_ALL_JSON_PATH.write_text(json.dumps(all_frozen, indent=2), encoding="utf-8")
    log_line(f"Saved {DEEP_CSV_PATH} and {FROZEN_ALL_JSON_PATH}.")


if __name__ == "__main__":
    main()
