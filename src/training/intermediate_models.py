"""
Intermediate Layer Probing & Logit-Lens Signal Extraction Pipeline.

Trains leak-free, surface-debiased hidden-state linear probes across intermediate
transformer layers (resp_mean only, using Iterative Nullspace Projection to remove
punctuation/length/template shortcuts) and combines them with relative logit-lens
distributional-shift dynamics and the 19 Universal Core features to train Logistic
Regression and XGBoost classifiers.

Uses prompt-grouped stratified splitting so multi-answer TruthfulQA questions never
leak across train/test or cross-validation folds, and strictly preserves existing
baseline/Universal Core models in models/{slug}/ by saving intermediate-layer
models to models/{slug}_intermediate/.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

_repo_root = str(Path(__file__).resolve().parent.parent.parent)
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.features.build_universal_features import (
    FORBIDDEN_FEATURE_COLUMNS,
    METADATA_COLUMNS,
    UNIVERSAL_CORE_FEATURES,
)
from src.training.combined_models import (
    compute_baseline_comparison,
    evaluate_by_source_dataset,
    evaluate_predictions,
)
from src.utils.model_registry import (
    REPO_ROOT,
    get_model_experiment_dir,
    get_model_slug,
    get_universal_features_path,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("intermediate_models")

# Surface-invariant relative logit-lens distributional shift suffixes
RELATIVE_LOGIT_LENS_SUFFIXES: Tuple[str, ...] = (
    "_kl_final_to_layer",
    "_js_div_to_final",
    "_log_prob_gain",
    "_prob_gain",
)


def get_intermediate_saved_model_dir(model_id: str) -> Path:
    """
    Resolve isolated directory for serialized intermediate-layer classifiers.
    Keeps original models/{slug}/ untouched.
    """
    slug = get_model_slug(model_id)
    save_dir = REPO_ROOT / "models" / f"{slug}_intermediate"
    save_dir.mkdir(parents=True, exist_ok=True)
    return save_dir


def get_intermediate_experiment_dir(model_id: str) -> Path:
    """Resolve experiment output directory for intermediate-layer probing."""
    exp_dir = get_model_experiment_dir(model_id) / "intermediate"
    exp_dir.mkdir(parents=True, exist_ok=True)
    return exp_dir


def get_relative_logit_lens_columns(inter_scalar_cols: Sequence[str]) -> List[str]:
    """
    Filter intermediate scalar columns to surface-invariant relative logit-lens
    distributional dynamics (KL/JS divergence to final layer and log-prob/prob gains),
    excluding length- and punctuation-confounded raw/geometry columns.
    """
    return [
        c for c in inter_scalar_cols
        if any(c.endswith(suffix) for suffix in RELATIVE_LOGIT_LENS_SUFFIXES)
    ]


def build_prompt_group_keys(
    sources: Sequence[str],
    prompts: Sequence[str],
    ids: Sequence[str],
) -> np.ndarray:
    """
    Build group keys for leak-free splitting: TruthfulQA items share questions across
    multiple candidate answers so they are grouped by prompt; HaluEval and FEVER items
    are grouped by unique example ID.
    """
    return np.array([
        str(p) if str(s) == "truthfulqa" else str(eid)
        for s, p, eid in zip(sources, prompts, ids)
    ])


def _make_stratified_folds(
    y: np.ndarray,
    sources: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42,
    groups: Optional[np.ndarray] = None,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Create deterministic stratified CV folds preserving (source_dataset, label) and optional prompt groups."""
    strat_key = np.array([f"{s}_{lbl}" for s, lbl in zip(sources, y)])
    if groups is not None and len(np.unique(groups)) >= n_splits:
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        return list(sgkf.split(np.zeros(len(y)), strat_key, groups))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return list(skf.split(np.zeros(len(y)), strat_key))


def _build_probe_pipeline(C: float = 0.005, random_state: int = 42) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(C=C, max_iter=1000, solver="lbfgs", random_state=random_state)),
    ])


def fit_inlp_projection(
    X_tr: np.ndarray,
    nuisance_arrays: Optional[Sequence[np.ndarray]] = None,
    n_iters: int = 5,
    c_nuis: float = 0.1,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute standardization statistics (mean, scale) and an Iterative Nullspace
    Projection (INLP) matrix on training activations to remove linear directions
    predictive of nuisance variables (dataset template, trailing period, short span).
    """
    X_arr = np.asarray(X_tr, dtype=np.float32)
    mean_ = X_arr.mean(axis=0, keepdims=True)
    scale_ = X_arr.std(axis=0, keepdims=True)
    scale_ = np.where(scale_ < 1e-6, 1.0, scale_).astype(np.float32)

    Xs = (X_arr - mean_) / scale_
    dim = Xs.shape[1]
    P = np.eye(dim, dtype=np.float32)

    if not nuisance_arrays or n_iters <= 0:
        return mean_.astype(np.float32), scale_, P

    Xp = Xs.copy()
    for _ in range(n_iters):
        for nz in nuisance_arrays:
            nz_arr = np.asarray(nz, dtype=int)
            if len(np.unique(nz_arr)) < 2:
                continue
            clf_n = LogisticRegression(C=c_nuis, max_iter=150, tol=1e-3, solver="lbfgs", random_state=random_state)
            clf_n.fit(Xp, nz_arr)
            w = clf_n.coef_[0].astype(np.float32)
            norm = float(np.linalg.norm(w))
            if norm < 1e-8:
                continue
            w = w / norm
            Xp = Xp - np.outer(Xp @ w, w)
            P = P - np.outer(P @ w, w)

    return mean_.astype(np.float32), scale_, P


def _fit_single_probe(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    C: float,
    nuisance_arrays: Optional[Sequence[np.ndarray]] = None,
    inlp_iters: int = 5,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Fit an INLP-debiased (or standard if no nuisance arrays) linear probe."""
    if nuisance_arrays:
        mean_, scale_, proj = fit_inlp_projection(
            X_tr, nuisance_arrays=nuisance_arrays, n_iters=inlp_iters, random_state=random_state
        )
        Xp = ((np.asarray(X_tr, dtype=np.float32) - mean_) / scale_) @ proj
        clf = LogisticRegression(C=float(C), max_iter=1000, solver="lbfgs", random_state=random_state)
        clf.fit(Xp, y_tr)
        return {
            "scaler_mean": mean_.squeeze(0),
            "scaler_scale": scale_.squeeze(0),
            "proj_matrix": proj,
            "classifier": clf,
            "pipeline": None,
        }

    pipe = _build_probe_pipeline(C=float(C), random_state=random_state)
    pipe.fit(X_tr, y_tr)
    return {
        "scaler_mean": None,
        "scaler_scale": None,
        "proj_matrix": None,
        "classifier": None,
        "pipeline": pipe,
    }


def _score_single_probe(X: np.ndarray, probe_obj: Dict[str, Any]) -> np.ndarray:
    """Return decision-function logits for a fitted probe artifact."""
    X_arr = np.asarray(X, dtype=np.float32)
    if probe_obj.get("pipeline") is not None:
        return probe_obj["pipeline"].decision_function(X_arr)
    mean_ = probe_obj["scaler_mean"]
    scale_ = probe_obj["scaler_scale"]
    proj = probe_obj["proj_matrix"]
    clf = probe_obj["classifier"]
    Xp = ((X_arr - mean_) / scale_) @ proj
    return clf.decision_function(Xp)


def sweep_intermediate_layers(
    pools: Dict[str, np.ndarray],
    train_indices: np.ndarray,
    y_all: np.ndarray,
    sources_all: np.ndarray,
    c_grid: Sequence[float] = (0.002, 0.005, 0.02, 0.1),
    pool_modes: Sequence[str] = ("resp_mean",),
    n_splits: int = 5,
    random_state: int = 42,
    groups_all: Optional[np.ndarray] = None,
    nuisance_all: Optional[Sequence[np.ndarray]] = None,
    inlp_iters: int = 5,
) -> Dict[str, Any]:
    """
    Evaluate linear probing accuracy and ROC-AUC for every transformer layer [1..L]
    strictly using cross-validation on the specified training indices.
    """
    y_train = y_all[train_indices]
    src_train = sources_all[train_indices]
    grp_train = groups_all[train_indices] if groups_all is not None else None
    nuis_train = [np.asarray(nz)[train_indices] for nz in nuisance_all] if nuisance_all else None

    folds = _make_stratified_folds(
        y_train, src_train, n_splits=n_splits, random_state=random_state, groups=grp_train
    )

    num_layers = int(pools["resp_mean"].shape[1])
    sweep_records: List[Dict[str, Any]] = []

    for mode in pool_modes:
        if mode not in pools:
            continue
        X_mode = pools[mode][train_indices].astype(np.float32)  # (N_train, L, D)

        for layer_idx in range(1, num_layers + 1):
            X_layer = X_mode[:, layer_idx - 1, :]
            # Precompute fold projections once per (layer, fold) instead of repeating across c_grid
            fold_data: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
            for tr_i, val_i in folds:
                if nuis_train:
                    fold_nuis = [nz[tr_i] for nz in nuis_train]
                    mean_, scale_, proj = fit_inlp_projection(
                        X_layer[tr_i],
                        nuisance_arrays=fold_nuis,
                        n_iters=inlp_iters,
                        random_state=random_state,
                    )
                    X_tr_p = ((X_layer[tr_i] - mean_) / scale_) @ proj
                    X_val_p = ((X_layer[val_i] - mean_) / scale_) @ proj
                else:
                    scaler = StandardScaler()
                    X_tr_p = scaler.fit_transform(X_layer[tr_i])
                    X_val_p = scaler.transform(X_layer[val_i])
                fold_data.append((tr_i, val_i, X_tr_p, X_val_p))

            best_c = float(c_grid[0])
            best_auc = -1.0
            best_metrics: Dict[str, float] = {}

            for c_val in c_grid:
                oof_logits = np.zeros(len(y_train), dtype=np.float64)
                for tr_i, val_i, X_tr_p, X_val_p in fold_data:
                    clf = LogisticRegression(
                        C=float(c_val), max_iter=500, tol=1e-3, solver="lbfgs", random_state=random_state
                    )
                    clf.fit(X_tr_p, y_train[tr_i])
                    oof_logits[val_i] = clf.decision_function(X_val_p)

                oof_probs = 1.0 / (1.0 + np.exp(-np.clip(oof_logits, -30.0, 30.0)))
                oof_preds = (oof_probs >= 0.5).astype(int)
                roc = float(roc_auc_score(y_train, oof_probs))
                acc = float(accuracy_score(y_train, oof_preds))
                f1 = float(f1_score(y_train, oof_preds, zero_division=0))
                pr = float(average_precision_score(y_train, oof_probs))

                if roc > best_auc:
                    best_auc = roc
                    best_c = float(c_val)
                    best_metrics = {
                        "cv_accuracy": acc,
                        "cv_f1": f1,
                        "cv_roc_auc": roc,
                        "cv_pr_auc": pr,
                    }

            sweep_records.append({
                "pool_mode": mode,
                "layer": layer_idx,
                "best_C": best_c,
                **best_metrics,
            })

    df_sweep = pd.DataFrame(sweep_records)
    best_by_mode: Dict[str, Dict[str, Any]] = {}
    for mode in pool_modes:
        sub = df_sweep[df_sweep["pool_mode"] == mode]
        if not sub.empty:
            top_row = sub.sort_values(by=["cv_roc_auc", "cv_accuracy"], ascending=False).iloc[0]
            best_by_mode[mode] = {
                "layer": int(top_row["layer"]),
                "best_C": float(top_row["best_C"]),
                "cv_accuracy": float(top_row["cv_accuracy"]),
                "cv_roc_auc": float(top_row["cv_roc_auc"]),
                "cv_f1": float(top_row["cv_f1"]),
            }

    return {
        "num_layers": num_layers,
        "train_samples": int(len(train_indices)),
        "n_splits": n_splits,
        "best_by_mode": best_by_mode,
        "per_layer_results": sweep_records,
    }


def select_diverse_intermediate_layers(
    sweep_results: Dict[str, Any],
    pool_mode: str = "resp_mean",
    top_k: int = 3,
    min_spacing: int = 3,
    exclude_final_layer: bool = True,
) -> List[Tuple[int, float]]:
    """
    Select top-k well-spaced intermediate layers and their tuned regularization C
    from training CV sweep results.
    """
    num_layers = int(sweep_results["num_layers"])
    rows = [
        r for r in sweep_results["per_layer_results"]
        if r["pool_mode"] == pool_mode and (not exclude_final_layer or r["layer"] < num_layers)
    ]
    rows.sort(key=lambda r: (r["cv_roc_auc"], r["cv_accuracy"]), reverse=True)

    selected: List[Tuple[int, float]] = []
    for r in rows:
        l_idx = int(r["layer"])
        if all(abs(l_idx - s_l) >= min_spacing for s_l, _ in selected):
            selected.append((l_idx, float(r["best_C"])))
            if len(selected) >= top_k:
                break

    selected.sort(key=lambda x: x[0])
    return selected


def fit_and_extract_probe_features(
    pools: Dict[str, np.ndarray],
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    y_all: np.ndarray,
    sources_all: np.ndarray,
    layer_c_specs: Sequence[Tuple[int, str, float]],
    n_splits: int = 5,
    random_state: int = 42,
    groups_all: Optional[np.ndarray] = None,
    nuisance_all: Optional[Sequence[np.ndarray]] = None,
    probe_fit_mask_all: Optional[np.ndarray] = None,
    inlp_iters: int = 5,
    include_prob_features: bool = True,
    include_max_logit: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Fit leak-free intermediate hidden-state linear probes.

    When `probe_fit_mask_all` is provided (e.g., style-balanced TruthfulQA + FEVER rows
    only), probes are fit strictly on `train_indices ∩ probe_fit_mask_all`:
      - Rows inside the fit subset receive 5-fold (grouped) out-of-fold logits.
      - Training rows outside the fit subset (e.g. HaluEval) are scored by the full
        fit-subset probe with zero leakage since they were excluded from probe fitting.
      - Test rows are scored by the full fit-subset probe.
    """
    train_indices = np.asarray(train_indices, dtype=np.int64)
    test_indices = np.asarray(test_indices, dtype=np.int64)

    if probe_fit_mask_all is not None:
        fit_mask_tr = np.asarray(probe_fit_mask_all, dtype=bool)[train_indices]
    else:
        fit_mask_tr = np.ones(len(train_indices), dtype=bool)

    fit_global_idx = train_indices[fit_mask_tr]
    nonfit_tr_pos = np.where(~fit_mask_tr)[0]
    fit_tr_pos = np.where(fit_mask_tr)[0]

    y_fit = y_all[fit_global_idx]
    src_fit = sources_all[fit_global_idx]
    grp_fit = groups_all[fit_global_idx] if groups_all is not None else None
    nuis_fit = [np.asarray(nz)[fit_global_idx] for nz in nuisance_all] if nuisance_all else None

    folds = _make_stratified_folds(
        y_fit, src_fit, n_splits=n_splits, random_state=random_state, groups=grp_fit
    )

    train_cols: Dict[str, np.ndarray] = {}
    test_cols: Dict[str, np.ndarray] = {}
    fitted_probes: List[Dict[str, Any]] = []

    train_logit_matrix: List[np.ndarray] = []
    test_logit_matrix: List[np.ndarray] = []

    for layer_idx, pool_mode, c_val in layer_c_specs:
        X_full = pools[pool_mode][:, layer_idx - 1, :].astype(np.float32)
        X_fit = X_full[fit_global_idx]
        X_te = X_full[test_indices]

        full_probe = _fit_single_probe(
            X_fit,
            y_fit,
            C=float(c_val),
            nuisance_arrays=nuis_fit,
            inlp_iters=inlp_iters,
            random_state=random_state,
        )

        oof_logits = np.zeros(len(train_indices), dtype=np.float64)
        if len(nonfit_tr_pos) > 0:
            oof_logits[nonfit_tr_pos] = _score_single_probe(X_full[train_indices[nonfit_tr_pos]], full_probe)

        for tr_i, val_i in folds:
            fold_nuis = [nz[tr_i] for nz in nuis_fit] if nuis_fit else None
            fold_probe = _fit_single_probe(
                X_fit[tr_i],
                y_fit[tr_i],
                C=float(c_val),
                nuisance_arrays=fold_nuis,
                inlp_iters=inlp_iters,
                random_state=random_state,
            )
            oof_logits[fit_tr_pos[val_i]] = _score_single_probe(X_fit[val_i], fold_probe)

        test_logits = _score_single_probe(X_te, full_probe)

        feat_logit = f"probe_{pool_mode}_l{layer_idx}_logit"
        feat_prob = f"probe_{pool_mode}_l{layer_idx}_prob"

        train_cols[feat_logit] = oof_logits
        test_cols[feat_logit] = test_logits
        if include_prob_features:
            train_cols[feat_prob] = 1.0 / (1.0 + np.exp(-np.clip(oof_logits, -30.0, 30.0)))
            test_cols[feat_prob] = 1.0 / (1.0 + np.exp(-np.clip(test_logits, -30.0, 30.0)))

        train_logit_matrix.append(oof_logits)
        test_logit_matrix.append(test_logits)

        fitted_probes.append({
            "layer": int(layer_idx),
            "pool_mode": str(pool_mode),
            "C": float(c_val),
            "logit_feature": feat_logit,
            "prob_feature": feat_prob if include_prob_features else None,
            **full_probe,
        })

    # Add cross-layer probe summary features
    tr_mat = np.stack(train_logit_matrix, axis=1)
    te_mat = np.stack(test_logit_matrix, axis=1)
    train_cols["probe_mean_logit"] = tr_mat.mean(axis=1)
    test_cols["probe_mean_logit"] = te_mat.mean(axis=1)
    if include_max_logit:
        train_cols["probe_max_logit"] = tr_mat.max(axis=1)
        test_cols["probe_max_logit"] = te_mat.max(axis=1)
    train_cols["probe_std_logit"] = tr_mat.std(axis=1)
    test_cols["probe_std_logit"] = te_mat.std(axis=1)

    probe_bundle = {
        "probes": fitted_probes,
        "probe_layers": sorted(set(int(p["layer"]) for p in fitted_probes)),
        "pool_modes": sorted(set(str(p["pool_mode"]) for p in fitted_probes)),
        "probe_feature_names": list(train_cols.keys()),
        "include_prob_features": bool(include_prob_features),
        "include_max_logit": bool(include_max_logit),
        "debiased_inlp": bool(nuisance_all is not None),
    }

    return pd.DataFrame(train_cols), pd.DataFrame(test_cols), probe_bundle


def score_with_probe_bundle(
    pooled_vectors: Dict[str, np.ndarray],
    probe_bundle: Dict[str, Any],
) -> Dict[str, float]:
    """
    Score a single live inference example's pooled intermediate hidden vectors
    using the serialized layer_probes.joblib bundle.
    """
    out: Dict[str, float] = {}
    logits_list: List[float] = []
    include_prob = probe_bundle.get("include_prob_features", True)
    include_max = probe_bundle.get("include_max_logit", True)

    for spec in probe_bundle["probes"]:
        key = f"{spec['pool_mode']}_l{spec['layer']}"
        vec = pooled_vectors.get(key)
        if vec is None:
            raise KeyError(f"Missing pooled hidden vector '{key}' for intermediate probe scoring.")
        x_arr = np.asarray(vec, dtype=np.float32).reshape(1, -1)
        logit = float(_score_single_probe(x_arr, spec)[0])
        out[spec["logit_feature"]] = logit
        if include_prob and spec.get("prob_feature"):
            prob = float(1.0 / (1.0 + np.exp(-np.clip(logit, -30.0, 30.0))))
            out[spec["prob_feature"]] = prob
        logits_list.append(logit)

    arr = np.asarray(logits_list, dtype=np.float64)
    out["probe_mean_logit"] = float(arr.mean())
    if include_max:
        out["probe_max_logit"] = float(arr.max())
    out["probe_std_logit"] = float(arr.std())
    return out


def _tune_meta_models_cv(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    meta_train: pd.DataFrame,
    random_state: int = 42,
    groups_train: Optional[np.ndarray] = None,
) -> Tuple[Pipeline, XGBClassifier, Dict[str, Any]]:
    """
    Select regularized Logistic Regression C and XGBoost hyperparameters strictly
    via 5-fold stratified (grouped) CV on the training split, then refit on full X_train.
    """
    y_arr = y_train.to_numpy(dtype=int)
    src_arr = meta_train["source_dataset"].astype(str).to_numpy()
    folds = _make_stratified_folds(
        y_arr, src_arr, n_splits=5, random_state=random_state, groups=groups_train
    )

    # 1. Tune Logistic Regression C
    lr_candidates = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0)
    best_lr_c = 0.05
    best_lr_score = -1.0
    for c_val in lr_candidates:
        oof = np.zeros(len(X_train), dtype=np.float64)
        for tr_i, val_i in folds:
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(C=c_val, max_iter=1000, solver="lbfgs", random_state=random_state)),
            ])
            pipe.fit(X_train.iloc[tr_i], y_arr[tr_i])
            oof[val_i] = pipe.predict_proba(X_train.iloc[val_i])[:, 1]
        score = 0.5 * roc_auc_score(y_arr, oof) + 0.5 * accuracy_score(y_arr, (oof >= 0.5).astype(int))
        if score > best_lr_score:
            best_lr_score = score
            best_lr_c = c_val

    lr_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(C=best_lr_c, max_iter=1000, solver="lbfgs", random_state=random_state)),
    ])
    lr_pipeline.fit(X_train, y_arr)

    # 2. Tune XGBoost configuration
    xgb_candidates = [
        {"n_estimators": 100, "max_depth": 3, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.7, "gamma": 0.2, "reg_lambda": 2.0},
        {"n_estimators": 150, "max_depth": 3, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.7, "gamma": 0.2, "reg_lambda": 2.0},
        {"n_estimators": 200, "max_depth": 4, "learning_rate": 0.03, "subsample": 0.8, "colsample_bytree": 0.6, "gamma": 0.2, "reg_lambda": 3.0},
        {"n_estimators": 250, "max_depth": 4, "learning_rate": 0.03, "subsample": 0.8, "colsample_bytree": 0.6, "gamma": 0.3, "reg_lambda": 5.0},
    ]
    best_xgb_params = xgb_candidates[1]
    best_xgb_score = -1.0
    for params in xgb_candidates:
        oof = np.zeros(len(X_train), dtype=np.float64)
        for tr_i, val_i in folds:
            mdl = XGBClassifier(
                **params,
                eval_metric="logloss",
                random_state=random_state,
                n_jobs=-1,
            )
            mdl.fit(X_train.iloc[tr_i], y_arr[tr_i])
            oof[val_i] = mdl.predict_proba(X_train.iloc[val_i])[:, 1]
        score = 0.5 * roc_auc_score(y_arr, oof) + 0.5 * accuracy_score(y_arr, (oof >= 0.5).astype(int))
        if score > best_xgb_score:
            best_xgb_score = score
            best_xgb_params = params

    xgb_model = XGBClassifier(
        **best_xgb_params,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=-1,
    )
    xgb_model.fit(X_train, y_arr)

    tuning_info = {
        "best_lr_C": best_lr_c,
        "best_lr_cv_score": float(best_lr_score),
        "best_xgb_params": best_xgb_params,
        "best_xgb_cv_score": float(best_xgb_score),
    }
    return lr_pipeline, xgb_model, tuning_info


def _resolve_supervised_signals_path(model_id: str, univ_path: Path) -> Path:
    """Locate supervised_signals_combined.parquet containing prompt, response, and num_tokens."""
    exp_root = get_model_experiment_dir(model_id)
    candidates = [
        exp_root / "supervised_signals_combined.parquet",
        univ_path.parent.parent / "supervised_signals_combined.parquet",
        REPO_ROOT / "experiments" / "baselines" / "supervised_signals_combined.parquet",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"supervised_signals_combined.parquet not found for '{model_id}' in {[str(c) for c in candidates]}"
    )


def train_intermediate_models_for_model(
    model_id: str = "Qwen/Qwen3.5-0.8B",
    universal_features_path: Optional[Union[str, Path]] = None,
    intermediate_dir: Optional[Union[str, Path]] = None,
    old_results_path: Optional[Union[str, Path]] = None,
    test_size: float = 0.2,
    random_state: int = 42,
    top_k_probe_layers: int = 3,
) -> Dict[str, Any]:
    """
    Run prompt-grouped, INLP-debiased intermediate probing training and evaluation:
      1. Prompt-grouped 80/20 stratified split (zero TruthfulQA question leakage).
      2. INLP-debiased resp_mean linear probes fit strictly on style-balanced train rows
         (TruthfulQA + FEVER) to eliminate HaluEval punctuation/length shortcuts.
      3. Surface-invariant relative logit-lens dynamics (KL/JS divergence & prob gains)
         combined with the 19 Universal Core features (40 features total).
      4. Save models to models/{slug}_intermediate/ leaving models/{slug}/ untouched.
    """
    t_start = time.perf_counter()
    slug = get_model_slug(model_id)
    exp_dir = Path(intermediate_dir) if intermediate_dir is not None else get_intermediate_experiment_dir(model_id)
    save_dir = get_intermediate_saved_model_dir(model_id)

    univ_path = Path(universal_features_path) if universal_features_path is not None else get_universal_features_path(model_id)
    inter_parquet = exp_dir / "intermediate_signals_combined.parquet"
    pools_npz = exp_dir / "hidden_states_pooled.npz"
    sig_parquet = _resolve_supervised_signals_path(model_id, univ_path)

    if not univ_path.exists():
        raise FileNotFoundError(f"Universal features not found: '{univ_path}'")
    if not inter_parquet.exists() or not pools_npz.exists():
        raise FileNotFoundError(
            f"Intermediate representations not found in '{exp_dir}'. "
            "Run src.signals.intermediate_probing.extract_dataset_intermediate_representations first."
        )

    df_univ = pd.read_parquet(univ_path)
    df_inter = pd.read_parquet(inter_parquet)
    df_sig = pd.read_parquet(sig_parquet)
    npz_data = np.load(pools_npz, allow_pickle=False)
    pools = {k: npz_data[k] for k in npz_data.files}

    # Align all tables strictly to df_univ ID order
    df_univ["id"] = df_univ["id"].astype(str)
    df_inter["id"] = df_inter["id"].astype(str)
    df_sig["id"] = df_sig["id"].astype(str)
    id_order = df_univ["id"].tolist()

    df_inter = df_inter.set_index("id").loc[id_order].reset_index()
    df_sig = df_sig.set_index("id").loc[id_order].reset_index()

    npz_id_map = {str(eid): idx for idx, eid in enumerate(pools["ids"])}
    npz_order = np.array([npz_id_map[eid] for eid in id_order], dtype=np.int64)
    for k in ("ids", "labels", "sources", "resp_mean", "resp_last", "prompt_last"):
        if k in pools:
            pools[k] = pools[k][npz_order]

    X_univ = df_univ[UNIVERSAL_CORE_FEATURES].copy()
    y_all = df_univ["label"].astype(int).copy()
    meta_all = df_univ[METADATA_COLUMNS].copy()
    y_np = y_all.to_numpy(dtype=int)
    src_np = meta_all["source_dataset"].astype(str).to_numpy()
    prompts_np = df_sig["prompt"].astype(str).to_numpy()

    # Prompt-grouped 80/20 stratified split (prevents TruthfulQA question leakage across train/test)
    group_keys = build_prompt_group_keys(src_np, prompts_np, id_order)
    strat_key = np.array([f"{s}_{lbl}" for s, lbl in zip(src_np, y_np)])
    n_splits_split = max(2, int(round(1.0 / test_size)))
    sgkf_split = StratifiedGroupKFold(n_splits=n_splits_split, shuffle=True, random_state=random_state)
    train_idx, test_idx = next(sgkf_split.split(np.zeros(len(y_np)), strat_key, group_keys))
    train_idx = np.asarray(train_idx, dtype=np.int64)
    test_idx = np.asarray(test_idx, dtype=np.int64)

    # Surface nuisance indicators (used ONLY inside training folds for INLP projection)
    ends_period_np = df_sig["response"].astype(str).str.strip().str.endswith(".").to_numpy(dtype=int)
    is_short_np = (df_sig["num_tokens"].to_numpy(dtype=float) <= 5.0).astype(int)
    is_fever_np = (src_np == "fever").astype(int)
    nuisance_all = [is_fever_np, ends_period_np, is_short_np]

    # Fit probes strictly on style-balanced datasets (TruthfulQA + FEVER) to avoid HaluEval period/length shortcuts
    has_tqa_fev = int(np.sum(src_np[train_idx] != "halueval")) >= 100
    probe_fit_mask = (src_np != "halueval") if has_tqa_fev else np.ones(len(y_np), dtype=bool)
    sweep_train_idx = train_idx[probe_fit_mask[train_idx]]

    # Step A: Layer-by-layer INLP-debiased grouped CV sweep on style-balanced train rows
    logger.info(
        f"Running grouped, INLP-debiased resp_mean CV sweep on {len(sweep_train_idx)} "
        f"style-balanced train rows (held-out test={len(test_idx)})..."
    )
    sweep_results = sweep_intermediate_layers(
        pools=pools,
        train_indices=sweep_train_idx,
        y_all=y_np,
        sources_all=src_np,
        pool_modes=("resp_mean",),
        random_state=random_state,
        groups_all=group_keys,
        nuisance_all=nuisance_all,
        inlp_iters=5,
    )
    with open(exp_dir / "layer_sweep_results.json", "w", encoding="utf-8") as f:
        json.dump(sweep_results, f, indent=2)

    for mode, info in sweep_results["best_by_mode"].items():
        logger.info(
            f"  Best [{mode}] -> Layer {info['layer']} (C={info['best_C']}): "
            f"CV Acc={info['cv_accuracy']:.4f}, ROC-AUC={info['cv_roc_auc']:.4f}"
        )

    # Select top diverse intermediate resp_mean layers ONLY (drop resp_last and prompt_last)
    sel_resp_mean = select_diverse_intermediate_layers(
        sweep_results, pool_mode="resp_mean", top_k=top_k_probe_layers, min_spacing=3, exclude_final_layer=True
    )
    layer_c_specs: List[Tuple[int, str, float]] = [(l, "resp_mean", c) for l, c in sel_resp_mean]
    logger.info(f"Selected debiased resp_mean probe specs: {layer_c_specs}")

    # Step B: Leak-free grouped OOF probe logits (compact 5 features, no redundant _prob/max duplicates)
    df_probe_train, df_probe_test, probe_bundle = fit_and_extract_probe_features(
        pools=pools,
        train_indices=train_idx,
        test_indices=test_idx,
        y_all=y_np,
        sources_all=src_np,
        layer_c_specs=layer_c_specs,
        random_state=random_state,
        groups_all=group_keys,
        nuisance_all=nuisance_all,
        probe_fit_mask_all=probe_fit_mask,
        inlp_iters=5,
        include_prob_features=False,
        include_max_logit=False,
    )

    logit_lens_layers = pools["logit_lens_layers"].tolist() if "logit_lens_layers" in pools else []
    probe_bundle["logit_lens_layers"] = [int(x) for x in logit_lens_layers]
    probe_bundle["model_id"] = model_id

    # Step C: Assemble 40-feature matrix (19 Universal Core + 16 Relative Logit-Lens + 5 Debiased Probes)
    all_inter_scalar_cols = [c for c in df_inter.columns if c not in METADATA_COLUMNS]
    rel_ll_cols = get_relative_logit_lens_columns(all_inter_scalar_cols)
    forbidden_overlap = (set(rel_ll_cols) | set(UNIVERSAL_CORE_FEATURES) | set(df_probe_train.columns)).intersection(
        FORBIDDEN_FEATURE_COLUMNS
    )
    if forbidden_overlap:
        raise ValueError(f"Forbidden columns detected in intermediate feature set: {forbidden_overlap}")

    X_base_train = pd.concat(
        [
            X_univ.iloc[train_idx].reset_index(drop=True),
            df_inter[rel_ll_cols].iloc[train_idx].reset_index(drop=True),
            df_probe_train.reset_index(drop=True),
        ],
        axis=1,
    )
    X_base_test = pd.concat(
        [
            X_univ.iloc[test_idx].reset_index(drop=True),
            df_inter[rel_ll_cols].iloc[test_idx].reset_index(drop=True),
            df_probe_test.reset_index(drop=True),
        ],
        axis=1,
    )
    feature_columns = list(X_base_train.columns)
    probe_bundle["feature_columns"] = feature_columns
    probe_bundle["intermediate_scalar_columns"] = rel_ll_cols

    if not np.isfinite(X_base_train.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite values in X_base_train.")
    if not np.isfinite(X_base_test.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite values in X_base_test.")

    y_train = y_all.iloc[train_idx].reset_index(drop=True)
    y_test = y_all.iloc[test_idx].reset_index(drop=True)
    meta_train = meta_all.iloc[train_idx].reset_index(drop=True)
    meta_test = meta_all.iloc[test_idx].reset_index(drop=True)

    # Step D: Train and tune LR & XGBoost strictly on X_base_train with grouped CV
    logger.info(f"Training LR & XGBoost models on {len(feature_columns)} debiased features ({len(X_base_train)} train rows)...")
    lr_pipeline, xgb_model, tuning_info = _tune_meta_models_cv(
        X_train=X_base_train,
        y_train=y_train,
        meta_train=meta_train,
        random_state=random_state,
        groups_train=group_keys[train_idx],
    )

    lr_pred = lr_pipeline.predict(X_base_test)
    lr_prob = lr_pipeline.predict_proba(X_base_test)[:, 1]
    lr_metrics = evaluate_predictions(y_test, lr_pred, lr_prob)
    lr_subgroups = evaluate_by_source_dataset(y_test, lr_pred, lr_prob, meta_test)

    xgb_pred = xgb_model.predict(X_base_test)
    xgb_prob = xgb_model.predict_proba(X_base_test)[:, 1]
    xgb_metrics = evaluate_predictions(y_test, xgb_pred, xgb_prob)
    xgb_subgroups = evaluate_by_source_dataset(y_test, xgb_pred, xgb_prob, meta_test)

    # Evaluate best single debiased resp_mean probe on the grouped test split
    best_single = sweep_results["best_by_mode"].get("resp_mean", {})
    single_probe_metrics: Dict[str, Any] = {}
    if best_single:
        bl = best_single["layer"]
        bc = best_single["best_C"]
        X_sp = pools["resp_mean"][:, bl - 1, :].astype(np.float32)
        sp_probe = _fit_single_probe(
            X_sp[sweep_train_idx],
            y_np[sweep_train_idx],
            C=bc,
            nuisance_arrays=[nz[sweep_train_idx] for nz in nuisance_all],
            inlp_iters=5,
            random_state=random_state,
        )
        sp_logits = _score_single_probe(X_sp[test_idx], sp_probe)
        sp_prob = 1.0 / (1.0 + np.exp(-np.clip(sp_logits, -30.0, 30.0)))
        sp_pred = (sp_prob >= 0.5).astype(int)
        single_probe_metrics = {
            "layer": bl,
            "pool_mode": "resp_mean",
            "C": bc,
            "debiased_inlp": True,
            "overall": evaluate_predictions(y_test, sp_pred, sp_prob),
            "subgroups": evaluate_by_source_dataset(y_test, sp_pred, sp_prob, meta_test),
        }

    # Compare against old Universal Core models for this model
    if old_results_path is None:
        model_old_path = REPO_ROOT / "experiments" / "models" / slug / "combined" / "combined_model_results.json"
        if model_old_path.exists():
            old_results_path = model_old_path
        elif "qwen" in slug:
            old_results_path = REPO_ROOT / "experiments" / "baselines" / "combined" / "combined_model_results.json"

    lr_deltas: Dict[str, float] = {}
    xgb_deltas: Dict[str, float] = {}
    if old_results_path is not None and Path(old_results_path).exists():
        with open(old_results_path, "r", encoding="utf-8") as f:
            old_data = json.load(f)
        old_overall = old_data.get("overall_metrics", old_data)
        if "logistic_regression" in old_overall:
            lr_deltas = compute_baseline_comparison(lr_metrics, old_overall["logistic_regression"])
        if "xgboost" in old_overall:
            xgb_deltas = compute_baseline_comparison(xgb_metrics, old_overall["xgboost"])

    # Save new model artifacts (preserving old models/{slug}/)
    joblib.dump(lr_pipeline, save_dir / "lr_pipeline.joblib")
    joblib.dump(xgb_model, save_dir / "xgb_model.joblib")
    joblib.dump(probe_bundle, save_dir / "layer_probes.joblib")

    # Save combined feature table (train OOF + test)
    df_train_full = pd.concat([meta_train, X_base_train], axis=1)
    df_train_full["split"] = "train"
    df_test_full = pd.concat([meta_test, X_base_test], axis=1)
    df_test_full["split"] = "test"
    df_features_all = pd.concat([df_train_full, df_test_full], axis=0, ignore_index=True)
    df_features_all.to_parquet(exp_dir / "intermediate_features.parquet", index=False)

    # Save test predictions
    preds_df = pd.DataFrame({
        "id": meta_test["id"].to_numpy(),
        "source_dataset": meta_test["source_dataset"].to_numpy(),
        "label": y_test.to_numpy(),
        "lr_probability": lr_prob,
        "lr_prediction": lr_pred,
        "xgb_probability": xgb_prob,
        "xgb_prediction": xgb_pred,
    })
    preds_df.to_parquet(exp_dir / "intermediate_test_predictions.parquet", index=False)
    preds_df.to_csv(exp_dir / "intermediate_test_predictions.csv", index=False)

    elapsed_s = time.perf_counter() - t_start
    results = {
        "model_id": model_id,
        "model_slug": slug,
        "split_protocol": "stratified_group_kfold_by_prompt",
        "debiasing": "inlp_style_balanced_tqa_fever_resp_mean_only",
        "training_time_s": round(elapsed_s, 2),
        "train_samples": int(len(X_base_train)),
        "test_samples": int(len(X_base_test)),
        "total_features": len(feature_columns),
        "feature_breakdown": {
            "universal_core": len(UNIVERSAL_CORE_FEATURES),
            "intermediate_relative_logit_lens": len(rel_ll_cols),
            "intermediate_debiased_resp_mean_probes": len(df_probe_train.columns),
        },
        "selected_probe_specs": [
            {"layer": l, "pool_mode": m, "C": c} for l, m, c in layer_c_specs
        ],
        "logit_lens_layers": probe_bundle["logit_lens_layers"],
        "tuning_info": tuning_info,
        "best_single_layer_probe": single_probe_metrics,
        "overall_metrics": {
            "logistic_regression": lr_metrics,
            "xgboost": xgb_metrics,
        },
        "subgroup_breakdown_by_source": {
            "logistic_regression": lr_subgroups,
            "xgboost": xgb_subgroups,
        },
        "delta_vs_old_universal_core": {
            "logistic_regression": lr_deltas,
            "xgboost": xgb_deltas,
        },
        "artifacts": {
            "saved_model_dir": str(save_dir),
            "lr_pipeline": str(save_dir / "lr_pipeline.joblib"),
            "xgb_model": str(save_dir / "xgb_model.joblib"),
            "layer_probes": str(save_dir / "layer_probes.joblib"),
            "experiment_dir": str(exp_dir),
        },
    }

    with open(exp_dir / "intermediate_model_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(save_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Save CSV summary
    summary_rows = []
    for m_name, m_dict, d_dict in [
        ("logistic_regression", lr_metrics, lr_deltas),
        ("xgboost", xgb_metrics, xgb_deltas),
    ]:
        summary_rows.append({
            "model": m_name,
            "subset": "overall",
            "samples": len(y_test),
            "accuracy": m_dict["accuracy"],
            "precision": m_dict["precision"],
            "recall": m_dict["recall"],
            "f1": m_dict["f1"],
            "roc_auc": m_dict["roc_auc"],
            "pr_auc": m_dict["pr_auc"],
            "brier_score": m_dict["brier_score"],
            "ece": m_dict["ece"],
            "accuracy_delta_vs_old": d_dict.get("accuracy_delta", np.nan),
            "roc_auc_delta_vs_old": d_dict.get("roc_auc_delta", np.nan),
        })
    for m_name, sub_dict in [("logistic_regression", lr_subgroups), ("xgboost", xgb_subgroups)]:
        for ds, m_dict in sub_dict.items():
            summary_rows.append({
                "model": m_name,
                "subset": ds,
                "samples": m_dict["test_samples"],
                "accuracy": m_dict["accuracy"],
                "precision": m_dict["precision"],
                "recall": m_dict["recall"],
                "f1": m_dict["f1"],
                "roc_auc": m_dict["roc_auc"],
                "pr_auc": m_dict["pr_auc"],
                "brier_score": m_dict["brier_score"],
                "ece": m_dict["ece"],
                "accuracy_delta_vs_old": np.nan,
                "roc_auc_delta_vs_old": np.nan,
            })
    pd.DataFrame(summary_rows).to_csv(exp_dir / "intermediate_model_results.csv", index=False)

    logger.info("=" * 72)
    logger.info(f"INTERMEDIATE PROBING RETRAINING COMPLETE ({model_id})")
    logger.info(
        f"New LR  | Acc: {lr_metrics['accuracy']:.4f} ({lr_deltas.get('accuracy_delta', 0):+.4f}) | "
        f"F1: {lr_metrics['f1']:.4f} | ROC-AUC: {lr_metrics['roc_auc']:.4f} ({lr_deltas.get('roc_auc_delta', 0):+.4f})"
    )
    logger.info(
        f"New XGB | Acc: {xgb_metrics['accuracy']:.4f} ({xgb_deltas.get('accuracy_delta', 0):+.4f}) | "
        f"F1: {xgb_metrics['f1']:.4f} | ROC-AUC: {xgb_metrics['roc_auc']:.4f} ({xgb_deltas.get('roc_auc_delta', 0):+.4f})"
    )
    logger.info(f"Saved new models to '{save_dir}' (old models preserved).")
    logger.info("=" * 72)

    return results


def main():
    parser = argparse.ArgumentParser(description="Train LR & XGBoost with Intermediate Layer Probing.")
    parser.add_argument("--model-id", default="Qwen/Qwen3.5-0.8B", help="Target Hugging Face model ID.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Test fraction.")
    parser.add_argument("--top-k-layers", type=int, default=3, help="Number of diverse resp_mean probe layers.")
    args = parser.parse_args()

    train_intermediate_models_for_model(
        model_id=args.model_id,
        random_state=args.seed,
        test_size=args.test_size,
        top_k_probe_layers=args.top_k_layers,
    )


if __name__ == "__main__":
    main()
