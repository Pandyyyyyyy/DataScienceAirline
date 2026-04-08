from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.base import BaseEstimator
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .config import ID_COL, NOT_SATISFIED_LABELS, SATISFIED_LABELS, TARGET_COL
from .data import load_train, split_xy
from .preprocess import build_preprocessor, drop_leakage_and_fix_types, infer_feature_columns


def _ui_schema_from_training_data(
    X_train: pd.DataFrame, spec, max_categories: int = 50
) -> dict:
    """
    Schéma UI pour construire une interface simple:
    - listes déroulantes pour catégorielles (valeurs uniques observées)
    - inputs numériques avec min/max/median
    """
    ui: dict[str, dict] = {"categorical": {}, "numeric": {}}

    for c in spec.categorical_cols:
        if c not in X_train.columns:
            continue
        vals = (
            X_train[c]
            .astype(str)
            .str.strip()
            .replace({"nan": pd.NA, "None": pd.NA})
            .dropna()
            .unique()
            .tolist()
        )
        vals = sorted(vals)[:max_categories]
        ui["categorical"][c] = {"options": vals}

    for c in spec.numeric_cols:
        if c not in X_train.columns:
            continue
        s = pd.to_numeric(X_train[c], errors="coerce").dropna()
        if len(s) == 0:
            continue
        ui["numeric"][c] = {
            "min": float(s.min()),
            "max": float(s.max()),
            "median": float(s.median()),
        }

    return ui


def to_binary_target(y: pd.Series) -> pd.Series:
    y_norm = y.astype(str).str.strip()
    y_lower = y_norm.str.lower()
    # map various casings
    satisfied = y_lower.eq("satisfied")
    not_sat = y_lower.eq("neutral or dissatisfied")
    if not (satisfied | not_sat).all():
        # fallback: use sets if dataset variant differs
        satisfied = y_norm.isin(SATISFIED_LABELS) | y_lower.isin({s.lower() for s in SATISFIED_LABELS})
        not_sat = y_norm.isin(NOT_SATISFIED_LABELS) | y_lower.isin({s.lower() for s in NOT_SATISFIED_LABELS})
    if not (satisfied | not_sat).all():
        bad = y_norm[~(satisfied | not_sat)].unique()[:10]
        raise ValueError(f"Unknown target labels: {bad}")
    return satisfied.astype(int)


@dataclass(frozen=True)
class TrainOutputs:
    supervised_path: Path
    unsupervised_path: Path
    metrics_path: Path


def _eval_supervised_model(
    pipe: Pipeline, X_val: pd.DataFrame, y_val: pd.Series, name: str, feature_columns: list[str]
) -> dict:
    proba = pipe.predict_proba(X_val)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "model_name": name,
        "feature_columns": feature_columns,
        "n_val": int(len(X_val)),
        "accuracy": float(accuracy_score(y_val, pred)),
        "f1": float(f1_score(y_val, pred)),
        "roc_auc": float(roc_auc_score(y_val, proba)),
        "confusion_matrix": confusion_matrix(y_val, pred).tolist(),
        "classification_report": classification_report(y_val, pred, output_dict=True),
    }


def train_supervised(train_df: pd.DataFrame) -> tuple[Pipeline, dict]:
    train_df = drop_leakage_and_fix_types(train_df)

    X_raw, y_raw = split_xy(train_df)
    y = to_binary_target(y_raw)

    # Remove identifier from features
    if ID_COL in X_raw.columns:
        X_raw = X_raw.drop(columns=[ID_COL])

    feature_columns = X_raw.columns.tolist()
    spec = infer_feature_columns(pd.concat([X_raw, y], axis=1))

    X_train, X_val, y_train, y_val = train_test_split(
        X_raw, y, test_size=0.2, random_state=42, stratify=y
    )

    # Préprocesseur commun (scaling utile pour LogReg et cohérent pour RF)
    preprocessor = build_preprocessor(spec, scale_numeric=True)

    metrics: dict = {}
    metrics["ui_schema"] = _ui_schema_from_training_data(X_train, spec)

    # 1) Modèle 1 : Logistic Regression
    logreg = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        n_jobs=None,
        random_state=42,
    )
    pipe_logreg = Pipeline(steps=[("preprocess", preprocessor), ("model", logreg)])
    pipe_logreg.fit(X_train, y_train)
    m_logreg = _eval_supervised_model(
        pipe_logreg, X_val, y_val, "LogisticRegression", feature_columns
    )
    m_logreg["n_train"] = int(len(X_train))
    metrics["supervised_logreg"] = m_logreg

    # 2) Modèle 2 : RandomForestClassifier
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        n_jobs=-1,
        class_weight="balanced",
        random_state=42,
    )
    pipe_rf = Pipeline(steps=[("preprocess", preprocessor), ("model", rf)])
    pipe_rf.fit(X_train, y_train)
    m_rf = _eval_supervised_model(
        pipe_rf, X_val, y_val, "RandomForestClassifier", feature_columns
    )
    m_rf["n_train"] = int(len(X_train))
    metrics["supervised_rf"] = m_rf

    # 3) Choix du meilleur modèle (ROC-AUC prioritaire, sinon F1)
    def score_key(m: dict) -> tuple[float, float]:
        return float(m.get("roc_auc", 0.0)), float(m.get("f1", 0.0))

    best_name = "supervised_logreg"
    best_metrics = metrics[best_name]
    best_pipe = pipe_logreg

    if score_key(m_rf) > score_key(m_logreg):
        best_name = "supervised_rf"
        best_metrics = metrics[best_name]
        best_pipe = pipe_rf

    metrics["supervised"] = {
        "chosen_model": best_metrics["model_name"],
        "feature_columns": feature_columns,
        "n_train": best_metrics["n_train"],
        "n_val": best_metrics["n_val"],
        "accuracy": best_metrics["accuracy"],
        "f1": best_metrics["f1"],
        "roc_auc": best_metrics["roc_auc"],
        "confusion_matrix": best_metrics["confusion_matrix"],
        "classification_report": best_metrics["classification_report"],
    }

    return best_pipe, metrics


def train_unsupervised(train_df: pd.DataFrame, k_values: list[int] | None = None) -> tuple[Pipeline, dict]:
    """
    Clustering sur les features (sans la cible).
    - OnHot + scaling : nécessaire pour KMeans (distance euclidienne sensible à l'échelle).
    - On évalue via silhouette score (sur un échantillon si besoin).
    """
    if k_values is None:
        k_values = [2, 3, 4, 5, 6, 8, 10]

    df = drop_leakage_and_fix_types(train_df)
    X = df.drop(columns=[TARGET_COL]) if TARGET_COL in df.columns else df
    if ID_COL in X.columns:
        X = X.drop(columns=[ID_COL])

    feature_columns = X.columns.tolist()
    spec = infer_feature_columns(X)
    preprocessor = build_preprocessor(spec, scale_numeric=True)

    # Fit preprocessor once to get transformed matrix for silhouette/k selection
    Xt = preprocessor.fit_transform(X)

    # silhouette can be expensive; subsample if huge
    n = Xt.shape[0]
    rng = np.random.default_rng(42)
    if n > 30000:
        idx = rng.choice(n, size=30000, replace=False)
        Xt_eval = Xt[idx]
    else:
        Xt_eval = Xt

    sil_scores: dict[int, float] = {}
    best_k = None
    best_sil = -1.0
    for k in k_values:
        km = KMeans(n_clusters=k, random_state=42, n_init="auto")
        labels = km.fit_predict(Xt_eval)
        sil = float(silhouette_score(Xt_eval, labels))
        sil_scores[k] = sil
        if sil > best_sil:
            best_sil = sil
            best_k = k

    assert best_k is not None

    # Train final pipeline on full data using best_k
    km_final = KMeans(n_clusters=int(best_k), random_state=42, n_init="auto")
    pipe = Pipeline(steps=[("preprocess", preprocessor), ("model", km_final)])
    pipe.fit(X)

    metrics = {
        "unsupervised": {
            "model": "KMeans (with preprocessing pipeline)",
            "feature_columns": feature_columns,
            "best_k": int(best_k),
            "silhouette_scores": sil_scores,
            "silhouette_best": float(best_sil),
            "note": "Silhouette calculée sur un échantillon si dataset > 30k lignes.",
        }
    }
    return pipe, metrics


def train_all(
    train_path: str = "train.csv",
    artifacts_dir: str = "artifacts",
) -> TrainOutputs:
    artifacts = Path(artifacts_dir)
    artifacts.mkdir(parents=True, exist_ok=True)

    df = load_train(train_path)

    sup_pipe, sup_metrics = train_supervised(df)
    unsup_pipe, unsup_metrics = train_unsupervised(df)

    supervised_path = artifacts / "model_supervised.pkl"
    unsupervised_path = artifacts / "model_unsupervised.pkl"
    metrics_path = artifacts / "metrics.json"
    feature_cols_path = artifacts / "feature_columns.json"
    ui_schema_path = artifacts / "ui_schema.json"

    dump(sup_pipe, supervised_path)
    dump(unsup_pipe, unsupervised_path)

    metrics = {}
    metrics.update(sup_metrics)
    metrics.update(unsup_metrics)

    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    # Prefer supervised feature columns for inference (same raw input schema)
    sup_cols = metrics.get("supervised", {}).get("feature_columns")
    if isinstance(sup_cols, list) and len(sup_cols) > 0:
        feature_cols_path.write_text(json.dumps(sup_cols, indent=2), encoding="utf-8")
    ui = metrics.get("ui_schema")
    if isinstance(ui, dict) and ui:
        ui_schema_path.write_text(json.dumps(ui, indent=2), encoding="utf-8")
    return TrainOutputs(
        supervised_path=supervised_path,
        unsupervised_path=unsupervised_path,
        metrics_path=metrics_path,
    )

