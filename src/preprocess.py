from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import ID_COL, TARGET_COL


@dataclass(frozen=True)
class PreprocessSpec:
    categorical_cols: list[str]
    numeric_cols: list[str]


def infer_feature_columns(df: pd.DataFrame) -> PreprocessSpec:
    if TARGET_COL in df.columns:
        feature_df = df.drop(columns=[TARGET_COL])
    else:
        feature_df = df

    # Drop id from modeling features (identifier, no signal)
    if ID_COL in feature_df.columns:
        feature_df = feature_df.drop(columns=[ID_COL])

    numeric_cols = feature_df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in feature_df.columns if c not in numeric_cols]
    return PreprocessSpec(categorical_cols=categorical_cols, numeric_cols=numeric_cols)


def build_preprocessor(spec: PreprocessSpec, scale_numeric: bool = True) -> ColumnTransformer:
    """
    Choix de préprocessing (justifications) :
    - Numériques : imputation médiane (robuste aux outliers, ex. retards) + scaling optionnel.
    - Catégorielles : imputation la plus fréquente + OneHotEncoder(handle_unknown='ignore')
      pour supporter des catégories inconnues en production (/predict).
    """

    numeric_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    numeric_pipe = Pipeline(steps=numeric_steps)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, spec.numeric_cols),
            ("cat", categorical_pipe, spec.categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor


def drop_leakage_and_fix_types(df: pd.DataFrame) -> pd.DataFrame:
    """
    Nettoyage léger et déterministe :
    - supprime colonnes non-features (id, cible) si nécessaire ailleurs
    - normalise certains libellés texte (trim)
    """
    out = df.copy()
    for c in out.select_dtypes(include=["object"]).columns:
        out[c] = out[c].astype(str).str.strip()
    return out

