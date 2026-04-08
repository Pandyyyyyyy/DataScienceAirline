from __future__ import annotations

import pandas as pd

from .config import ID_COL, TARGET_COL


def load_train(path: str) -> pd.DataFrame:
    # CSV exported with an extra index column
    df = pd.read_csv(path, index_col=0)
    if ID_COL not in df.columns:
        raise ValueError(f"Expected '{ID_COL}' column in train data.")
    if TARGET_COL not in df.columns:
        raise ValueError(f"Expected target column '{TARGET_COL}' in train data.")
    return df


def load_test(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    if ID_COL not in df.columns:
        raise ValueError(f"Expected '{ID_COL}' column in test data.")
    # Target may exist depending on file; we just don't require it
    return df


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    return X, y

