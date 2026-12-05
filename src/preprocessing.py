"""Shared preprocessing for the BNPL repayment-risk project.

Every notebook imports from here so both models see the exact same data.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
RAW_PATH = "data/raw/bnpl_dataset.csv"
PROCESSED_DIR = "data/processed"
TARGET = "default"  # TODO: set to the dataset's actual target column


def load_raw(path: str = RAW_PATH) -> pd.DataFrame:
    """Load the raw Kaggle BNPL dataset."""
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicates / IDs and handle missing values. TODO: fill in."""
    df = df.drop_duplicates()
    return df


def encode(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode categorical columns."""
    cat_cols = df.select_dtypes(include="object").columns.drop(TARGET, errors="ignore")
    return pd.get_dummies(df, columns=list(cat_cols), drop_first=True)


def split(df: pd.DataFrame, test_size: float = 0.2):
    """Stratified train/test split with a fixed seed."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE)


def save_splits(X_train, X_test, y_train, y_test, out_dir: str = PROCESSED_DIR) -> None:
    """Write train.csv and test.csv so every notebook uses identical splits."""
    X_train.assign(**{TARGET: y_train}).to_csv(f"{out_dir}/train.csv", index=False)
    X_test.assign(**{TARGET: y_test}).to_csv(f"{out_dir}/test.csv", index=False)


def load_splits(out_dir: str = PROCESSED_DIR):
    """Load the saved splits as X_train, X_test, y_train, y_test."""
    train = pd.read_csv(f"{out_dir}/train.csv")
    test = pd.read_csv(f"{out_dir}/test.csv")
    return (train.drop(columns=[TARGET]), test.drop(columns=[TARGET]),
            train[TARGET], test[TARGET])
