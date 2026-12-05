"""Shared evaluation so Logistic Regression and XGBoost are scored identically."""
import os
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, ConfusionMatrixDisplay,
                             RocCurveDisplay)

FIG_DIR = "results/figures"
TABLE_DIR = "results/tables"


def compute_metrics(y_true, y_pred, y_proba, model_name: str) -> pd.DataFrame:
    """Return one row of metrics for a model."""
    return pd.DataFrame([{
        "model": model_name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_proba),
    }])


def save_metrics(metrics: pd.DataFrame, filename: str) -> None:
    os.makedirs(TABLE_DIR, exist_ok=True)
    metrics.to_csv(os.path.join(TABLE_DIR, filename), index=False)


def plot_confusion_matrix(y_true, y_pred, model_name: str) -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred)).plot()
    plt.title(f"Confusion matrix: {model_name}")
    plt.savefig(os.path.join(FIG_DIR, f"cm_{model_name}.png"), dpi=200, bbox_inches="tight")
    plt.close()


def plot_roc(y_true, y_proba, model_name: str) -> None:
    os.makedirs(FIG_DIR, exist_ok=True)
    RocCurveDisplay.from_predictions(y_true, y_proba)
    plt.title(f"ROC curve: {model_name}")
    plt.savefig(os.path.join(FIG_DIR, f"roc_{model_name}.png"), dpi=200, bbox_inches="tight")
    plt.close()
