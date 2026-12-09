"""Metrics for the imbalanced 3-class problem (accuracy alone is misleading)."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize


def softmax(scores: np.ndarray) -> np.ndarray:
    """Turn decision scores (e.g. Perceptron) into pseudo-probabilities."""
    z = scores - scores.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def classification_metrics(y_true, proba, name: str = "") -> pd.Series:
    """Macro/Weighted F1, one-vs-rest ROC-AUC and PR-AUC (+ accuracy)."""
    y_true = np.asarray(y_true)
    y_pred = proba.argmax(axis=1)
    y_bin = label_binarize(y_true, classes=[0, 1, 2])
    return pd.Series(
        {
            "Macro F1": f1_score(y_true, y_pred, average="macro"),
            "Weighted F1": f1_score(y_true, y_pred, average="weighted"),
            "ROC-AUC (OvR macro)": roc_auc_score(
                y_true, proba, multi_class="ovr", average="macro"
            ),
            "PR-AUC (macro)": average_precision_score(y_bin, proba, average="macro"),
            "F1 High": f1_score(y_true, y_pred, labels=[2], average="macro"),
            "Accuracy": accuracy_score(y_true, y_pred),
        },
        name=name,
    )
