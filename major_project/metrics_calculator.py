"""Notebook metric collector compatible with the BGE-ANC training notebook."""
from __future__ import annotations

import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


class MetricsCalculator:
    def __init__(self, labels=None, text_widget=None):
        self.labels = list(labels or [])
        self.text_widget = text_widget
        self.metrics_df = pd.DataFrame(
            columns=["Algorithm", "Accuracy", "Precision", "Recall", "F1-Score"]
        )

    def calculate_metrics(self, algorithm, y_pred, y_true, y_score=None):
        row = {
            "Algorithm": str(algorithm),
            "Accuracy": accuracy_score(y_true, y_pred) * 100,
            "Precision": precision_score(y_true, y_pred, average="macro", zero_division=0) * 100,
            "Recall": recall_score(y_true, y_pred, average="macro", zero_division=0) * 100,
            "F1-Score": f1_score(y_true, y_pred, average="macro", zero_division=0) * 100,
        }
        self.metrics_df = pd.concat(
            [self.metrics_df, pd.DataFrame([row])], ignore_index=True
        )
        return row
