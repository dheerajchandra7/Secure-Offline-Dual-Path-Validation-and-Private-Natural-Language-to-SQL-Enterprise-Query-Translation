"""Shared BGE-Base + Attention Nearest Centroid estimator.

Independent of FastAPI so the training notebook can run locally without the
backend. Notebook, training script, and API import this exact class, giving
joblib artifacts a stable module path.
"""
from __future__ import annotations
import numpy as np
from scipy.special import softmax
from sklearn.base import BaseEstimator, ClassifierMixin

class AttentionNearestCentroid(BaseEstimator, ClassifierMixin):
    """Attention-weighted cosine nearest-centroid classifier."""
    def __init__(self, attention_temperature=1.0, attention_smoothing=0.90,
                 distance_temperature=0.20, class_prior_strength=0.0):
        self.attention_temperature = attention_temperature
        self.attention_smoothing = attention_smoothing
        self.distance_temperature = distance_temperature
        self.class_prior_strength = class_prior_strength

    @staticmethod
    def _normalize_rows(values):
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        return values / np.maximum(norms, 1e-12)

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        if X.ndim != 2 or len(X) != len(y) or not np.isfinite(X).all():
            raise ValueError("X must be a finite 2D array aligned with y.")
        if len(np.unique(y)) < 2:
            raise ValueError("ANC requires at least two classes in the training data.")
        if self.attention_temperature <= 0 or self.distance_temperature <= 0:
            raise ValueError("Attention and distance temperatures must be positive.")
        self.classes_, inverse, counts = np.unique(y, return_inverse=True, return_counts=True)
        centroids = np.vstack([X[inverse == i].mean(axis=0) for i in range(len(self.classes_))])
        self.centroids_ = self._normalize_rows(centroids)
        between_class = np.maximum(np.var(centroids, axis=0), 1e-12)
        logits = np.log(between_class) / max(float(self.attention_temperature), 1e-6)
        attention = softmax(logits)
        uniform = np.full_like(attention, 1.0 / len(attention))
        smoothing = float(np.clip(self.attention_smoothing, 0.0, 1.0))
        self.feature_attention_ = (1.0 - smoothing) * attention + smoothing * uniform
        self.feature_attention_ /= np.maximum(self.feature_attention_.sum(), 1e-12)
        self.class_prior_ = counts.astype(np.float64) / counts.sum()
        self.class_count_ = dict(zip(self.classes_.tolist(), counts.tolist()))
        self.n_features_in_ = X.shape[1]
        return self

    def _decision_scores(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} input features.")
        if not np.isfinite(X).all():
            raise ValueError("X contains non-finite feature values.")
        Xn = self._normalize_rows(X)
        similarities = (Xn[:, None, :] * self.centroids_[None, :, :]
                        * self.feature_attention_[None, None, :]).sum(axis=2)
        scores = similarities / max(float(self.distance_temperature), 1e-6)
        if self.class_prior_strength:
            scores += float(self.class_prior_strength) * np.log(
                np.maximum(self.class_prior_, 1e-12))[None, :]
        return scores

    def predict(self, X):
        return self.classes_[np.argmax(self._decision_scores(X), axis=1)]

    def predict_proba(self, X):
        return softmax(self._decision_scores(X), axis=1)

    def decision_function(self, X):
        scores = self._decision_scores(X)
        return scores[:, 1] - scores[:, 0] if len(self.classes_) == 2 else scores
