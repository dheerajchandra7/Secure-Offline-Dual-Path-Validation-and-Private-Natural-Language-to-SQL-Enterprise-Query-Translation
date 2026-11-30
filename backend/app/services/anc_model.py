"""Shared Attention Nearest Centroid estimator used by training and inference."""
from __future__ import annotations

import numpy as np
from scipy.special import softmax
from sklearn.base import BaseEstimator, ClassifierMixin


class AttentionNearestCentroid(BaseEstimator, ClassifierMixin):
    """Attention-weighted cosine nearest-centroid classifier."""

    def __init__(
        self,
        attention_temperature: float = 1.0,
        attention_smoothing: float = 0.90,
        variance_epsilon: float = 1e-6,
        distance_temperature: float = 0.20,
        class_prior_strength: float = 0.0,
    ):
        self.attention_temperature = attention_temperature
        self.attention_smoothing = attention_smoothing
        self.variance_epsilon = variance_epsilon
        self.distance_temperature = distance_temperature
        self.class_prior_strength = class_prior_strength

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        if X.ndim != 2 or len(X) != len(y) or not np.isfinite(X).all():
            raise ValueError("X must be a finite 2D matrix aligned with y.")
        if not 0.0 <= self.attention_smoothing <= 1.0:
            raise ValueError("attention_smoothing must be between 0 and 1.")
        self.classes_, counts = np.unique(y, return_counts=True)
        if len(self.classes_) < 2:
            raise ValueError("ANC requires at least two classes.")

        self.n_features_in_ = X.shape[1]
        global_mean = X.mean(axis=0)
        between = np.zeros(self.n_features_in_, dtype=np.float64)
        within = np.zeros(self.n_features_in_, dtype=np.float64)
        centers = []
        for label in self.classes_:
            part = X[y == label]
            center = part.mean(axis=0)
            centers.append(center)
            between += len(part) * np.square(center - global_mean)
            within += np.square(part - center).sum(axis=0)

        centers = np.vstack(centers)
        self.centroids_ = centers / np.maximum(
            np.linalg.norm(centers, axis=1, keepdims=True),
            self.variance_epsilon,
        )
        scores = between / (within + self.variance_epsilon)
        finite = scores[np.isfinite(scores)]
        scale = np.median(finite) if finite.size else 1.0
        scores = np.clip(scores / max(float(scale), self.variance_epsilon), 0.0, 10.0)
        scores /= max(float(self.attention_temperature), self.variance_epsilon)
        scores -= scores.max()
        learned = softmax(scores)
        uniform = np.full(self.n_features_in_, 1.0 / self.n_features_in_)
        self.attention_weights_ = (
            (1.0 - self.attention_smoothing) * learned
            + self.attention_smoothing * uniform
        )
        self.class_count_ = dict(zip(self.classes_.tolist(), counts.tolist()))
        self.class_prior_ = counts.astype(np.float64) / counts.sum()
        return self

    def _distances(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("Feature dimension mismatch.")
        weights = self.attention_weights_[None, :]
        x_norm = np.sqrt(np.sum(weights * np.square(X), axis=1, keepdims=True))
        c_norm = np.sqrt(
            np.sum(weights * np.square(self.centroids_), axis=1, keepdims=True)
        ).T
        dot = (X * weights) @ self.centroids_.T
        similarity = dot / np.maximum(x_norm * c_norm, self.variance_epsilon)
        return 1.0 - np.clip(similarity, -1.0, 1.0)

    def predict_proba(self, X):
        distances = self._distances(X)
        temperature = max(float(self.distance_temperature), self.variance_epsilon)
        logits = -distances / temperature
        if self.class_prior_strength > 0:
            logits += self.class_prior_strength * np.log(
                np.maximum(self.class_prior_[None, :], self.variance_epsilon)
            )
        return softmax(logits, axis=1)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
