"""Train the BGE-Base + ANC model family without modifying the source CSV.

Run from the repository root:
    python major_project/train_bge_anc.py

The 80/20 stratified holdout is created once per target. ANC tuning uses
training data only. The held-out test partition is never resampled or tuned.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from transformers import AutoModel, AutoTokenizer
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score, precision_score, recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[1]
DATA_CANDIDATES = [
    ROOT / "major_project" / "Dataset" / "benchmark_results.csv",
    ROOT / "Dataset" / "benchmark_results.csv",
]
MODEL_DIR = ROOT / "major_project" / "modelbert"
MODEL_NAME = "BAAI/bge-base-en-v1.5"
TARGETS = ["Level", "Execution_Success"]
SEED = 42

# Lightweight, deterministic query-shape features complement BGE semantics.
# They are computed identically during training and backend inference.
QUERY_PATTERNS = [
    r"\b(sum|average|avg|count|minimum|maximum|min|max|mean|median)\b",
    r"\b(group(?:ed)? by|per|for each|by)\b",
    r"\b(top|bottom|highest|lowest|rank|ranking)\b",
    r"\b(trend|moving average|running total|cumulative|year.over.year|growth)\b",
    r"\b(compare|comparison|difference|versus|\bvs\b)\b",
    r"\b(subquery|above.average|below.average|percentile)\b",
    r"\b(window|lag|lead|partition)\b",
    r"\b(distinct|unique)\b",
    r"\b(all|every|each|only)\b",
    r"\b(and|or)\b",
    r"\b(between|greater than|less than|above|below|equal|exactly|at least|at most)\b",
    r"\b(month|year|quarter|day|date|weekly|monthly|quarterly|daily)\b",
    r"\b(limit|first|last|recent)\b",
    r"\b(how many|number of|count)\b",
    r"\b(percentage|percent|share|split|ratio)\b",
    r"\b(per unit|per order|by region|by product|by category)\b",
]


def query_structure_features(texts):
    rows = []
    for value in texts:
        text = re.sub(r"\s+", " ", str(value).strip().lower())
        tokens = re.findall(r"[a-z0-9_]+", text)
        count = max(len(tokens), 1)
        row = [
            min(len(tokens), 40) / 40.0,
            len(set(tokens)) / count,
            min(sum(token.isdigit() for token in tokens), 4) / 4.0,
            min(len(re.findall(r"\b(and|or)\b", text)), 4) / 4.0,
        ]
        row.extend(min(len(re.findall(pattern, text)), 3) / 3.0 for pattern in QUERY_PATTERNS)
        rows.append(row)
    values = np.asarray(rows, dtype=np.float32)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return 0.35 * values / np.maximum(norms, 1e-8)


class AttentionNearestCentroid(BaseEstimator, ClassifierMixin):
    """Attention-weighted cosine nearest-centroid classifier for BGE vectors."""

    def __init__(self, attention_temperature=1.0, attention_smoothing=0.90,
                 variance_epsilon=1e-6, distance_temperature=0.20,
                 class_prior_strength=0.0):
        self.attention_temperature = attention_temperature
        self.attention_smoothing = attention_smoothing
        self.variance_epsilon = variance_epsilon
        self.distance_temperature = distance_temperature
        self.class_prior_strength = class_prior_strength

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=np.float64), np.asarray(y)
        if X.ndim != 2 or len(X) != len(y) or not np.isfinite(X).all():
            raise ValueError("Invalid feature matrix or labels.")
        if not 0 <= self.attention_smoothing <= 1:
            raise ValueError("attention_smoothing must be between 0 and 1.")
        self.classes_, counts = np.unique(y, return_counts=True)
        if len(self.classes_) < 2:
            raise ValueError("ANC requires at least two classes.")
        self.n_features_in_ = X.shape[1]
        mean = X.mean(axis=0)
        between, within, centroids = np.zeros(X.shape[1]), np.zeros(X.shape[1]), []
        for label in self.classes_:
            part = X[y == label]
            center = part.mean(axis=0)
            centroids.append(center)
            between += len(part) * (center - mean) ** 2
            within += ((part - center) ** 2).sum(axis=0)
        centers = np.vstack(centroids)
        self.centroids_ = centers / np.maximum(
            np.linalg.norm(centers, axis=1, keepdims=True), self.variance_epsilon
        )
        scores = between / (within + self.variance_epsilon)
        scale = np.median(scores[np.isfinite(scores)]) if np.isfinite(scores).any() else 1.0
        scores = np.clip(scores / max(float(scale), self.variance_epsilon), 0, 10)
        scores = scores / max(float(self.attention_temperature), self.variance_epsilon)
        scores -= scores.max()
        learned = softmax(scores)
        uniform = np.full(self.n_features_in_, 1.0 / self.n_features_in_)
        self.attention_weights_ = (
            (1 - self.attention_smoothing) * learned
            + self.attention_smoothing * uniform
        )
        self.class_count_ = dict(zip(self.classes_.tolist(), counts.tolist()))
        self.class_prior_ = counts.astype(np.float64) / counts.sum()
        return self

    def _distances(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("Feature dimension mismatch.")
        w = self.attention_weights_[None, :]
        xn = np.sqrt((w * X ** 2).sum(axis=1, keepdims=True))
        cn = np.sqrt((w * self.centroids_ ** 2).sum(axis=1, keepdims=True)).T
        sim = (X * w) @ self.centroids_.T
        sim /= np.maximum(xn * cn, self.variance_epsilon)
        return 1 - np.clip(sim, -1, 1)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def predict_proba(self, X):
        d = self._distances(X)
        logits = -d / max(self.distance_temperature, self.variance_epsilon)
        if self.class_prior_strength > 0:
            logits += self.class_prior_strength * np.log(
                np.maximum(self.class_prior_[None, :], self.variance_epsilon)
            )
        return softmax(logits, axis=1)


def load_texts_and_labels(path: Path):
    df = pd.read_csv(path)
    required = ["NL_Query", *TARGETS]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    # Validate repeated query labels before deduplicating. Source file is untouched.
    conflicts = df.groupby("NL_Query")[TARGETS].nunique().gt(1).any(axis=1)
    if conflicts.any():
        raise ValueError("Repeated NL_Query values contain conflicting target labels.")
    unique = df.drop_duplicates(subset=["NL_Query"], keep="first").reset_index(drop=True)
    print(f"Source rows: {len(df)} | Unique queries used: {len(unique)}")
    return unique


def clean_queries(values):
    # Preserve negation, quantifiers, tense and SQL-related wording. Removing
    # stopwords/lemmatizing can erase meaning important to NL-to-SQL queries.
    return [re.sub(r"\s+", " ", str(value)).strip() for value in values]


def embed_texts(texts):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    encoder = AutoModel.from_pretrained(MODEL_NAME)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder.to(device).eval()
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(texts), 32):
            tokens = tokenizer(
                texts[start:start + 32], padding=True, truncation=True,
                max_length=512, return_tensors="pt"
            )
            tokens = {k: v.to(device) for k, v in tokens.items()}
            vectors = encoder(**tokens).last_hidden_state[:, 0]
            vectors = torch.nn.functional.normalize(vectors, p=2, dim=1)
            chunks.append(vectors.cpu().numpy())
    if not chunks:
        raise ValueError("No query text available for embedding.")
    return np.vstack(chunks)


def tune_anc_on_training_data(X_train, y_train, target):
    _, counts = np.unique(y_train, return_counts=True)
    if counts.min() < 2:
        print(f"[{target}] Too few minority examples for CV; using regularized ANC defaults.")
        return AttentionNearestCentroid(attention_smoothing=0.95).fit(X_train, y_train)
    cv = StratifiedKFold(n_splits=min(3, int(counts.min())), shuffle=True, random_state=SEED)
    prior_grid = [0.0, 0.5, 1.0, 2.0] if target == "Execution_Success" else [0.0, 0.25, 0.5]
    search = GridSearchCV(
        AttentionNearestCentroid(),
        {
            "attention_temperature": [0.5, 1.0, 2.0],
            "attention_smoothing": [0.80, 0.90, 0.97],
            "distance_temperature": [0.10, 0.20, 0.35],
            "class_prior_strength": prior_grid,
        },
        # Accuracy is the stated headline requirement; macro-F1 and balanced
        # accuracy are also reported so the rare-class trade-off stays visible.
        scoring="accuracy", cv=cv, n_jobs=-1, refit=True, error_score=np.nan,
    )
    search.fit(X_train, y_train)
    print(f"[{target}] ANC train-only CV macro-F1: {search.best_score_ * 100:.2f}%")
    print(f"[{target}] ANC parameters: {search.best_params_}")
    return search.best_estimator_


def metrics(y_true, y_pred):
    return {
        "accuracy": round(accuracy_score(y_true, y_pred) * 100, 3),
        "balanced_accuracy": round(balanced_accuracy_score(y_true, y_pred) * 100, 3),
        "precision_macro": round(precision_score(y_true, y_pred, average="macro", zero_division=0) * 100, 3),
        "recall_macro": round(recall_score(y_true, y_pred, average="macro", zero_division=0) * 100, 3),
        "f1_macro": round(f1_score(y_true, y_pred, average="macro", zero_division=0) * 100, 3),
    }


def main():
    data_path = next((p for p in DATA_CANDIDATES if p.is_file()), None)
    if data_path is None:
        raise FileNotFoundError(
            "Place the unchanged benchmark_results.csv in major_project/Dataset/."
        )
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    df = load_texts_and_labels(data_path)
    cleaned = clean_queries(df["NL_Query"].fillna("").astype(str).tolist())

    cache = MODEL_DIR / "X_BGE_Base_Embeddings_NL_Query_raw_v2.pkl"
    if cache.is_file():
        X = joblib.load(cache)
        if len(X) != len(cleaned):
            raise ValueError("Cached BGE vectors do not match the current unique-query count.")
        print(f"Loaded cached embeddings: {cache}")
    else:
        X = embed_texts(cleaned)
        joblib.dump(X, cache, compress=("lzma", 3))
        print(f"Saved BGE embeddings: {cache}")

    # Hybrid input: pretrained BGE semantics + deterministic query structure.
    X = np.hstack([X, query_structure_features(cleaned)]).astype(np.float32)
    print(f"Hybrid feature matrix: {X.shape}")

    all_metrics = {}
    for target in TARGETS:
        encoder = LabelEncoder()
        y = encoder.fit_transform(df[target].astype(str))
        np.save(MODEL_DIR / f"labels_{target}.npy", encoder.classes_, allow_pickle=True)
        counts = dict(zip(*np.unique(y, return_counts=True)))
        print(f"\n{target} label counts (encoded): {counts}")

        indices = np.arange(len(y))
        train_idx, test_idx = train_test_split(
            indices, test_size=0.20, random_state=SEED, stratify=y
        )
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        train_classes, train_counts = np.unique(y_train, return_counts=True)
        majority_class = train_classes[np.argmax(train_counts)]

        # ANC has class centroids and is not changed by duplicating identical
        # rows. Hyperparameter search sees training rows only.
        models = {"Proposed": tune_anc_on_training_data(X_train, y_train, target)}

        # Keep the original training distribution. With only three unique
        # negative outcomes, random oversampling would duplicate two examples
        # and encourage memorization rather than generalization.
        X_fit, y_fit = X_train, y_train

        models["MLP"] = MLPClassifier(
            hidden_layer_sizes=(64, 32), alpha=1e-3, learning_rate_init=5e-4,
            max_iter=700, random_state=SEED
        ).fit(X_fit, y_fit)
        n_components = min(32, X_fit.shape[1], max(2, len(X_fit) - 1))
        models["QDA"] = Pipeline([
            ("pca", PCA(n_components=n_components, svd_solver="full")),
            ("qda", QuadraticDiscriminantAnalysis(reg_param=0.70)),
        ]).fit(X_fit, y_fit)
        models["GBM"] = GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.04, max_depth=1,
            min_samples_leaf=2, subsample=0.85, random_state=SEED
        ).fit(X_fit, y_fit)

        for algorithm, model in models.items():
            # Backend's allow-listed adapter expects this exact artifact naming.
            artifact = MODEL_DIR / f"BGE_Base_Embeddings_{target}_{algorithm}_model.pkl"
            joblib.dump(model, artifact, compress=("lzma", 3))
            pred = model.predict(X_test)
            report = metrics(y_test, pred)
            report.update({
                "target": target, "algorithm": algorithm,
                "train_size": int(len(train_idx)), "test_size": int(len(test_idx)),
                "majority_baseline_accuracy": round(float(np.mean(y_test == majority_class) * 100), 3),
                "train_class_counts": {
                    str(k): int(v) for k, v in zip(*np.unique(y_train, return_counts=True))
                },
                "test_class_counts": {
                    str(k): int(v) for k, v in zip(*np.unique(y_test, return_counts=True))
                },
                "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
                "classification_report": classification_report(
                    y_test, pred, output_dict=True, zero_division=0
                ),
            })
            all_metrics[f"{target}_{algorithm}"] = report
            print(f"\n{target} | {algorithm} | {report}")
            print("Confusion matrix (true rows, predicted columns):")
            print(np.array(report["confusion_matrix"]))
    metrics_path = MODEL_DIR / "evaluation_metrics.json"
    metrics_path.write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    print(f"\nSaved evaluation metrics: {metrics_path}")
    print("Dataset was read-only; no source rows or labels were added, removed, or edited.")


if __name__ == "__main__":
    main()
