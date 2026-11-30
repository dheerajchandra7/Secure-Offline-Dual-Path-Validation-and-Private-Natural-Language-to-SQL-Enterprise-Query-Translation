"""Inference adapter matching BGE_Base_ANC_Train_Test_Only.ipynb."""
from __future__ import annotations
import re
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence
import numpy as np
from app.services.model_registry import InvalidPredictionInput, ModelInferenceError, ModelSpec

# Load the shared estimator used by the local notebook and training script.
_RUNTIME_DIR = None
for _base in Path(__file__).resolve().parents:
    if (_base / "major_project" / "model_runtime" / "anc_model.py").is_file():
        _RUNTIME_DIR = _base / "major_project"
        break
    if (_base / "model_runtime" / "anc_model.py").is_file():
        _RUNTIME_DIR = _base
        break
if _RUNTIME_DIR is None:
    raise RuntimeError("Cannot locate major_project/model_runtime/anc_model.py")
if str(_RUNTIME_DIR) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(_RUNTIME_DIR))
from model_runtime.anc_model import AttentionNearestCentroid  # noqa: F401

_LOCK = threading.RLock()
MODEL_NAME = "BAAI/bge-base-en-v1.5"

@lru_cache(maxsize=1)
def _load_encoder():
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        encoder = AutoModel.from_pretrained(MODEL_NAME)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        encoder.to(device)
        encoder.eval()
        return tokenizer, encoder, device, torch
    except Exception as exc:
        raise ModelInferenceError("Could not load BAAI/bge-base-en-v1.5. Verify network access and backend ML dependencies.") from exc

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


def _clean_queries(records: Sequence[Mapping[str, Any]]) -> list[str]:
    if not records:
        raise InvalidPredictionInput("At least one record is required.")
    values = []
    for i, row in enumerate(records):
        if not isinstance(row, Mapping) or "NL_Query" not in row:
            raise InvalidPredictionInput(f"Record {i} must contain NL_Query.")
        value = row["NL_Query"]
        if not isinstance(value, str) or not value.strip():
            raise InvalidPredictionInput(f"Record {i}: NL_Query must be a non-empty string.")
        if len(value) > 50000:
            raise InvalidPredictionInput(f"Record {i}: NL_Query is too long.")
        # Keep natural wording intact; stopword removal can delete negation
        # and quantifiers that are important to SQL intent.
        values.append(re.sub(r"\s+", " ", value).strip())
    return values


def _query_structure_features(texts: list[str]) -> np.ndarray:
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

def _embed(texts: list[str]) -> np.ndarray:
    tokenizer, encoder, device, torch = _load_encoder()
    batches = []
    try:
        with torch.inference_mode():
            for start in range(0, len(texts), 32):
                encoded = tokenizer(texts[start:start+32], padding=True, truncation=True,
                                    max_length=512, return_tensors="pt")
                encoded = {k: v.to(device) for k, v in encoded.items()}
                output = encoder(**encoded)
                vectors = output.last_hidden_state[:, 0]
                vectors = torch.nn.functional.normalize(vectors, p=2, dim=1)
                batches.append(vectors.cpu().numpy())
        if not batches:
            raise ValueError("No queries to embed")
        return np.vstack(batches)
    except Exception as exc:
        raise ModelInferenceError("BGE-Base embedding extraction failed.") from exc

@lru_cache(maxsize=16)
def _load_classifier(model_path: str, labels_path: str):
    try:
        import joblib
        classifier = joblib.load(model_path)
        labels = np.load(labels_path, allow_pickle=True)
        if not hasattr(classifier, "predict"):
            raise ValueError("Classifier does not expose predict().")
        return classifier, labels
    except Exception as exc:
        raise ModelInferenceError("Could not load the trained BGE-Base classifier and label mapping.") from exc

class BGEBaseNotebookAdapter:
    def predict(self, records: Sequence[Mapping[str, Any]], *, artifact_root: Path,
                model: ModelSpec) -> list[dict[str, Any]]:
        match = re.search(r"_([^_]+)_model\.pkl$", model.artifact_path)
        if not match:
            raise ModelInferenceError("Invalid notebook model artifact name.")
        algorithm = match.group(1)
        labels_path = artifact_root / "major_project/modelbert" / f"labels_{model.target_column}.npy"
        model_path = artifact_root / model.artifact_path
        classifier, labels = _load_classifier(str(model_path), str(labels_path))
        queries = _clean_queries(records)
        features = np.hstack([_embed(queries), _query_structure_features(queries)]).astype(np.float32)
        try:
            with _LOCK:
                predicted = np.asarray(classifier.predict(features))
                probabilities = None
                if hasattr(classifier, "predict_proba"):
                    probabilities = np.asarray(classifier.predict_proba(features), dtype=float)
            results = []
            classes = getattr(classifier, "classes_", np.arange(len(labels)))
            for i, encoded in enumerate(predicted):
                index = int(encoded)
                if index < 0 or index >= len(labels):
                    raise ValueError("Predicted class index is outside the saved label mapping.")
                probs = probabilities[i] if probabilities is not None else None
                results.append({
                    "record_index": i,
                    "predicted_label": str(labels[index]),
                    "confidence": float(np.max(probs)) if probs is not None else None,
                    "class_probabilities": {
                        str(labels[int(cls)]): float(prob)
                        for cls, prob in zip(classes, probs)
                        if 0 <= int(cls) < len(labels)
                    } if probs is not None else {},
                    "target_column": model.target_column,
                    "prediction_stage": "NL_Query_only",
                })
            return results
        except ModelInferenceError:
            raise
        except Exception as exc:
            raise ModelInferenceError(f"{algorithm} prediction failed. Retrain artifacts with major_project/train_bge_anc.py and verify the backend feature pipeline version.") from exc
