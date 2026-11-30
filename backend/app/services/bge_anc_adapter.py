"""Inference adapter matching BGE_Base_ANC_Train_Test_Only.ipynb."""
from __future__ import annotations
import re
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence
import numpy as np
from app.services.model_registry import InvalidPredictionInput, ModelInferenceError, ModelSpec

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
        values.append(value)
    try:
        from nltk.tokenize import word_tokenize
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer
        stop = set(stopwords.words("english"))
        lemma = WordNetLemmatizer()
        return [" ".join(lemma.lemmatize(t) for t in word_tokenize(v.lower())
                         if t.isalnum() and t not in stop) for v in values]
    except LookupError as exc:
        raise ModelInferenceError("Install NLTK punkt, punkt_tab, stopwords and wordnet resources before inference.") from exc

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
        raise ModelInferenceError("Could not load the notebook-generated classifier and label mapping.") from exc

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
        features = _embed(queries)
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
            raise ModelInferenceError(f"{algorithm} prediction failed. Check that notebook artifacts match the BGE-Base pipeline.") from exc
