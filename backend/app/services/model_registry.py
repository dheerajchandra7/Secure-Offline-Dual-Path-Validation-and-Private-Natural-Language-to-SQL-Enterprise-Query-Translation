"""Allow-listed BGE-Base + ANC notebook model catalog."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence
from app.core.config import settings

@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    family: str
    target_column: str
    description: str
    artifact_path: str
    required_files: tuple[str, ...]
    adapter_key: str
    is_proposed: bool = False

class InferenceAdapter(Protocol):
    def predict(self, records: Sequence[Mapping[str, Any]], *, artifact_root: Path, model: ModelSpec) -> list[dict[str, Any]]: ...

class ModelNotFound(LookupError): pass
class ModelUnavailable(RuntimeError): pass
class InvalidPredictionInput(ValueError): pass
class ModelInferenceError(RuntimeError): pass

_ADAPTERS: dict[str, InferenceAdapter] = {}

def register_adapter(adapter_key: str, adapter: InferenceAdapter) -> None:
    if not adapter_key or adapter_key in _ADAPTERS:
        raise ValueError(f"Invalid or duplicate model adapter: {adapter_key!r}")
    _ADAPTERS[adapter_key] = adapter

def _build_catalog() -> tuple[ModelSpec, ...]:
    specs = []
    algorithms = {
        "mlp": ("MLP", "Multi-layer perceptron baseline", False),
        "qda": ("QDA", "Quadratic discriminant analysis baseline", False),
        "gbm": ("GBM", "Gradient boosting baseline", False),
        "anc": ("Proposed", "Proposed Attention Nearest Centroid classifier", True),
    }
    for target in ("Level", "Execution_Success"):
        for key, (algorithm, description, proposed) in algorithms.items():
            artifact = f"major_project/modelbert/BGE_Base_Embeddings_{target}_{algorithm}_model.pkl"
            specs.append(ModelSpec(
                key=f"bge-{target.lower()}-{key}",
                display_name=f"{'BGE-ANC' if proposed else 'BGE-Base'} · {algorithm} · {target}",
                family="bge_base_classifier",
                target_column=target,
                description=f"BGE-Base normalized CLS embeddings plus query-structure features with {description}.",
                artifact_path=artifact,
                required_files=(artifact, f"major_project/modelbert/labels_{target}.npy"),
                adapter_key="bge_base_notebook",
                is_proposed=proposed,
            ))
    return tuple(specs)

CATALOG = _build_catalog()

def _artifact_root() -> Path:
    return settings.model_artifact_root.expanduser().resolve()

def resolve_artifact_path(relative_path: str) -> Path:
    root = _artifact_root()
    candidate = (root / relative_path).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError("Model artifact path escapes the configured artifact root")
    return candidate

def _availability(spec: ModelSpec) -> tuple[bool, str | None]:
    missing = [p for p in spec.required_files if not resolve_artifact_path(p).is_file()]
    if missing:
        return False, "Run python major_project/train_bge_anc.py from the repository root. Missing: " + ", ".join(missing)
    if spec.adapter_key not in _ADAPTERS:
        return False, f"No trusted inference adapter is registered for '{spec.adapter_key}'."
    return True, None

def get_model_catalog() -> list[dict[str, Any]]:
    result = []
    for spec in CATALOG:
        available, reason = _availability(spec)
        result.append({
            "key": spec.key, "display_name": spec.display_name, "family": spec.family,
            "target_column": spec.target_column, "description": spec.description,
            "is_proposed": spec.is_proposed, "is_available": available,
            "unavailable_reason": reason,
        })
    return result

def get_model_spec(model_key: str) -> ModelSpec:
    for spec in CATALOG:
        if spec.key == model_key:
            return spec
    raise ModelNotFound(model_key)

def run_prediction(model_key: str, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    spec = get_model_spec(model_key)
    available, reason = _availability(spec)
    if not available:
        raise ModelUnavailable(reason or "Model is not ready for inference.")
    return _ADAPTERS[spec.adapter_key].predict(records, artifact_root=_artifact_root(), model=spec)
