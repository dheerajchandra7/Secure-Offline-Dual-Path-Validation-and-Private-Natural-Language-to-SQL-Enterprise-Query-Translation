"""Compatibility import for the shared standalone ANC estimator."""
from __future__ import annotations
import sys
from pathlib import Path

for _base in Path(__file__).resolve().parents:
    if (_base / "major_project" / "model_runtime" / "anc_model.py").is_file():
        _runtime = _base / "major_project"
        break
    if (_base / "model_runtime" / "anc_model.py").is_file():
        _runtime = _base
        break
else:
    raise ModuleNotFoundError("Cannot locate major_project/model_runtime/anc_model.py")

if str(_runtime) not in sys.path:
    sys.path.insert(0, str(_runtime))

from model_runtime.anc_model import AttentionNearestCentroid
__all__ = ["AttentionNearestCentroid"]
