import os
os.environ.setdefault("JWT_SECRET_KEY", "unit-test-secret-key-that-is-long-enough-123456")
os.environ.setdefault("INITIAL_ADMIN_PASSWORD", "unit-test-admin-password")

from app.services.model_registry import CATALOG

def test_catalog_contains_only_notebook_algorithms_and_targets():
    assert len(CATALOG) == 8
    assert {item.target_column for item in CATALOG} == {"Level", "Execution_Success"}
    assert {item.key.rsplit("-", 1)[-1] for item in CATALOG} == {"mlp", "qda", "gbm", "anc"}
    assert all(item.adapter_key == "bge_base_notebook" for item in CATALOG)
    assert sum(item.is_proposed for item in CATALOG) == 2
