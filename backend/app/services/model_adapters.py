"""Register only the BGE-Base notebook inference adapter."""
from app.services.model_registry import register_adapter
from app.services.bge_anc_adapter import BGEBaseNotebookAdapter

def register_builtin_adapters() -> None:
    register_adapter("bge_base_notebook", BGEBaseNotebookAdapter())
