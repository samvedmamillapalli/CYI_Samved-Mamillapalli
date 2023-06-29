from importlib import import_module


_LAZY_IMPORTS = {
    "run_full_pipeline": ("src.ingestion", "run_full_pipeline"),
    "run_preprocessing": ("src.preprocessing", "run_preprocessing"),
    "OLSYieldModel": ("src.models", "OLSYieldModel"),
    "RidgeYieldModel": ("src.models", "RidgeYieldModel"),
    "SVRYieldModel": ("src.models", "SVRYieldModel"),
    "RandomForestYieldModel": ("src.models", "RandomForestYieldModel"),
    "GradientBoostingYieldModel": ("src.models", "GradientBoostingYieldModel"),
    "XGBoostYieldModel": ("src.models", "XGBoostYieldModel"),
    "SimilaritySearcher": ("src.nlp", "SimilaritySearcher"),
    "build_index": ("src.nlp", "build_index"),
    "init_db": ("src.integration", "init_db"),
    "centralize_all": ("src.integration", "centralize_all"),
}


def __getattr__(name: str):
    if name not in _LAZY_IMPORTS:
        raise AttributeError(f"module 'src' has no attribute '{name}'")
    module_name, symbol_name = _LAZY_IMPORTS[name]
    module = import_module(module_name)
    return getattr(module, symbol_name)

__all__ = [
    "run_full_pipeline",
    "run_preprocessing",
    "OLSYieldModel",
    "RidgeYieldModel",
    "SVRYieldModel",
    "RandomForestYieldModel",
    "GradientBoostingYieldModel",
    "XGBoostYieldModel",
    "SimilaritySearcher",
    "build_index",
    "init_db",
    "centralize_all",
]
