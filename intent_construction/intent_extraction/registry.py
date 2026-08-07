"""
Dataset registry for function + argument extraction.
Maps dataset names to their extractor and verifier classes.
"""

from typing import Dict, Type, Tuple, Any
from intent_construction.intent_extraction.core.base_extractor import BaseExtractor
from intent_construction.intent_extraction.core.base_verifier import BaseVerifier


# Registry of dataset implementations
# Format: dataset_name -> (ExtractorClass, VerifierClass)
_REGISTRY: Dict[str, Tuple[Type[BaseExtractor], Type[BaseVerifier]]] = {}


def register_dataset(
    name: str, 
    extractor_cls: Type[BaseExtractor], 
    verifier_cls: Type[BaseVerifier]
) -> None:
    """
    Register a dataset implementation.
    
    Args:
        name: Dataset name (currently only ``swe_bench_verified``)
        extractor_cls: Extractor class for this dataset
        verifier_cls: Verifier class for this dataset
    """
    _REGISTRY[name] = (extractor_cls, verifier_cls)


def get_extractor(name: str, **kwargs) -> BaseExtractor:
    """
    Get an extractor instance for the specified dataset.
    
    Args:
        name: Dataset name
        **kwargs: Arguments to pass to the extractor constructor
        
    Returns:
        Extractor instance
    """
    if name not in _REGISTRY:
        raise ValueError(
            f"Unknown dataset: {name}. Available datasets: {list(_REGISTRY.keys())}"
        )
    extractor_cls, _ = _REGISTRY[name]
    return extractor_cls(**kwargs)


def get_verifier(name: str, **kwargs) -> BaseVerifier:
    """
    Get a verifier instance for the specified dataset.
    
    Args:
        name: Dataset name
        **kwargs: Arguments to pass to the verifier constructor
        
    Returns:
        Verifier instance
    """
    if name not in _REGISTRY:
        raise ValueError(
            f"Unknown dataset: {name}. Available datasets: {list(_REGISTRY.keys())}"
        )
    _, verifier_cls = _REGISTRY[name]
    return verifier_cls(**kwargs)


def list_datasets() -> list:
    """Return list of available dataset names."""
    return list(_REGISTRY.keys())


# Auto-register available datasets
def _auto_register():
    """Register the sole dataset retained on this focused experiment branch."""
    from intent_construction.intent_extraction.dataset_impl.swe_bench_verified import SWEBenchVerifiedExtractor, SWEBenchVerifiedVerifier
    register_dataset("swe_bench_verified", SWEBenchVerifiedExtractor, SWEBenchVerifiedVerifier)


_auto_register()
