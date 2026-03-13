"""Model registry for discovering and instantiating available models."""

from typing import Dict, List, Optional, Type

from xia_cog_model_v2.models.base import CogModel

_REGISTRY: Dict[str, Type[CogModel]] = {}


def _register(cls: Type[CogModel]) -> Type[CogModel]:
    """Register a model class."""
    _REGISTRY[cls.name] = cls
    return cls


def _populate_registry() -> None:
    """Lazily populate the registry on first access."""
    if _REGISTRY:
        return

    from xia_cog_model_v2.models.bayesian import (
        BayesianAB,
        BayesianSR1K1V,
        BayesianSR1K1VNegV,
        BayesianSR1K1VNoUpdate,
        BayesianSR1K2V,
        BayesianSR2K2V,
        BayesianObserverBehrens2007,
    )
    from xia_cog_model_v2.models.rl import (
        ABModel,
        ABVolatilityModel,
        SRVolatilityModel,
        SRSepAlphaModel,
        SRSepAlphaVolatilityModel,
    )

    for cls in [
        BayesianAB,
        BayesianSR1K1V,
        BayesianSR1K1VNegV,
        BayesianSR1K1VNoUpdate,
        BayesianSR1K2V,
        BayesianSR2K2V,
        BayesianObserverBehrens2007,
        ABModel,
        ABVolatilityModel,
        SRVolatilityModel,
        SRSepAlphaModel,
        SRSepAlphaVolatilityModel,
    ]:
        _REGISTRY[cls.name] = cls


def get_model(name: str) -> CogModel:
    """Get an instantiated model by name.

    Parameters
    ----------
    name : str
        Model name (e.g. ``"rl_ab"``, ``"bayesian_sr_1k1v"``).

    Returns
    -------
    CogModel
        An instance of the requested model.

    Raises
    ------
    KeyError
        If the model name is not found in the registry.
    """
    _populate_registry()
    if name not in _REGISTRY:
        available = list(_REGISTRY.keys())
        raise KeyError(f"Model '{name}' not found. Available: {available}")
    return _REGISTRY[name]()


def list_models() -> List[str]:
    """List all available model names.

    Returns
    -------
    list of str
    """
    _populate_registry()
    return sorted(_REGISTRY.keys())
