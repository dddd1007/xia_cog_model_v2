"""
xia_cog_model_v2 — Computational cognitive models for Simon task.

Bayesian observer and reinforcement learning models for studying
cognitive control, based on Xia, Guo & Wang (2023, NeuroImage).
"""

__version__ = "2.0.0"

from xia_cog_model_v2.models.base import CogModel, ModelResult
from xia_cog_model_v2.models.registry import get_model, list_models
from xia_cog_model_v2.comparison.bms import bayesian_model_selection, BMSResult
from xia_cog_model_v2.comparison.loo import compare_models
from xia_cog_model_v2.diagnostics.delta_plot import calc_simon_effect

__all__ = [
    "CogModel",
    "ModelResult",
    "get_model",
    "list_models",
    "bayesian_model_selection",
    "BMSResult",
    "compare_models",
    "calc_simon_effect",
]
