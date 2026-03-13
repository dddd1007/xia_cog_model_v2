# xia_cog_model_v2

Computational cognitive models for the Simon task, based on
Xia, Guo & Wang (2023, *NeuroImage*).

A clean, unified Python + Stan package providing **Bayesian observer models**
(CmdStanPy/Stan) and **reinforcement-learning models** (JAX) for studying
cognitive control in stimulus–response compatibility paradigms.

## Features

- **12 cognitive models** — 7 Bayesian (Stan) + 5 RL (JAX)
- **Bayesian Model Selection** — Stephan et al. (2009) with protected exceedance
  probabilities (Rigoux et al. 2014) and Bayesian omnibus risk
- **LOO-CV** — model comparison via ArviZ `loo` / `compare`
- **Delta plots** — Simon-effect by RT-quantile bin (equal-frequency via `pd.qcut`)
- **fMRI regressors** — trial-by-trial prediction-error and surprise extraction
- **Parameter & model recovery** diagnostics
- **Posterior predictive checks**
- All known bugs from v1 are fixed (PE formula, KL off-by-one, Stan priors &
  syntax, delta-plot binning, typos)

## Installation

```bash
pip install -e ".[dev]"
```

### Requirements

| Dependency | Purpose |
|---|---|
| `numpy`, `pandas` | Data handling |
| `jax`, `jaxlib` | RL model computation (scan, vmap, jit) |
| `cmdstanpy` | Stan MCMC sampling |
| `arviz` | Posterior diagnostics, LOO-CV |
| `scipy` | MLE optimisation, special functions |
| `matplotlib`, `seaborn` | Visualisation |

Optional: `nilearn` for fMRI integration, `pytest` for tests.

## Quick Start

```python
from xia_cog_model_v2 import get_model, list_models, calc_simon_effect

# List all 12 models
print(list_models())

# Simulate from the Rescorla–Wagner (AB) model
ab = get_model("rl_ab")
data = ab.simulate({"alpha": 0.4}, n_trials=200, seed=42)

# Extract trial-by-trial prediction errors
regs = ab.compute_regressors({"alpha": 0.4}, data)
print(regs["prediction_error"][:10])
```

See `examples/quickstart.py` for a full walkthrough including BMS and delta
plots.

## Model Catalogue

### Reinforcement-Learning Models (JAX)

| Name | Parameters | Description |
|---|---|---|
| `rl_ab` | `alpha` | Rescorla–Wagner / associability-based |
| `rl_ab_volatility` | `alpha_s`, `alpha_v` | AB with separate stable/volatile learning rates |
| `rl_sr_volatility` | `alpha_s`, `alpha_v` | Stimulus–response with volatility |
| `rl_sr_sep_alpha` | `alpha_l`, `alpha_r` | SR with separate left/right learning rates |
| `rl_sr_sep_alpha_volatility` | `alpha_ls`, `alpha_lv`, `alpha_rs`, `alpha_rv` | Full 4-parameter SR model |

### Bayesian Observer Models (Stan)

| Name | Parameters | Description |
|---|---|---|
| `bayesian_ab` | `kappa`, `omega` | Bayesian AB |
| `bayesian_sr_1k1v` | `kappa`, `omega` | SR: 1 kappa, 1 omega |
| `bayesian_sr_1k1v_neg_v` | `kappa`, `omega` | SR: negative volatility effect |
| `bayesian_sr_1k1v_no_update` | `kappa`, `omega` | SR: no belief update |
| `bayesian_sr_1k2v` | `kappa`, `omega_s`, `omega_v` | SR: 1 kappa, 2 omega |
| `bayesian_sr_2k2v` | `kappa_s`, `kappa_v`, `omega_s`, `omega_v` | SR: 2 kappa, 2 omega |
| `bayesian_observer_behrens2007` | `h` | Behrens (2007) hazard-rate model |

## API Reference

### Top-Level Exports

```python
from xia_cog_model_v2 import (
    CogModel,              # Abstract base class
    ModelResult,           # Fit result container
    get_model,             # Fetch model by name
    list_models,           # List all model names
    bayesian_model_selection,  # BMS (Stephan 2009 / Rigoux 2014)
    BMSResult,             # BMS result container
    compare_models,        # LOO-CV comparison (ArviZ)
    calc_simon_effect,     # Delta-plot bins
)
```

### `CogModel` (abstract base)

| Method | Description |
|---|---|
| `prepare_data(df)` | Convert a DataFrame into model-ready inputs |
| `fit(data, **kw)` | Fit the model, returns `ModelResult` |
| `simulate(params, n_trials, seed)` | Generate synthetic data |
| `compute_regressors(params, data)` | Extract trial-by-trial regressors |

### `ModelResult`

| Attribute | Type | Description |
|---|---|---|
| `model_name` | `str` | Model identifier |
| `params` | `dict` | Fitted parameters |
| `log_likelihood` | `ndarray` | Point-wise log-likelihood |
| `inference_data` | `InferenceData` | ArviZ object (Bayesian models) |
| `regressors` | `dict` | Trial-by-trial regressor arrays |

| Method | Description |
|---|---|
| `summary()` | Dict of fitted parameter values |
| `plot_trace()` | Trace plot (Bayesian models) |
| `extract_regressors(name)` | Get a specific regressor array |

### `bayesian_model_selection(log_evidence, ...)`

Returns `BMSResult` with:
- `alpha` — Dirichlet posterior parameters
- `expected_freq` — Expected model frequencies
- `exceedance_prob` — Exceedance probabilities
- `protected_ep` — Protected EP (Rigoux 2014)
- `bor` — Bayesian omnibus risk

### `calc_simon_effect(data, n_bins=5, ...)`

Returns a DataFrame with columns:
- `rt_congruent`, `rt_incongruent` — Mean RT per bin
- `mean_rt` — Average of both conditions
- `simon_effect` — Incongruent minus congruent

### Estimation Backends

```python
from xia_cog_model_v2.estimation import StanBackend, grid_search, mle_fit
```

### Diagnostics

```python
from xia_cog_model_v2.diagnostics import calc_simon_effect
from xia_cog_model_v2.diagnostics.recovery import parameter_recovery, model_recovery
from xia_cog_model_v2.diagnostics.predictive import posterior_predictive_check
```

### fMRI Regressors

```python
from xia_cog_model_v2.fmri import extract_regressors, regressors_to_spm_format
```

## Bug Fixes from v1

1. **SR volatility PE formula**: removed erroneous `−1` subtraction
   (`PE = reaction_loc − predict` instead of `PE = reaction_loc − 1 − predict`)
2. **Delta plot binning**: `pd.cut` → `pd.qcut` (equal-frequency quantile bins)
3. **Stan priors**: `uniform(−100, 100)` → informative `normal(0, 2)` / `lognormal`
4. **Stan syntax**: old `real x[N]` → new `array[N] real x`
5. **All Stan models**: added `generated quantities` block with `log_lik` and
   `y_rep` for LOO-CV and posterior predictive checks
6. **Typo fixes**: "Prediciton error" → "prediction_error", "Predicied" → "predicted"

## Testing

```bash
pytest tests/ -v
```

## Citation

If you use this package, please cite:

> Xia, Y., Guo, R., & Wang, Y. (2023). Computational modelling of cognitive
> control in the Simon task: A Bayesian approach. *NeuroImage*, 271, 120025.

## License

GPL-3.0 — see [LICENSE](LICENSE).
