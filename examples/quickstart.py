"""Quick-start example for xia_cog_model_v2.

Demonstrates:
  1. Listing available models
  2. Running an RL model on synthetic data
  3. Computing delta-plot bins
  4. Bayesian Model Selection (BMS)
"""

import numpy as np
import pandas as pd

from xia_cog_model_v2 import (
    bayesian_model_selection,
    calc_simon_effect,
    get_model,
    list_models,
)

# ── 1. Explore the model catalogue ──────────────────────────────────
print("Available models:")
for name in list_models():
    print(f"  - {name}")

# ── 2. Simulate from the basic AB (Rescorla–Wagner) model ──────────
ab = get_model("rl_ab")
sim_data = ab.simulate({"alpha": 0.4}, n_trials=200, seed=42)
print(f"\nSimulated {len(sim_data)} trials with AB model (alpha=0.4)")
print(sim_data.head())

# ── 3. Compute regressors (prediction error, predictions) ──────────
regressors = ab.compute_regressors({"alpha": 0.4}, sim_data)
print(f"\nRegressor keys: {list(regressors.keys())}")
print(f"Mean |PE|: {np.mean(np.abs(regressors['prediction_error'])):.4f}")

# ── 4. Delta plot (Simon effect by RT quantile bin) ─────────────────
# Create synthetic Simon-task data
rng = np.random.default_rng(42)
n = 500
condition = rng.integers(0, 2, size=n)  # 0=incongruent, 1=congruent
rt = np.where(
    condition == 0,
    rng.normal(0.50, 0.10, size=n),
    rng.normal(0.42, 0.10, size=n),
)
rt = np.clip(rt, 0.1, 1.5)
simon_df = pd.DataFrame({"rt": rt, "stim_consistency": condition})

bins = calc_simon_effect(simon_df, n_bins=5)
print("\nDelta-plot bins (Simon effect by RT quantile):")
print(bins.to_string(index=False))

# ── 5. Bayesian Model Selection (BMS) ──────────────────────────────
# Simulate log-evidence for 3 models × 20 subjects
rng2 = np.random.default_rng(99)
log_evidence = rng2.normal(0, 1, size=(20, 3))
log_evidence[:, 0] += 5.0  # model 0 is the best

bms = bayesian_model_selection(log_evidence, seed=99)
print("\nBMS results:")
print(f"  Expected frequency:       {bms.expected_freq}")
print(f"  Exceedance probability:   {bms.exceedance_prob}")
print(f"  Protected EP:             {bms.protected_ep}")
print(f"  Bayesian omnibus risk:    {bms.bor:.4f}")
