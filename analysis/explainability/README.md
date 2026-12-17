# Explainability framework for battery-dispatch reinforcement learning

## Scope

This package implements three complementary analyses for the project's DQN,
PPO and SAC battery-dispatch agents:

- **Q1 — Policy sensitivity:** global permutation sensitivity of algorithm-specific
  policy outputs and value estimates.
- **Q2 — Temporal economics:** step-level and aggregated reward, grid cash-flow,
  degradation-cost and battery-operation diagnostics.
- **Q3 — Forecast-input counterfactual:** paired fixed-policy evaluation after
  replacing TFT forecast inputs with realised prices.

These methods are distinct estimands. Q1 is not a causal attribution; Q3 is
not an oracle optimiser or an upper bound on achievable profit.

## Observation schema and feature order

The project uses `FreeBatteryEnv` observations with `soc` and configured
`state_vars`. The classifier-augmented state contains 20 base variables,
96 TFT forecast variables and two classifier probabilities, plus SOC:
21 baseline, 117 TFT, and 119 TFT-plus-classifier dimensions.

The classifier policy inputs are `spike_probability` and
`crash_probability`. The realised target labels `spike` and `crash` are
supervision labels and must not be included in the policy observation.

**Flattening order matters.** `make_env()` applies Gymnasium
`FlattenObservation` before SB3 `VecNormalize`. `FreeBatteryEnv` first creates
the Dict observation space with `soc`, then inserts each configured
`state_vars` entry in sequence. `FlattenObservation` follows that Dict-space
order. `feature_names_from_state_vars()` therefore returns `soc` followed by
the exact configured `state_vars` order. Confirm this against the instantiated
evaluation environment and checkpoint dimension before interpreting results.

## Normalisation and checkpoint pairing

The policy is trained on flattened, observation-normalised inputs. Build the
same evaluation environment, load the VecNormalize statistics paired with the
exact model checkpoint, and set `training=False` and `norm_reward=False`.
Do not feed raw CSV rows directly to the policy and do not normalise an already
normalised observation twice. Pair best checkpoint with its matching best
normalisation file, and final checkpoint with its matching final file.

## Q1 — Policy sensitivity

The implementation uses independent feature permutation. It reports changes
in DQN Q-values/greedy actions, PPO deterministic actions/distribution/value
outputs, and SAC actor/twin-critic outputs. The numerical scales differ across
algorithms and should not be pooled as a common score. Correlated variables
may be placed into implausible combinations by independent permutation.

## Q2 — Temporal economics

`record_vec_episode()` records the post-VecNormalize policy inputs, policy
actions and realised rewards. It retrieves the episode tracking payload and
aligns SOC, energy flow and degradation-cost series only when their lengths
match the recorded episode. Grid cash flow is reconstructed as reward plus
degradation cost, consistent with the environment reward identity. Supply
timestamps and pool prices explicitly if calendar and price-conditioned
summaries are required.

## Q3 — Forecast counterfactual

The Q3 helper requires an explicit `forecast_start_offset`:
- `0`: `TFT_*_h00` is aligned to the realised price at decision step `t`.
- `1`: `TFT_*_h00` is aligned to the realised price at `t+1`.

Establish this from the TFT feature-generation code before running Q3.
The helper replaces p10/p50/p90 with the same realised-price horizon and sets
uncertainty to zero; classifier probabilities and other inputs are retained.
The comparison uses a frozen policy and identical market/environment paths.
Each rollout must use a fresh, identically configured VecEnv and the same
frozen VecNormalize statistics.

## Dataset audit

`audit_classifier_splits()` checks that the configured policy features are
present in training, validation and test data and prevents `spike`/`crash`
target labels from entering the policy feature list. CSV column order is not
used as policy feature order; select columns by the explicit environment
configuration.

## Example

```python
from analysis.explainability import (
    feature_names_from_state_vars, record_vec_episode,
    PPOPolicyExplainer, TemporalPnLAnalyzer,
)

features = feature_names_from_state_vars(GERMAN_TFT_CLASSIFIER_STATE_VARS)
# Load model and its paired VecNormalize checkpoint into eval_vec_env.
recording, episode_info, summary = record_vec_episode(
    model, eval_vec_env, "outputs/xrl/ppo/run_0",
    feature_names=features, pool_prices=episode_prices,
    timestamps=episode_timestamps,
)
obs = recording[[f"obs::{name}" for name in features]].to_numpy()
q1 = PPOPolicyExplainer(model, features).explain(obs)
q1.to_csv("outputs/xrl/ppo/run_0/q1_policy_sensitivity.csv", index=False)
q2 = TemporalPnLAnalyzer(recording).save("outputs/xrl/ppo/run_0/q2")
```

## Reproducibility

Record algorithm, checkpoint, seed/run, observation condition, ordered feature
names, VecNormalize file, split/date range, deterministic setting, Q1 sample
size/random seed and (for Q3) forecast offset. Use validation for model
selection; reserve H2 test data for final out-of-sample analysis after the
analysis design is frozen.

## Dependencies

NumPy, pandas, PyTorch and Stable-Baselines3. SHAP is not required.


## Automated tests

The reusable audit implementation is `dataset_audit.py`. Its unit tests are
kept separately under `tests/test_dataset_audit.py`. From the repository root,
run:

```bash
pytest -q analysis/explainability/tests/test_dataset_audit.py
```

The tests use temporary CSV fixtures and do not require access to the full
research datasets or trained checkpoints.
