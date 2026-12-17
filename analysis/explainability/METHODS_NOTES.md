# Explainability methods: implementation and reporting notes

## Observation integrity

The model input is the flattened Gymnasium Dict observation after the
checkpoint-matched VecNormalize transform. `FreeBatteryEnv` constructs the
Dict space with `soc` first and then inserts configured `state_vars` in order;
`FlattenObservation` follows that space order. The source CSV column order is
not the policy feature order. Validate the ordered list and dimension against
the instantiated evaluation environment before labelling Q1 results.

For the classifier-augmented condition, include `spike_probability` and
`crash_probability`. Do not include realised `spike` or `crash` labels as
policy inputs.

## Q1 estimand

For each feature, permute its values across a fixed evaluation sample and
measure the change in the selected model output. This is global permutation
sensitivity, not SHAP, a causal effect, or a decomposition of reward.
Correlated features can produce off-manifold combinations. DQN, PPO and SAC
outputs have different scales and are reported separately.

## Q2 accounting

The environment reward identity is `reward = grid_cash_flow - degradation_cost`.
Where the recorder obtains a degradation-cost series aligned one-to-one with
the reward series, it reconstructs `grid_cash_flow = reward + degradation_cost`.
It does not fabricate missing tracking values. Calendar summaries require
timestamps supplied in the same chronological alignment as the episode.

## Q3 estimand

Q3 compares the same frozen policy under original TFT inputs and a controlled
replacement of TFT quantiles by realised prices. The forecast start offset
must be explicitly verified from feature construction and supplied to the
counterfactual helper. It is not inferred from column names. The experiment
does not optimise actions under perfect foresight and is not an oracle upper
bound.

## Evaluation unit

Recording and paired counterfactual helpers require a single-environment
SB3 VecEnv. Q3 requires a fresh environment instance for each paired rollout
and identical frozen normalisation statistics.
