# Explainable Reinforcement Learning for Economic Battery Dispatch Optimisation

**Project:** German electricity-market battery dispatch using deep
reinforcement learning, Temporal Fusion Transformer (TFT) forecasts,
market-event classification, optimisation benchmarks and post-hoc
explainability.

> **Reproducibility note:** This README documents the overall code implementation, major findings, and the terminal prompts to reproduce the results for future.

------------------------------------------------------------------------

## 1. Study overview

The study investigates whether adding price-forecast information and
market-event risk estimates to reinforcement-learning (RL) observations
improves the economic dispatch of a battery in the German electricity
market.

The central research question is:

> To what extent can explainable deep reinforcement learning, augmented
> with electricity-price forecasts and market-event information, improve
> battery dispatch optimisation relative to conventional optimisation
> benchmarks?

The study compares three RL algorithms:

-   **DQN** --- discrete-action deep Q-learning.
-   **PPO** --- continuous-action proximal policy optimisation.
-   **SAC** --- continuous-action soft actor-critic.

Each algorithm is evaluated under three information conditions:

  ------------------------------------------------------------------------
  Experiment            Observation content                      Dimension
  --------------------- --------------------- ----------------------------
  Baseline              Market and temporal                             21
                        variables + battery   
                        state of charge (SOC) 

  TFT-enhanced          Baseline + 96 TFT                              117
                        forecast features     

  TFT + classifier      TFT-enhanced + spike                           119
                        and crash             
                        probabilities         
  ------------------------------------------------------------------------

The comparison is intended to isolate the contribution of additional
information. Algorithm, action-space and training-configuration
differences should nevertheless be considered when interpreting
cross-model results.

The trained policies are compared with: - A **perfect-foresight
oracle**, which has access to realised future prices and therefore
represents an upper-bound reference, not a deployable forecasting
policy. - A **cross-entropy method (CEM)** optimisation benchmark. CEM
is an optimisation reference and should not be described as a learned RL
policy. The recorded CEM results currently cover validation only.

Explainability analyses investigate: 1. Which observations influence
policy actions? 2. How do hourly actions and rewards contribute to
episode-level economic outcomes? 3. For selected decisions, how much of
the policy behaviour is attributable to forecast error versus the
policy's response to the information it received?

------------------------------------------------------------------------

## 2. Repository map

The following map describes the modules and folders identified in the shared project
files. Use the actual checkout as the source of truth for filenames and
any additional folders.

``` text
repository-root/
│
├── main/
│   ├── run_dqn*.py                 # DQN experiment entry points
│   ├── run_ppo*.py                 # PPO experiment entry points
│   └── run_sac*.py                 # SAC experiment entry points
│
├── envs/
│   ├── env_params.py               # State definitions, battery settings, data splits
│   ├── environments.py             # FreeBatteryEnv / battery dispatch environment
│   └── base_envs.py                 # Shared environment components
│
├── train/
│   ├── train.py                    # Shared training, validation and checkpoint logic
│   └── cli.py                      # Training / evaluation command-line helpers
│
├── utils/
│   ├── make_env.py                 # Environment and vectorisation wrappers
│   ├── callbacks.py                # Training callbacks
│   ├── scheduler.py                # Learning-rate / schedule utilities
│   └── net_design.py               # Policy network definitions
│
├── analysis/
│   ├── run_xrl.py                  # Batch XRL runner
│   └── explainability.py           # Policy explainers and economic analyses
│
├── data/
│   ├── German data/
│   └── rl_classifier_augmented/
│       ├── rl_train_classifier_augmented.csv
│       ├── rl_validation_2025H1_classifier_augmented.csv
│       └── rl_test_2025H2_classifier_augmented.csv
│
├── log/
│   ├── de_bat_dqn*/
│   ├── de_bat_ppo*/
│   ├── de_bat_sac*/
│   └── ...                         # Per-experiment, per-run checkpoints and logs
│
└── outputs/                        # Analysis exports (if configured)
```

The exact folder names for all DQN and PPO variants should be checked
against the current checkout. The following SAC experiment directories
were specifically identified:

``` text
log/de_bat_sac/sac/run/sac_baseline_5runs_20ep/run_0..4/
log/de_bat_sac_tft/sac/run/sac_tft_5runs_20ep/run_0..4/
log/de_bat_sac_tft/sac/run/sac-119D/run_0..3/
```

A typical completed RL run directory contains some or all of:

``` text
best_model.zip
model_final.zip
vecnormalize_best.pkl
vecnormalize_final.pkl
run_metadata.json
progress.csv
validation_output.json
```

**Keep each model checkpoint paired with its matching `VecNormalize`
file.** The best-validation checkpoint must be loaded with
`vecnormalize_best.pkl`; the final checkpoint must be loaded with
`vecnormalize_final.pkl`. Mixing these pairs changes the
observation/reward normalisation used by the policy.

------------------------------------------------------------------------

## 3. Environment and battery configuration

The main environment is `FreeBatteryEnv`, configured for hourly German
electricity-market data.

The shared German battery configuration identified in `env_params.py`
is:

  Parameter                                      Value
  ------------------------- --------------------------
  Battery energy capacity                       10 MWh
  Minimum SOC                                      10%
  Maximum SOC                                      90%
  Maximum charge rate                             5 MW
  Maximum discharge rate                          5 MW
  Charge efficiency                                92%
  Discharge efficiency                             92%
  Self-discharge                                     0
  Initial SOC strategy                            Half
  Degradation model           Depth-of-discharge (DOD)

The degradation configuration includes battery CAPEX of 250,000 EUR/MWh,
`k_p = 1.14`, `N_fail_100 = 3,000`, no calendar-age term, and a 15-year
battery-life setting. Confirm the units and implementation against the
current battery model before reusing these values in a publication.

The baseline observation uses 20 market and temporal variables, with SOC
appended by the environment. The market state includes lagged day-ahead
prices, intraday information, price spread, renewable generation/load
variables and cyclical time encodings. `pool_price` is deliberately
excluded from the agent observation and retained for reward calculation.

### Observation construction

-   **21-D baseline:** 20 market/temporal features + SOC.
-   **117-D TFT:** baseline + 96 TFT features + SOC.
-   **119-D TFT + classifier:** TFT observation + `spike_probability` +
    `crash_probability`.

The 96 TFT features consist of four 24-hour vectors: - `TFT_p10_h00` ...
`TFT_p10_h23` - `TFT_p50_h00` ... `TFT_p50_h23` - `TFT_p90_h00` ...
`TFT_p90_h23` - `TFT_uncertainty_h00` ... `TFT_uncertainty_h23`

The actual spike/crash labels must never be included in the RL state.
Only the model-generated probabilities are appended.

------------------------------------------------------------------------

## 4. Data and chronological evaluation design

The study uses chronological data splits. The intended roles are:

  -----------------------------------------------------------------------
  Split                   Period                  Role
  ----------------------- ----------------------- -----------------------
  Training                Aug 2022 -- Dec 2024    Fit RL policies and
                                                  historical
                                                  feature-generation
                                                  models

  Validation              Jan 2025 -- Jun 2025    Select checkpoints and
                                                  compare configurations

  Test                    Jul 2025 -- Dec 2025    Final out-of-sample
                                                  evaluation
  -----------------------------------------------------------------------

The presentation and project notes record 21,216 training rows and 4,344
validation rows. There is an **important row-count inconsistency for the
test period**: - The presentation states 4,344 test observations. - The
XRL test rollouts recorded 4,416 steps. - The archived test CSV filename
indicates H2 2025, but the exact number of usable rows must be verified
directly from that CSV.

Do not silently treat 4,344 and 4,416 as interchangeable. Before final
publication, report the exact number of timestamps actually evaluated by
each benchmark and RL evaluation script, and explain any filtering or
episode-boundary differences.

`get_rl_env_config(base_config, split=...)` in `envs/env_params.py`
selects the train, validation or test CSV and validates that required
state columns exist. The intended split discipline is: - Train: policy
fitting. - Validation: checkpoint selection and experiment comparison. -
Test: final evaluation only.

Do not use test-period rewards to tune hyperparameters or select a
model.

------------------------------------------------------------------------

## 5. TFT price forecasts

TFT forecast information is supplied to the RL environment as
precomputed columns in the classifier-augmented CSVs. The RL environment
does not load or retrain the TFT checkpoint at each policy step.

The four 24-hour forecast vectors (P10, P50, P90 and uncertainty)
provide a distributional view of expected prices across the delivery
horizon. The forecast features are available to the policy alongside
market and battery information.

The project notes also describe a causal forecast provider for
optimisation benchmarking: - Forecast profiles are selected according to
their issue time, with the described operational convention using
forecasts issued at noon on the preceding day for relevant delivery
hours. - Where a forecast horizon is unavailable, the implementation
falls back to the latest previously issued forecast and marks the
fallback. - Realised future prices are not supplied to non-oracle
policies as forecast inputs.

Verify the current `causal_forecast_provider.py` and benchmark
configuration before reproducing oracle/CEM comparisons.

------------------------------------------------------------------------

## 6. Market-event classifier

### Purpose and labels

Two binary classifiers estimate the probability of unusual price
events: - **Spike:** realised electricity price \>= EUR 100/MWh. -
**Crash:** realised electricity price \< EUR 0/MWh.

The classifiers are separate models, one for each target. Their outputs
are continuous probability features: - `spike_probability` -
`crash_probability`

These are intended to give the RL policy a probabilistic market-risk
signal rather than a hard yes/no event flag.

### Candidate-model screening

The shared classifier model-selection slide records a comparison of five
candidate families: 1. CatBoost 2. HistGradientBoosting 3. XGBoost 4.
Random Forest 5. Extra Trees

The recorded comparison metrics were precision, recall, F1 and PR-AUC.
The values transcribed from the notebook comparison are:

  Target   Model                    Precision   Recall       F1   PR-AUC
  -------- ---------------------- ----------- -------- -------- --------
  Spike    CatBoost                    0.7649   0.8347   0.7983   0.8731
  Spike    HistGradientBoosting        0.7941   0.7918   0.7929   0.8685
  Spike    XGBoost                     0.7483   0.8389   0.7910   0.8666
  Spike    Random Forest               0.7754   0.8013   0.7881   0.8567
  Spike    Extra Trees                 0.7158   0.7333   0.7244   0.8010
  Crash    CatBoost                    0.7278   0.4936   0.5882   0.6458
  Crash    Random Forest               0.6919   0.5107   0.5877   0.6291
  Crash    XGBoost                     0.6135   0.5451   0.5773   0.6263
  Crash    HistGradientBoosting        0.7723   0.3348   0.4671   0.6155
  Crash    Extra Trees                 0.6145   0.4378   0.5113   0.5316

CatBoost has the highest recorded PR-AUC for both event targets and was
selected for the final classifier pipeline. Its recorded F1 is also the
highest for each target in this comparison.

**Critical evaluation caveat:** the comparison table was generated using
H2 test labels according to the notebook output shared for the project.
If this table informed model selection, H2 is no longer a completely
untouched final test set for the classifier. Treat these metrics as
model-screening evidence, not an unbiased final test estimate. For a
strict final evaluation, select the classifier using training/validation
data only, freeze the pipeline, and evaluate once on an untouched test
set.

### Final CatBoost configuration recorded

-   Iterations: 600
-   Tree depth: 6
-   Learning rate: 0.03
-   Objective/loss: Logloss
-   Evaluation metric: PR-AUC
-   Class weighting: balanced class weights
-   Random seed: 42

The notebook's final RL feature-generation workflow uses CatBoost.
Earlier XGBoost experimentation should not be confused with the final
selected implementation.

### Probability generation and leakage safeguards

The project notes describe: - Chronological data splits. -
Expanding-window monthly probability generation for RL training. -
Validation/test probabilities generated from historical training
information. - Imputation statistics fitted using historical training
data only. - Actual prices used to derive event labels and calculate RL
rewards, not as classifier predictors. - Classifier labels kept out of
the RL observation; only predicted probabilities are supplied.

For strict reproducibility, record the exact training window and model
fit date used to generate each monthly prediction, and ensure the
validation/test probability files were generated without fitting on
their target-period labels.

------------------------------------------------------------------------

## 7. RL algorithms and experiment design

The experiment matrix contains nine main combinations:

  Information condition       DQN   PPO   SAC
  ------------------------- ----- ----- -----
  Baseline, 21-D              Yes   Yes   Yes
  TFT, 117-D                  Yes   Yes   Yes
  TFT + classifier, 119-D     Yes   Yes   Yes

The common training configuration recorded in the experiment material
is: - Five independent runs/seeds per configuration where available. -
20 training episodes per run. - Seed base recorded as 22, with
independent run seeds managed by the training pipeline. - Flattened
observations. - Observation and reward normalisation enabled. -
Validation during training. - Validation-selected best checkpoints saved
alongside matching normalisation statistics.

The shared `train/train.py` module implements the common training and
validation pipeline. The best checkpoint is selected using validation
performance; the test split should not be accessed during training or
checkpoint selection.

### DQN

DQN uses a discrete action space. The action discretisation is
configured separately from the continuous-action algorithms. The study
compares DQN with 21-, 117- and 119-dimensional observations.

### PPO

PPO uses a continuous action space. The project includes tuned PPO
experiment families, including TFT and 119-D variants. PPO was refined
after weaker/unstable performance in earlier configurations. The shared
source notes record changes including: - Learning rate: linear schedule
from 1.1e-5 in the earlier paper-derived setup; a later tuned
configuration used a constant 1e-4. - Discount factor increased from
0.900887 to 0.99 in the later tuned configuration. - Entropy coefficient
reduced from 0.969954 to 0.01. - Advantage normalisation enabled. - GAE
lambda reduced from 0.985039 to 0.95. - Gradient clipping maximum
increased from 0.411048 to 0.5.

The exact tuned settings must be read from the specific run script
associated with each saved checkpoint. Do not assume one PPO parameter
set applies to all baseline/TFT/119-D runs. PPO results are particularly
sensitive to configuration and random seed in the recorded experiments.

### SAC

SAC uses a continuous action space. One recorded configuration uses: -
Learning rate: 3e-4 - Replay buffer: 500,000 - Learning starts: 1,000 -
Batch size: 256 - Tau: 0.005 - Gamma: 0.99 - Train frequency: 1 -
Gradient steps: 1 - Entropy coefficient: auto - MLP policy with a small
network and ReLU activation

Check the exact run script and metadata for each SAC experiment before
claiming these settings were used by every SAC run.

------------------------------------------------------------------------

## 8. Optimisation benchmarks

### Perfect-foresight oracle

The oracle uses realised future electricity prices over its planning
horizon. It is an upper-bound reference that indicates the value of
perfect information. It is not a forecast model and should not be
presented as an attainable operational policy.

The benchmark configuration recorded in the presentation is: -
Population: 40 - Iterations/generations: 20 - Final population
evaluation: 40 - Total evaluations per hour: 840 - Planning horizon: 24
hours - Random seed: 22

### Cross-entropy method (CEM)

CEM is included as an optimisation reference/lower-bound comparison in
the study material. The recorded configuration uses the same population,
generation, evaluation and horizon settings listed above.

CEM validation results are available for three runs in the material
shared so far. Test-period CEM results were not recorded at the time of
this README preparation. Do not fill or infer test values from
validation results.

Be explicit in the paper about what is meant by "lower bound": CEM is a
heuristic optimisation benchmark, not necessarily a mathematical lower
bound on achievable reward unless that property is established by the
formulation.

------------------------------------------------------------------------

## 9. Evaluation metrics and interpretation

The study records the following to compare all models:

  -----------------------------------------------------------------------
  Dimension                           Metrics / evidence
  ----------------------------------- -----------------------------------
  Economic performance                Total cumulative reward; average
                                      reward per hour

  Operational behaviour               SOC trajectories; charge/discharge
                                      decisions; energy flows

  Battery economics                   Degradation costs and reconstructed
                                      cash flows

  Robustness                          Mean and standard deviation across
                                      independent runs

  Explainability                      Feature sensitivity and action
                                      attribution

  Forecast impact                     Policy response under forecast
                                      inputs versus counterfactual inputs
  -----------------------------------------------------------------------

### Reward interpretation

-   Report total cumulative reward and mean reward across runs
    separately.
-   State the number of successful runs behind every mean and standard
    deviation.
-   Normalise by the actual number of evaluated hourly steps for that
    run.
-   Do not compare totals from different evaluation lengths without
    normalisation.
-   Do not treat the reward from an XRL diagnostic rollout as a
    replacement for the benchmark evaluation metric unless the
    evaluation setup is identical.

### Results

DQN is the strongest overall RL family in the evaluated
configurations. - TFT forecasts improve DQN substantially; classifier
probabilities provide a further gain. - PPO remains weaker and more
seed/configuration sensitive despite tuning. - SAC+TFT and PPO+TFT show
validation-to-test performance reversals in the recorded results. - The
best RL configuration, DQN + TFT + classifier, is reported to achieve
approximately 46.2% of the perfect-foresight oracle reward on the test
period.

The XRL rollout batch previously completed: - DQN baseline, DQN+TFT and
DQN+TFT+classifier: five successful runs each. - PPO baseline, PPO+TFT
and PPO+TFT+classifier: five successful runs each. - SAC baseline and
SAC+TFT: five successful runs each. - SAC+TFT+classifier: four attempts
failed with an observation-space shape mismatch
(`spaces must have the same shape`).

The successful XRL rollouts recorded 4,416 steps each. These are
diagnostic rollouts on saved checkpoints, not automatically
interchangeable with the archived validation evaluation or the final
benchmark evaluation. Q3 was skipped in that batch because no
`--forecast-start-offset` was supplied.

------------------------------------------------------------------------

## 10. Explainable RL (XRL) analysis

The XRL pipeline is designed to work across DQN, PPO and SAC saved
checkpoints.

The runner identified in the project is:

``` text
analysis/run_xrl.py
```

It loads the saved model and its matching `VecNormalize` statistics,
creates the appropriate environment, and invokes the algorithm-specific
explainer.

### Q1 --- Which input features influence the policy?

The project uses feature-wise permutation sensitivity analysis to assess
how perturbing an input feature affects the policy's action behaviour.
This allows comparison of: - Market and lagged price features. -
Renewable generation and load features. - TFT forecast quantiles and
uncertainty. - Spike/crash classifier probabilities. - Battery SOC.

SHAP/DeepSHAP was part of an earlier intended approach. In the Windows
environment used for the experiments, SHAP import was blocked by an
Application Control issue involving a scikit-learn native DLL. The
current Q1 workflow therefore uses deterministic permutation sensitivity
rather than claiming SHAP results.

### Q2 --- Which hours contribute to economic outcomes?

Temporal P&L analysis records step-level policy actions, rewards, SOC,
energy flows and degradation-related costs. It reconstructs the economic
contribution of individual hours and helps identify periods that drive
gains or losses.

### Q3 --- Are poor decisions driven by forecast error or policy response?

Q3 is a post-training counterfactual diagnosis: - Keep the trained
policy fixed. - Evaluate its action on the observed state containing the
original TFT forecast features. - Construct a counterfactual
oracle-information state by replacing the TFT forecast inputs with
realised prices for the relevant horizon. - Compare the policy's actions
and economic consequences.

This is not a new training regime and does not create a separate
perfect-foresight benchmark. It is a diagnostic comparison of the same
trained policy under two information states. Use actual realised prices
only for the counterfactual diagnostic, not as inputs to the ordinary
deployable policy evaluation.

------------------------------------------------------------------------

## 11. Reproducing experiments

### 11.1 Environment setup

The previously reported Windows environment was: - Windows - Python
3.11.9 - PyTorch 2.3.1 CPU build - Stable-Baselines3 2.3.2 - Gymnasium
0.29.1 - NumPy 1.26.4 - pandas 2.2.2

The project was run with a virtual environment. From the repository
root:

``` bat
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
```

Install the repository's pinned dependencies if a `requirements.txt`,
`environment.yml` or lockfile is present. If none exists, reconstruct a
tested dependency file from the exact working environment before
expecting bit-for-bit reproduction. Do not install unpinned "latest"
packages for a final reproduction.

Check the environment:

``` bat
python --version
python -c "import torch, stable_baselines3, gymnasium, numpy, pandas; print(torch.__version__, stable_baselines3.__version__, gymnasium.__version__, numpy.__version__, pandas.__version__)"
```

### 11.2 Data placement

Place the source market data and generated chronological CSVs in the
paths expected by `envs/env_params.py`:

``` text
data/German data/german_epex_dam_idm_2022_2025.csv
data/rl_classifier_augmented/rl_train_classifier_augmented.csv
data/rl_classifier_augmented/rl_validation_2025H1_classifier_augmented.csv
data/rl_classifier_augmented/rl_test_2025H2_classifier_augmented.csv
```

The project uses `utils.utilities.src_dir` to resolve the repository
root. If data are stored elsewhere, update the path configuration
deliberately and keep the change documented.

Before training, verify the CSV headers contain all state variables
required by the chosen configuration.

### 11.3 Training

Training is launched through the experiment-specific entry-point modules
under `main/`. The exact module names vary by experiment family and
should be checked in the current checkout. Each entry point should
define the environment, experiment parameters, RL hyperparameters,
output path and algorithm configuration, then call the shared training
routine.

Do not launch a new training run merely to reproduce the XRL analysis if
the saved checkpoints already exist.

### 11.4 Running XRL on saved checkpoints

The documented runner usage is:

``` bat
python -m analysis.run_xrl --algorithm all --split test ^
  --dqn-config main.run_dqn_tft ^
  --ppo-config main.run_ppo_tft_tuned ^
  --sac-config main.run_sac_tft
```

This example illustrates the CLI structure. Replace each module argument
with the exact experiment configuration whose `SAVE_PATH` points to the
saved run directory you intend to analyse. The config must expose:

``` text
ENV
ENV_KWARGS
EXP_PARAMS
RL_PARAMS
DISCRETE_ACTIONS
SAVE_PATH
get_rl_env_config
```

For the previous batch, the command used was:

``` bat
python -m analysis.run_xrl_all --split test --episodes 1
```

Checkpoint compatibility matters. The runner prefers the pair: -
`best_model.zip` + `vecnormalize_best.pkl`

and falls back to: - `model_final.zip` + `vecnormalize_final.pkl`

Incompatible checkpoints are skipped or fail loading. Do not alter
observation dimensions or normalisation files to force an incompatible
model to load.

### 11.5 Results and artefact management

Keep original benchmark outputs unchanged. Write XRL outputs to a
separate analysis directory or clearly named run-specific output
directory. Preserve: - Original checkpoints. - Matching VecNormalize
statistics. - Run metadata. - Validation and test evaluation
summaries. - XRL per-step logs and aggregated summaries. - Script/config
versions used to generate each result.

A useful experiment manifest should record the experiment ID, algorithm,
observation dimension, run/seed, checkpoint filename, normalisation
filename, data split, number of evaluated steps, reward, software
versions and timestamp.

------------------------------------------------------------------------

## 12. Known issues and limitations to resolve

1.  **Test row count:** presentation material says 4,344 H2 rows, while
    XRL test rollouts logged 4,416 steps. Verify the actual evaluation
    range and row count before finalising tables.
2.  **Classifier model selection:** the recorded candidate comparison
    uses H2 test labels. This weakens the independence of the
    classifier's test evaluation. Clearly disclose it or rerun selection
    using validation only and reserve a new untouched test period.
3.  **CEM test results:** not available in the shared record. Leave the
    CEM test cells blank until the actual run is completed.
4.  **SAC 119-D XRL:** all four attempts in the previous batch failed
    with `spaces must have the same shape`. Inspect the saved run's
    observation-space metadata and training configuration before
    rerunning. Do not retrain or overwrite the existing model as a first
    response.
5.  **Q3 offset:** the previous XRL batch skipped Q3 because
    `--forecast-start-offset` was not supplied. Supply the correct
    offset only after confirming the test period alignment and forecast
    horizon.
6.  **SHAP:** SHAP was not available in the reported Windows environment
    due to a native-library/Application Control issue. The current Q1
    result is permutation sensitivity; do not label it SHAP.
7.  **PPO configuration:** baseline, TFT and 119-D PPO variants may use
    different tuned scripts. Record each exact script and hyperparameter
    set alongside results.
8.  **XRL rewards versus benchmark rewards:** XRL diagnostic episode
    returns should not be mixed with archived validation/test benchmark
    metrics unless the environment, data range, normalisation,
    checkpoint and evaluation protocol match.
9.  **Oracle interpretation:** the perfect-foresight oracle is an
    upper-bound information benchmark, not a deployable policy. CEM is a
    heuristic optimisation reference; do not call it a formal lower
    bound without proof.
10. **Reproducibility:** exact seeds, run IDs, source commit, dependency
    lockfile and dataset hashes should be captured for final
    publication.

------------------------------------------------------------------------

## 13. Suggested final project workflow

For a clean, auditable final run:

1.  Verify the raw data and chronological split boundaries.
2.  Freeze the TFT forecast-generation procedure and causal forecast
    provider.
3.  Freeze the classifier pipeline using training/validation data only;
    preserve its model files and preprocessing metadata.
4.  Generate the augmented train, validation and test CSVs without
    target leakage.
5.  Verify the 21-D, 117-D and 119-D observation schemas.
6.  Train each RL configuration with the intended run count and seeds.
7.  Select checkpoints using validation only and save matching
    VecNormalize statistics.
8.  Evaluate frozen checkpoints on the test period once, using a
    consistent evaluation protocol.
9.  Run oracle and CEM benchmarks on the same relevant periods and
    battery constraints, while documenting their different information
    assumptions.
10. Run Q1, Q2 and Q3 on saved checkpoints and preserve the diagnostic
    outputs separately from benchmark metrics.
11. Recompute summary tables and figures directly from machine-readable
    outputs.
12. Archive code revision, package versions, data hashes, run metadata
    and final outputs.

------------------------------------------------------------------------

## 14. Citation and reporting guidance

When writing the thesis or paper: - Cite the source paper used to
motivate PPO hyperparameters and clearly distinguish paper-derived
settings from subsequent project tuning. - Describe CatBoost as the
final classifier used in the RL feature-generation pipeline; distinguish
it from earlier XGBoost experiments. - Report classifier
precision/recall/F1/PR-AUC separately for spike and crash because class
balance and error costs differ. - Report run-level RL rewards as well as
mean and standard deviation. - Identify which results are validation,
which are test, and which are XRL diagnostic rollouts. - State
explicitly that oracle results assume perfect foresight. - State
explicitly that CEM test results are pending if they remain unavailable.

------------------------------------------------------------------------

## 15. Quick navigation

  -----------------------------------------------------------------------------------------------
  If you want to...                   Start here
  ----------------------------------- -----------------------------------------------------------
  Change state dimensions or battery  `envs/env_params.py`
  settings                            

  Understand the battery environment  `envs/environments.py` and `envs/base_envs.py`

  Understand                          `train/train.py`
  train/validation/checkpoint         
  selection                           

  Change DQN/PPO/SAC hyperparameters  Relevant `main/run_*.py` entry point

  Change environment                  `utils/make_env.py`
  wrappers/normalisation              

  Run saved-policy XRL analysis       `analysis/run_xrl.py`

  Inspect feature sensitivity / P&L / `analysis/explainability.py`
  counterfactual logic                

  Inspect saved experiment outputs    `log/<environment>/<algorithm>/run/<experiment>/run_<n>/`

  Inspect classifier/TFT augmented    `data/rl_classifier_augmented/`
  observations                        
  -----------------------------------------------------------------------------------------------

------------------------------------------------------------------------

## 16. Final reproducibility checklist

-   [ ] Correct repository revision recorded.
-   [ ] Python and package versions recorded in a lockfile.
-   [ ] Dataset filenames, row counts, date ranges and hashes recorded.
-   [ ] No realised future price or target label enters ordinary policy
    observations.
-   [ ] Forecast issue-time and fallback logic verified.
-   [ ] Classifier model selection performed without using the final
    test labels, or the limitation disclosed.
-   [ ] State dimensions validated: 21, 117 and 119.
-   [ ] All runs use the intended seeds and training episode count.
-   [ ] Best checkpoint and matching VecNormalize statistics are
    preserved.
-   [ ] Validation is used for model selection; test is reserved for
    final evaluation.
-   [ ] Oracle and CEM assumptions are clearly distinguished from RL.
-   [ ] XRL diagnostic outputs are stored separately from benchmark
    metrics.
-   [ ] SAC 119-D compatibility issue resolved or explicitly reported.
-   [ ] CEM test results added only after the actual test evaluation.
-   [ ] All reported figures and tables are regenerated from
    machine-readable results.
