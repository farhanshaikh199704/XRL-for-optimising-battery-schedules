"""
env_params.py — German EPEX DAM + IDM Energy Arbitrage
Shaikh 2025 — RL state-information ablation experiments.

Three observation conditions:
  baseline        : market state + SOC
  tft             : market state + TFT forecast features + SOC
  tft_classifier  : market state + TFT forecasts + classifier probabilities + SOC

The TFT and classifier features are read directly from the precomputed,
classifier-augmented split CSVs. No TFT checkpoint is loaded at RL runtime.
The actual spike/crash labels are deliberately excluded from observations.
"""
import os
from copy import deepcopy
from utils.utilities import src_dir

# ── BATTERY DEGRADATION ───────────────────────────────────────────
dod_degr = {
    'type': 'DOD',
    'battery_capex': 250_000,   # EUR/MWh
    'k_p': 1.14,
    'N_fail_100': 3_000,
    'add_cal_age': False,
    'battery_life': 15,
}

# ── SHARED BATTERY CONFIG ─────────────────────────────────────────
GERMAN_BATTERY = dict(
    total_cap=10,
    max_soc=0.9,
    min_soc=0.1,
    max_charge_rate=5.0,
    max_discharge_rate=5.0,
    charge_eff=0.92,
    discharge_eff=0.92,
    aux_equip_eff=1.0,
    self_discharge=0.0,
    init_strategy='half',
    degradation=dod_degr,
)

# ── STATE VARIABLE GROUPS ─────────────────────────────────────────
# pool_price is intentionally not an observation; it is used for reward.
# SOC is added separately by the battery environment.

GERMAN_STATE_VARS = [
    'DAM_t1', 'DAM_t2', 'DAM_t3', 'DAM_t4', 'DAM_t5',
    'AvgNeighbour_t1',
    'IDM_t1', 'IDM_t24', 'DAM_IDM_spread_t1',
    'Wind_offshore_t1', 'Wind_onshore_t1', 'Solar_t1',
    'Net_load_t1', 'Residual_load_t1',
    'sin_hour', 'cos_hour',
    'sin_weekday', 'cos_weekday',
    'sin_month', 'cos_month',
]

# Exact column names verified against the uploaded train and test CSVs.
# Four groups of 24 hourly forecasts = 96 TFT features.
TFT_FORECAST_VARS = (
    [f'TFT_p10_h{h:02d}' for h in range(24)]
    + [f'TFT_p50_h{h:02d}' for h in range(24)]
    + [f'TFT_p90_h{h:02d}' for h in range(24)]
    + [f'TFT_uncertainty_h{h:02d}' for h in range(24)]
)

# These are model-generated probabilities available at decision time.
# Do NOT include the realised spike/crash target labels in state.
CLASSIFIER_STATE_VARS = [
    'spike_probability',
    'crash_probability',
]

# Complete state lists passed to the environment.
GERMAN_TFT_STATE_VARS = GERMAN_STATE_VARS + TFT_FORECAST_VARS
GERMAN_TFT_CLASSIFIER_STATE_VARS = (
    GERMAN_TFT_STATE_VARS + CLASSIFIER_STATE_VARS
)

# Expected observation dimensions include the separately appended SOC:
# baseline = 20 + 1 = 21
# TFT = 20 + 96 + 1 = 117
# TFT + classifier = 20 + 96 + 2 + 1 = 119

# ── DATA SPLITS ───────────────────────────────────────────────────
GERMAN_DATA = os.path.join(
    src_dir, 'data', 'German data',
    'german_epex_dam_idm_2022_2025.csv'
)

RL_TRAIN_DATA = os.path.join(
    src_dir, 'data', 'rl_classifier_augmented',
    'rl_train_classifier_augmented.csv'
)
RL_VALIDATION_DATA = os.path.join(
    src_dir, 'data', 'rl_classifier_augmented',
    'rl_validation_2025H1_classifier_augmented.csv'
)
RL_TEST_DATA = os.path.join(
    src_dir, 'data', 'rl_classifier_augmented',
    'rl_test_2025H2_classifier_augmented.csv'
)

RL_DATA_SPLITS = {
    'train': RL_TRAIN_DATA,
    'validation': RL_VALIDATION_DATA,
    'test': RL_TEST_DATA,
}

# ── ENVIRONMENT CONFIG FACTORY ────────────────────────────────────
def _make_german_env_config(env_name, state_vars):
    """Build an environment config using precomputed CSV features.

    tft_24h is None intentionally: the RL environment must consume the
    TFT forecast columns selected in state_vars, not load/re-run a checkpoint.
    """
    return {
        'env_name': env_name,
        'data_file': RL_TRAIN_DATA,
        'state_vars': list(state_vars),
        'grid': dict(demand_profile=None),
        'storage': dict(**GERMAN_BATTERY),
        'resolution_h': 1.0,
        'modeling_period_h': 8760,
        'tft_24h': None,
    }


# ── DQN: DISCRETE-ACTION EXPERIMENTS ──────────────────────────────
de_bat_baseline = _make_german_env_config(
    'de_bat_baseline', GERMAN_STATE_VARS
)
de_bat_tft = _make_german_env_config(
    'de_bat_tft', GERMAN_TFT_STATE_VARS
)
de_bat_tft_classifier = _make_german_env_config(
    'de_bat_tft_classifier', GERMAN_TFT_CLASSIFIER_STATE_VARS
)

# ── PPO / SAC: CONTINUOUS-ACTION EXPERIMENTS ───────────────────────
# PPO and SAC use the same continuous-action environment configuration;
# their algorithm-specific differences belong in their training scripts.
de_bat_ppo = _make_german_env_config(
    'de_bat_ppo', GERMAN_STATE_VARS
)
de_bat_ppo_tft = _make_german_env_config(
    'de_bat_ppo_tft', GERMAN_TFT_STATE_VARS
)
de_bat_ppo_tft_classifier = _make_german_env_config(
    'de_bat_ppo_tft_classifier', GERMAN_TFT_CLASSIFIER_STATE_VARS
)

de_bat_sac = deepcopy(de_bat_ppo)
de_bat_sac['env_name'] = 'de_bat_sac'
de_bat_sac_tft = deepcopy(de_bat_ppo_tft)
de_bat_sac_tft['env_name'] = 'de_bat_sac_tft'
de_bat_sac_tft_classifier = deepcopy(de_bat_ppo_tft_classifier)
de_bat_sac_tft_classifier['env_name'] = 'de_bat_sac_tft_classifier'


def validate_state_columns(data_file, state_vars):
    """Fail early if selected observation variables are absent from a CSV.

    Uses the CSV header only; it does not load the full dataset.
    """
    import csv

    with open(data_file, 'r', newline='', encoding='utf-8-sig') as handle:
        reader = csv.reader(handle)
        columns = set(next(reader))

    missing = [name for name in state_vars if name not in columns]
    if missing:
        raise ValueError(
            f"{data_file} is missing required state columns: {missing}"
        )
    return True


def get_rl_env_config(base_config, split='train'):
    """Return a separate config for train, validation, or final test data.

    Train is for learning; validation is for model/checkpoint selection;
    test is for final out-of-sample evaluation only.
    """
    if split not in RL_DATA_SPLITS:
        raise ValueError(
            f"Unknown RL data split {split!r}; "
            f"choose one of {tuple(RL_DATA_SPLITS)}"
        )
    config = deepcopy(base_config)
    config['data_file'] = RL_DATA_SPLITS[split]
    # Validate immediately when the requested split file is present.
    if os.path.isfile(config['data_file']):
        validate_state_columns(config['data_file'], config['state_vars'])
    return config


# ── ALBERTA BASELINE (Sage et al. 2024 — reference only) ──────────
al4_bat_ea = {
    'env_name': 'al4_bat_ea',
    'data_file': os.path.join(
        src_dir, 'data', 'alberta3',
        'alberta_2022_electricity_final.csv'
    ),
    'state_vars': ['pool_price'],
    'grid': dict(demand_profile=None),
    'storage': dict(
        total_cap=10, max_soc=0.8, min_soc=0.2,
        max_charge_rate=2.5, max_discharge_rate=2.5,
        charge_eff=0.92, discharge_eff=0.92,
        aux_equip_eff=1.0, self_discharge=0.0,
        init_strategy='half',
        degradation={
            'type': 'DOD', 'battery_capex': 300_000,
            'k_p': 1.14, 'N_fail_100': 6_000,
            'add_cal_age': False, 'battery_life': 20,
        },
    ),
    'resolution_h': 1.0,
    'modeling_period_h': 8760,
}
