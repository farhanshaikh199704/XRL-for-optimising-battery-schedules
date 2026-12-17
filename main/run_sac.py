"""SAC training entry point for the German battery environment.

SAC is continuous-action, like PPO. Its hyperparameters below are explicit
baseline choices (not claimed to be copied from the cited PPO/DQN tables).
The shared train loop enforces train/validation separation and saves the
validation-selected checkpoint with its matching VecNormalize statistics.
"""
import json
import os
from copy import deepcopy
from typing import Any

from envs.environments import FreeBatteryEnv
from envs.env_params import de_bat_sac, de_bat_sac_tft, de_bat_sac_tft_classifier, get_rl_env_config
from utils.net_design import activation_fn_dict, net_arch_dict
from utils.utilities import src_dir
from train.train import train_rl_agent
from train.cli import configure_training_cli

ENV = FreeBatteryEnv
ENV_KWARGS = deepcopy(de_bat_sac_tft)  # TFT condition
TRAIN_ENV_KWARGS = get_rl_env_config(ENV_KWARGS, split='train')
VALIDATION_ENV_KWARGS = get_rl_env_config(ENV_KWARGS, split='validation')

CREATE_LOG = True
VERBOSE = 0
LOGGER_TYPE = ['csv']
RUN_NAME = 'de_baseline_sac_01'
SAVE_PATH = (
    os.path.join(src_dir, 'log', ENV_KWARGS['env_name'], 'sac', 'run', RUN_NAME)
    if CREATE_LOG else None
)
DISCRETE_ACTIONS = None  # SAC requires the continuous Box action space
EXP_PARAMS = {
    'n_runs': 5,
    'n_episodes': 20,  # complete passes through the training CSV in shared loop
    'seed': 22,
    'flatten_obs': True,
    'norm_obs': True,
    'norm_reward': True,
    'eval_while_training': True,
    'eval_freq': None,  # once per complete training-data pass
    'perfect_forecasts': None,
    'forecasts': None,
    'use_demonstrations': False,
}

# Stable-Baselines3 SAC baseline; tune only through validation experiments.
RL_PARAMS: dict[str, Any] = {
    'policy': 'MlpPolicy' if EXP_PARAMS['flatten_obs'] else 'MultiInputPolicy',
    'learning_rate': 3e-4,
    'buffer_size': 500_000,
    'learning_starts': 1_000,
    'batch_size': 256,
    'tau': 0.005,
    'gamma': 0.99,
    'train_freq': 1,
    'gradient_steps': 1,
    'ent_coef': 'auto',
    'target_update_interval': 1,
    'use_sde': False,
    'policy_kwargs': {
        'net_arch': 'small',
        'activation_fn': 'relu',
    },
}


def main(argv=None):
    global RUN_NAME, SAVE_PATH
    RUN_NAME = configure_training_cli(EXP_PARAMS, RUN_NAME, argv=argv)
    SAVE_PATH = (
        os.path.join(src_dir, 'log', ENV_KWARGS['env_name'], 'sac', 'run', RUN_NAME)
        if CREATE_LOG else None
    )
    if SAVE_PATH is not None:
        os.makedirs(SAVE_PATH, exist_ok=True)
        with open(os.path.join(SAVE_PATH, 'inputs.json'), 'w', encoding='utf-8') as f:
            json.dump({
                'algorithm': 'SAC',
                'EXP_PARAMS': EXP_PARAMS,
                'RL_PARAMS': {k: str(v) if callable(v) else v for k, v in RL_PARAMS.items()},
                'TRAIN_DATA': TRAIN_ENV_KWARGS['data_file'],
                'VALIDATION_DATA': VALIDATION_ENV_KWARGS['data_file'],
                'action_space': 'continuous Box',
                'hyperparameter_status': 'explicit baseline; validate before tuning',
            }, f, indent=2, default=str)

    params = deepcopy(RL_PARAMS)
    params['policy_kwargs']['net_arch'] = net_arch_dict[params['policy_kwargs']['net_arch']]
    params['policy_kwargs']['activation_fn'] = activation_fn_dict[params['policy_kwargs']['activation_fn']]

    for run in range(EXP_PARAMS['n_runs']):
        train_rl_agent(
            agent='sac', run=run, path=SAVE_PATH, exp_params=EXP_PARAMS,
            env_id=ENV, env_kwargs=TRAIN_ENV_KWARGS,
            validation_env_kwargs=VALIDATION_ENV_KWARGS,
            discrete_actions=DISCRETE_ACTIONS, rl_params=params,
            verbose=VERBOSE, logger_type=LOGGER_TYPE,
        )


if __name__ == '__main__':
    main()
