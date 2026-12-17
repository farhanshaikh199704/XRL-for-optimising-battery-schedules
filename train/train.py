"""Leakage-safe Stable-Baselines3 training and validation pipeline.

Each training epoch is one complete pass through the training CSV. Model
selection uses a separate validation CSV. The test split is never opened by
this module unless evaluate_saved_agent(..., split='test') is called explicitly.
"""
from __future__ import annotations

import json
import os
import time
from typing import Optional

import pandas as pd
from stable_baselines3 import PPO, SAC, DDPG, DQN, A2C
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import VecNormalize

from utils.callbacks import ProgressBarManager
from utils.make_env import make_env

AGENTS = {'ppo': PPO, 'sac': SAC, 'a2c': A2C, 'dqn': DQN, 'ddpg': DDPG}


def count_dataset_rows(data_file: str) -> int:
    """Count usable CSV rows without loading all feature columns into memory."""
    if not data_file or not os.path.isfile(data_file):
        raise FileNotFoundError(f"Dataset not found: {data_file!r}")
    frame = pd.read_csv(data_file, usecols=['pool_price'])
    rows = len(frame)
    if rows < 1:
        raise ValueError(f"Dataset contains no observations: {data_file}")
    return rows


class _SaveBestNormalization(BaseCallback):
    """Save the training VecNormalize statistics whenever validation improves."""
    def __init__(self, save_path: Optional[str]):
        super().__init__(verbose=0)
        self.save_path = save_path

    def _on_step(self) -> bool:
        env = self.training_env
        if self.save_path and isinstance(env, VecNormalize):
            env.save(self.save_path)
        return True


class _ValidationCallback(EvalCallback):
    """EvalCallback that snapshots matching observation statistics on new best."""
    def __init__(self, *args, best_normalization_path: str, **kwargs):
        self.best_normalization_path = best_normalization_path
        super().__init__(
            *args,
            callback_on_new_best=_SaveBestNormalization(best_normalization_path),
            **kwargs,
        )


def _make_vec_env(env_id, env_kwargs, *, path, exp_params, discrete_actions,
                  gamma, tracking=False, norm_reward=True):
    return make_env(
        env=env_id,
        env_kwargs=env_kwargs,
        tracking=tracking,
        path=path,
        perfect_forecasts=exp_params.get('perfect_forecasts'),
        forecasts=exp_params.get('forecasts'),
        flatten_obs=exp_params.get('flatten_obs', True),
        discrete_actions=discrete_actions,
        norm_obs=exp_params.get('norm_obs', True),
        norm_reward=norm_reward,
        gamma=gamma,
    )


def _episode_info(vec_env):
    """Read the underlying Gymnasium env's final tracking payload."""
    try:
        return vec_env.env_method('return_episode_info')[0]
    except Exception:
        return {}


def _write_evaluation_summary(vec_env, mean_reward, std_reward, elapsed, out_path):
    info = _episode_info(vec_env) or {}
    flows = info.get('bes_energy_flows', [])
    socs = info.get('socs', [])
    degr = info.get('degr_costs', [])
    summary = {
        'mean_reward': float(mean_reward),
        'std_reward': float(std_reward),
        'compute_time_seconds': float(elapsed),
        'degradation_cost_sum': float(sum(degr)) if degr else None,
        'average_soc': float(sum(socs) / len(socs)) if socs else None,
        'charging_steps': int(sum(x < 0 for x in flows)) if flows else None,
        'discharging_steps': int(sum(x > 0 for x in flows)) if flows else None,
        'episode_info': info,
    }
    with open(out_path, 'w', encoding='utf-8') as handle:
        json.dump(summary, handle, indent=2, default=float)
    return summary


def train_rl_agent(
    agent: str,
    run: int,
    path: Optional[str],
    exp_params: dict,
    env_id,
    env_kwargs: dict,
    rl_params: dict,
    verbose: int = 0,
    discrete_actions: Optional[list] = None,
    logger_type: Optional[list] = None,
    validation_env_kwargs: Optional[dict] = None,
):
    """Train on ``env_kwargs`` and select checkpoints on validation data.

    ``exp_params['n_episodes']`` is retained for compatibility but now means
    complete passes/epochs over the training split, not 8,760-hour blocks.
    """
    if agent not in AGENTS:
        raise ValueError(f"Unsupported agent {agent!r}; choose from {tuple(AGENTS)}")
    if validation_env_kwargs is None:
        raise ValueError(
            "validation_env_kwargs is required: training and validation data "
            "must be separate. Refusing to evaluate on the training split."
        )
    if env_kwargs.get('data_file') == validation_env_kwargs.get('data_file'):
        raise ValueError("Training and validation data_file paths must differ.")

    epochs = int(exp_params.get('n_episodes', exp_params.get('n_epochs', 1)))
    if epochs < 1:
        raise ValueError('n_episodes/n_epochs must be at least 1.')
    train_rows = count_dataset_rows(env_kwargs['data_file'])
    val_rows = count_dataset_rows(validation_env_kwargs['data_file'])
    total_timesteps = epochs * train_rows

    logger_type = logger_type or ['csv']
    run_path = os.path.join(path, f'run_{run}') if path else None
    if run_path:
        os.makedirs(run_path, exist_ok=True)

    explicit_seeds = exp_params.get('seeds')
    if explicit_seeds is not None:
        if len(explicit_seeds) != int(exp_params.get('n_runs', 1)):
            raise ValueError('exp_params[\'seeds\'] length must equal n_runs.')
        if len(set(int(value) for value in explicit_seeds)) != len(explicit_seeds):
            raise ValueError('Each training run must use a distinct seed.')
        seed = int(explicit_seeds[run])
    else:
        seed = int(exp_params.get('seed', 0)) + int(run)
    started = time.time()
    print(
        f"|| {agent.upper()} run {run} | seed {seed} | "
        f"train rows {train_rows:,} | validation rows {val_rows:,} | "
        f"epochs {epochs} | timesteps {total_timesteps:,} ||"
    )

    train_env = _make_vec_env(
        env_id, env_kwargs,
        path=os.path.join(run_path, 'train_monitor.csv') if run_path else None,
        exp_params=exp_params, discrete_actions=discrete_actions,
        gamma=rl_params['gamma'], tracking=False,
        norm_reward=exp_params.get('norm_reward', True),
    )
    model = AGENTS[agent](env=train_env, verbose=verbose, seed=seed, **rl_params)
    if run_path:
        model.set_logger(configure(run_path, logger_type))

    eval_callback = None
    eval_env = None
    if exp_params.get('eval_while_training', True):
        eval_env = _make_vec_env(
            env_id, validation_env_kwargs,
            path=os.path.join(run_path, 'validation_monitor.csv') if run_path else None,
            exp_params=exp_params, discrete_actions=discrete_actions,
            gamma=rl_params['gamma'], tracking=False, norm_reward=False,
        )
        eval_env.training = False
        eval_env.norm_reward = False
        eval_freq = int(exp_params.get('eval_freq') or train_rows)
        eval_freq = max(1, min(eval_freq, total_timesteps))
        eval_callback = _ValidationCallback(
            eval_env=eval_env,
            best_normalization_path=(
                os.path.join(run_path, 'vecnormalize_best.pkl') if run_path else None
            ),
            n_eval_episodes=1,
            eval_freq=eval_freq,
            deterministic=True,
            best_model_save_path=run_path,
            log_path=run_path,
            verbose=verbose,
        )

    try:
        with ProgressBarManager(total_timesteps=total_timesteps) as progress:
            callbacks = [progress]
            if eval_callback is not None:
                callbacks.insert(0, eval_callback)
            model.learn(total_timesteps=total_timesteps, callback=callbacks)

        best_model_path = os.path.join(run_path, 'best_model.zip') if run_path else None
        best_norm_path = os.path.join(run_path, 'vecnormalize_best.pkl') if run_path else None
        final_model_path = os.path.join(run_path, 'model_final.zip') if run_path else None
        final_norm_path = os.path.join(run_path, 'vecnormalize_final.pkl') if run_path else None

        if run_path:
            model.save(os.path.join(run_path, 'model_final'))
            train_env.save(final_norm_path)

        # Evaluate the best validation checkpoint, not the last training weights.
        selected_model_path = (
            best_model_path if best_model_path and os.path.isfile(best_model_path)
            else final_model_path
        )
        selected_norm_path = (
            best_norm_path if best_norm_path and os.path.isfile(best_norm_path)
            else final_norm_path
        )

        final_val_env = _make_vec_env(
            env_id, validation_env_kwargs,
            path=os.path.join(run_path, 'final_validation_monitor.csv') if run_path else None,
            exp_params=exp_params, discrete_actions=discrete_actions,
            gamma=rl_params['gamma'], tracking=True, norm_reward=False,
        )
        if selected_norm_path and os.path.isfile(selected_norm_path):
            # Replace fresh statistics with the exact statistics paired to the
            # selected checkpoint. The underlying validation VecEnv is retained.
            final_val_env = VecNormalize.load(selected_norm_path, final_val_env.venv)
        final_val_env.training = False
        final_val_env.norm_reward = False

        selected_model = AGENTS[agent].load(selected_model_path, env=final_val_env) if selected_model_path else model
        try:
            final_val_env.env_method('start_tracking')
        except Exception:
            pass
        mean_reward, std_reward = evaluate_policy(
            selected_model, final_val_env, n_eval_episodes=1, deterministic=True
        )
        print(f"Validation reward: {mean_reward:.3f} +/- {std_reward:.3f}")

        if run_path:
            _write_evaluation_summary(
                final_val_env, mean_reward, std_reward, time.time() - started,
                os.path.join(run_path, 'validation_output.json'),
            )
            metadata = {
                'agent': agent,
                'run': int(run),
                'seed': seed,
                'training_data': os.path.abspath(env_kwargs['data_file']),
                'validation_data': os.path.abspath(validation_env_kwargs['data_file']),
                'test_data_used': False,
                'training_rows': train_rows,
                'validation_rows': val_rows,
                'training_epochs': epochs,
                'total_timesteps': total_timesteps,
                'eval_freq': eval_freq if eval_callback is not None else None,
                'selected_checkpoint': os.path.basename(selected_model_path) if selected_model_path else None,
                'selected_normalization': os.path.basename(selected_norm_path) if selected_norm_path else None,
            }
            with open(os.path.join(run_path, 'run_metadata.json'), 'w', encoding='utf-8') as handle:
                json.dump(metadata, handle, indent=2)
        final_val_env.close()
        return {
            'mean_reward': float(mean_reward),
            'std_reward': float(std_reward),
            'selected_model_path': selected_model_path,
            'training_rows': train_rows,
            'validation_rows': val_rows,
            'total_timesteps': total_timesteps,
        }
    finally:
        if eval_env is not None:
            eval_env.close()
        train_env.close()


def evaluate_saved_agent(
    agent: str,
    model_path: str,
    vecnormalize_path: str,
    env_id,
    env_kwargs: dict,
    exp_params: dict,
    rl_params: dict,
    discrete_actions: Optional[list] = None,
    output_path: Optional[str] = None,
):
    """Explicit evaluation helper; caller chooses validation or final test CSV.

    This function does not tune or modify the model. Use split='test' only once
    after all design choices have been frozen.
    """
    if agent not in AGENTS:
        raise ValueError(f"Unsupported agent {agent!r}")
    env = _make_vec_env(
        env_id, env_kwargs, path=None, exp_params=exp_params,
        discrete_actions=discrete_actions, gamma=rl_params['gamma'],
        tracking=True, norm_reward=False,
    )
    if vecnormalize_path:
        env = VecNormalize.load(vecnormalize_path, env.venv)
    env.training = False
    env.norm_reward = False
    model = AGENTS[agent].load(model_path, env=env)
    env.env_method('start_tracking')
    mean, std = evaluate_policy(model, env, n_eval_episodes=1, deterministic=True)
    if output_path:
        _write_evaluation_summary(env, mean, std, 0.0, output_path)
    env.close()
    return float(mean), float(std)
