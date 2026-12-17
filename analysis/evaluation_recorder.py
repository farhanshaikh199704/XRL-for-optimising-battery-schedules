"""Common episode recorder for SB3 DQN, PPO and SAC.

Use a raw Gymnasium environment for unnormalised models, or pass the matching
VecNormalize-wrapped VecEnv for a normalised checkpoint. The recorder never
uses the test split implicitly; callers must explicitly choose the env data.
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import Iterable, Optional
import numpy as np
import pandas as pd


def flatten_observation(obs):
    if isinstance(obs, dict):
        parts = [np.asarray(v, dtype=np.float32).reshape(-1) for v in obs.values()]
        return np.concatenate(parts) if parts else np.empty(0, dtype=np.float32)
    return np.asarray(obs, dtype=np.float32).reshape(-1)


def _jsonable(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, (np.integer,)): return int(value)
    if isinstance(value, (np.floating,)): return float(value)
    if isinstance(value, (np.bool_,)): return bool(value)
    if isinstance(value, dict): return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [_jsonable(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)): return value
    return str(value)


def record_episode(model, env, output_dir, *, algorithm: str,
                   feature_names: Optional[Iterable[str]] = None,
                   deterministic: bool = True, max_steps: Optional[int] = None,
                   episode_id: int = 0):
    """Run and save one episode; supports Gymnasium Env and SB3 VecEnv."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    is_vec = hasattr(env, 'num_envs') and hasattr(env, 'env_method')
    reset_result = env.reset()
    obs = reset_result[0] if (not is_vec and isinstance(reset_result, tuple)) else reset_result
    rows, done, step = [], False, 0

    while not done and (max_steps is None or step < max_steps):
        flat = flatten_observation(obs[0] if is_vec else obs)
        action, _ = model.predict(obs, deterministic=deterministic)
        if is_vec:
            next_obs, rewards, dones, infos = env.step(action)
            reward = float(np.asarray(rewards).reshape(-1)[0])
            done = bool(np.asarray(dones).reshape(-1)[0])
            info = infos[0] if infos else {}
            action_row = np.asarray(action).reshape(-1)
            obs = next_obs
        else:
            result = env.step(action)
            if len(result) == 5:
                next_obs, reward, terminated, truncated, info = result
                done = bool(terminated or truncated)
            else:
                next_obs, reward, done, info = result
            reward = float(reward)
            action_row = np.asarray(action).reshape(-1)
            obs = next_obs

        row = {
            'episode': int(episode_id), 'step': int(step),
            'reward': reward, 'action': json.dumps(_jsonable(action_row)),
            'observation': json.dumps(_jsonable(flat)),
            'terminated_or_done': bool(done),
            'info': json.dumps(_jsonable(info), sort_keys=True),
        }
        if feature_names is not None:
            names = list(feature_names)
            if len(names) != len(flat):
                raise ValueError(f'{len(names)} feature names for {len(flat)} observation values')
            for name, value in zip(names, flat): row[f'obs::{name}'] = float(value)
        # Promote common battery/grid fields when environments expose them.
        for key in ('timestamp', 'pool_price', 'soc', 'current_soc', 'energy_flow',
                    'degradation_cost', 'grid_cash_flow', 'reward'):
            if key in info and np.isscalar(info[key]): row[key] = _jsonable(info[key])
        rows.append(row)
        step += 1

    frame = pd.DataFrame(rows)
    csv_path = out / f'{algorithm.lower()}_episode_{episode_id:03d}.csv'
    frame.to_csv(csv_path, index=False)
    summary = {
        'algorithm': algorithm.upper(), 'episode': int(episode_id),
        'steps': len(frame), 'total_recorded_reward': float(frame.reward.sum()) if len(frame) else 0.0,
        'mean_step_reward': float(frame.reward.mean()) if len(frame) else None,
        'deterministic': bool(deterministic), 'complete': bool(done),
        'record_file': csv_path.name,
    }
    (out / f'{algorithm.lower()}_episode_{episode_id:03d}.json').write_text(
        json.dumps(summary, indent=2), encoding='utf-8')
    return summary
