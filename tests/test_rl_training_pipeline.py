import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces

from train.train import count_dataset_rows, train_rl_agent


class TinyCSVEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, data_file, **kwargs):
        super().__init__()
        self.rows = len(pd.read_csv(data_file))
        self.count = 0
        self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(-10.0, 10.0, shape=(2,), dtype=np.float32)
        self.tracking = False
        self.rewards = []

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.count = 0
        self.rewards = []
        return np.zeros(2, dtype=np.float32), {}

    def step(self, action):
        self.count += 1
        reward = float(1.0 - np.square(np.asarray(action)).mean())
        self.rewards.append(reward)
        terminated = self.count >= self.rows
        return np.zeros(2, dtype=np.float32), reward, terminated, False, {}

    def start_tracking(self):
        self.tracking = True

    def return_episode_info(self):
        return {"rewards": self.rewards}


def _csv(path, rows):
    pd.DataFrame({"pool_price": np.arange(rows, dtype=float)}).to_csv(path, index=False)
    return str(path)


def test_count_dataset_rows(tmp_path):
    path = _csv(tmp_path / "train.csv", 9)
    assert count_dataset_rows(path) == 9


def test_training_requires_separate_validation_file(tmp_path):
    train_path = _csv(tmp_path / "train.csv", 8)
    params = {
        "n_episodes": 1,
        "seed": 7,
        "flatten_obs": True,
        "norm_obs": True,
        "norm_reward": True,
        "eval_while_training": True,
        "eval_freq": 4,
        "perfect_forecasts": None,
        "forecasts": None,
    }
    rl = {
        "policy": "MlpPolicy",
        "n_steps": 4,
        "batch_size": 4,
        "n_epochs": 1,
        "gamma": 0.99,
        "learning_rate": 1e-3,
    }
    try:
        train_rl_agent(
            agent="ppo", run=0, path=None, exp_params=params,
            env_id=TinyCSVEnv,
            env_kwargs={"data_file": train_path},
            validation_env_kwargs={"data_file": train_path},
            rl_params=rl,
        )
    except ValueError as exc:
        assert "must differ" in str(exc)
    else:
        raise AssertionError("Expected train/validation overlap to be rejected")


def test_short_ppo_training_uses_distinct_validation_and_saves_best(tmp_path):
    train_path = _csv(tmp_path / "train.csv", 8)
    val_path = _csv(tmp_path / "validation.csv", 5)
    params = {
        "n_episodes": 1,
        "seed": 7,
        "flatten_obs": True,
        "norm_obs": True,
        "norm_reward": True,
        "eval_while_training": True,
        "eval_freq": 4,
        "perfect_forecasts": None,
        "forecasts": None,
    }
    rl = {
        "policy": "MlpPolicy",
        "n_steps": 4,
        "batch_size": 4,
        "n_epochs": 1,
        "gamma": 0.99,
        "learning_rate": 1e-3,
    }
    result = train_rl_agent(
        agent="ppo", run=0, path=str(tmp_path / "out"), exp_params=params,
        env_id=TinyCSVEnv,
        env_kwargs={"data_file": train_path},
        validation_env_kwargs={"data_file": val_path},
        rl_params=rl,
    )
    run_dir = tmp_path / "out" / "run_0"
    assert result["training_rows"] == 8
    assert result["validation_rows"] == 5
    assert result["total_timesteps"] == 8
    assert (run_dir / "model_final.zip").is_file()
    assert (run_dir / "vecnormalize_final.pkl").is_file()
    assert (run_dir / "best_model.zip").is_file()
    assert (run_dir / "vecnormalize_best.pkl").is_file()
    assert (run_dir / "validation_output.json").is_file()


def test_sac_is_registered_in_shared_training_loop():
    from stable_baselines3 import SAC
    from train.train import AGENTS
    assert AGENTS['sac'] is SAC
