"""Run the battery XRL analyses on saved Stable-Baselines3 checkpoints.

Run from the repository root, for example:
python -m analysis.run_xrl --algorithm all --split test \\
  --dqn-config main.run_dqn_tft \\
  --ppo-config main.run_ppo_tft_tuned \\
  --sac-config main.run_sac_tft

A configuration module must expose the same objects as the training entry
point: ENV, ENV_KWARGS, EXP_PARAMS, RL_PARAMS, DISCRETE_ACTIONS, SAVE_PATH,
and get_rl_env_config. The module's SAVE_PATH is the experiment directory
containing run_0, run_1, ... . Incompatible checkpoints are skipped.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from stable_baselines3 import DQN, PPO, SAC
from stable_baselines3.common.vec_env import VecNormalize

from train.train import _make_vec_env
from train.cli import configure_xrl_cli
from analysis.explainability import (
    feature_names_from_state_vars,
    DQNActionExplainer,
    PPOPolicyExplainer,
    SACPolicyExplainer,
    TemporalPnLAnalyzer,
    record_vec_episode,
    PerfectForecastPolicyCounterfactual,
)

AGENT_CLASSES = {"dqn": DQN, "ppo": PPO, "sac": SAC}
EXPLAINERS = {
    "dqn": DQNActionExplainer,
    "ppo": PPOPolicyExplainer,
    "sac": SACPolicyExplainer,
}


def _load_config(module_name: str):
    if not module_name:
        raise ValueError("No experiment configuration module supplied.")
    module = importlib.import_module(module_name)
    required = ("ENV", "ENV_KWARGS", "EXP_PARAMS", "RL_PARAMS",
                "DISCRETE_ACTIONS", "SAVE_PATH", "get_rl_env_config")
    missing = [name for name in required if not hasattr(module, name)]
    if missing:
        raise AttributeError(f"{module_name} is missing configuration fields: {missing}")
    return module


def _discover_run_dirs(experiment_dir: str, selected_runs: list[int] | None):
    root = Path(experiment_dir)
    if not root.exists():
        raise FileNotFoundError(f"Experiment directory does not exist: {root}")
    run_dirs = sorted(
        (p for p in root.glob("run_*") if p.is_dir()),
        key=lambda p: int(p.name.split("_")[-1]) if p.name.split("_")[-1].isdigit() else 10**9,
    )
    if selected_runs is not None:
        wanted = set(selected_runs)
        run_dirs = [p for p in run_dirs
                    if p.name.startswith("run_") and p.name[4:].isdigit()
                    and int(p.name[4:]) in wanted]
    return run_dirs


def _checkpoint_pair(run_dir: Path):
    # Best-validation checkpoint is preferred, with its matching statistics.
    pairs = (
        ("best_model.zip", "vecnormalize_best.pkl"),
        ("model_final.zip", "vecnormalize_final.pkl"),
    )
    for model_name, norm_name in pairs:
        model_path, norm_path = run_dir / model_name, run_dir / norm_name
        if model_path.is_file() and norm_path.is_file():
            return model_path, norm_path, model_name
    raise FileNotFoundError(
        f"No complete model/VecNormalize pair in {run_dir}; "
        "expected best_model.zip + vecnormalize_best.pkl or "
        "model_final.zip + vecnormalize_final.pkl."
    )


def _get_features(config):
    state_vars = config.ENV_KWARGS.get("state_vars")
    if not state_vars:
        raise ValueError("ENV_KWARGS['state_vars'] is missing or empty.")
    return feature_names_from_state_vars(state_vars, include_soc=True)


def _make_eval_env(config, split: str, run_dir: Path):
    env_kwargs = config.get_rl_env_config(config.ENV_KWARGS, split=split)
    # Match the original training wrappers, flattening and observation normalisation.
    env = _make_vec_env(
        config.ENV, env_kwargs, path=None, exp_params=config.EXP_PARAMS,
        discrete_actions=config.DISCRETE_ACTIONS,
        gamma=float(config.RL_PARAMS["gamma"]),
        tracking=True, norm_reward=False,
    )
    return env, env_kwargs


def _run_q1(algorithm, model, frame, feature_names, out_dir, max_rows, seed):
    observations = np.stack(
        [np.asarray(json.loads(value), dtype=np.float32)
         for value in frame["observation"]]
    )
    if algorithm == "dqn":
        labels = None
        explainer = DQNActionExplainer(
            model, feature_names, action_labels=labels,
            max_observations=max_rows, random_state=seed,
        )
    else:
        explainer = EXPLAINERS[algorithm](
            model, feature_names, max_observations=max_rows, random_state=seed,
        )
    result = explainer.explain(observations)
    result.to_csv(out_dir / "q1_policy_sensitivity.csv", index=False)
    return result


def _run_q3(config, model, feature_names, env_kwargs, out_dir,
            deterministic, forecast_start_offset, split):
    if split != "test":
        raise ValueError("Q3 is reserved for the held-out test split in this runner.")
    if forecast_start_offset is None:
        raise ValueError("Q3 skipped: --forecast-start-offset was not supplied.")
    required = {
        f"{group}_h{h:02d}"
        for group in ("TFT_p10", "TFT_p50", "TFT_p90", "TFT_uncertainty")
        for h in range(24)
    }
    missing = sorted(required - set(feature_names))
    if missing:
        raise ValueError("Q3 incompatible: checkpoint observation has no complete TFT feature groups.")

    data_path = env_kwargs.get("data_file")
    if not data_path or not Path(data_path).is_file():
        raise FileNotFoundError(f"Cannot locate test data file: {data_path}")
    test_data = pd.read_csv(data_path)
    if "pool_price" not in test_data:
        raise ValueError("Test dataset does not contain pool_price.")
    prices = test_data["pool_price"].to_numpy(dtype=np.float32)

    def factory():
        env, _ = _make_eval_env(config, split, Path("."))
        return env

    counterfactual = PerfectForecastPolicyCounterfactual(
        model, factory, feature_names,
        forecast_start_offset=forecast_start_offset,
        deterministic=deterministic,
    )
    # Current Q3 helper requires a full 24-hour realised-price horizon at every\n    # decision step. Until the terminal-horizon handling is extended, skip it\n    # rather than silently padding or misaligning the final 23 steps.\n    if len(prices) < 24:\n        raise ValueError("Q3 incompatible: test price series is shorter than 24 steps.")\n    paired, summary = counterfactual.compare(prices)
    paired.to_csv(out_dir / "q3_forecast_counterfactual.csv", index=False)
    (out_dir / "q3_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def _analyse_one(algorithm: str, config, run_dir: Path, args):
    print(f"\n[{algorithm.upper()}] {run_dir.name}")
    model_path, norm_path, checkpoint_name = _checkpoint_pair(run_dir)
    env, env_kwargs = _make_eval_env(config, args.split, run_dir)
    out_dir = Path(args.output_dir) / algorithm / run_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Attach exact checkpoint-specific observation statistics.
        env = VecNormalize.load(str(norm_path), env.venv)
        env.training = False
        env.norm_reward = False

        model = AGENT_CLASSES[algorithm].load(str(model_path), env=env)
        model_dim = int(np.prod(model.observation_space.shape))
        env_dim = int(np.prod(env.observation_space.shape))
        if model_dim != env_dim:
            raise ValueError(
                f"Observation mismatch: checkpoint={model_dim}D, test environment={env_dim}D."
            )
        feature_names = _get_features(config)
        if len(feature_names) != env_dim:
            raise ValueError(
                f"Feature schema has {len(feature_names)} names but environment is {env_dim}D."
            )

        metadata = {
            "algorithm": algorithm,
            "run": run_dir.name,
            "checkpoint": str(model_path),
            "normalization": str(norm_path),
            "checkpoint_type": checkpoint_name,
            "split": args.split,
            "observation_dimension": env_dim,
            "feature_names": feature_names,
            "deterministic": args.deterministic,
        }
        (out_dir / "run_metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )

        for episode in range(args.episodes):
            episode_dir = out_dir / f"episode_{episode:02d}"
            # Each episode gets a fresh environment with the exact same frozen
            # VecNormalize statistics. Avoid reusing a VecEnv after auto-reset.
            if episode > 0:
                env.close()
                env, _ = _make_eval_env(config, args.split, run_dir)
                env = VecNormalize.load(str(norm_path), env.venv)
                env.training = False
                env.norm_reward = False
                model.set_env(env)

            frame, episode_info, record_summary = record_vec_episode(
                model, env, episode_dir,
                feature_names=feature_names,
                deterministic=args.deterministic,
            )
            q1 = _run_q1(
                algorithm, model, frame, feature_names, episode_dir,
                args.max_q1_rows, args.q1_seed,
            )
            q2_summary = TemporalPnLAnalyzer(frame).save(episode_dir / "q2")
            (episode_dir / "xrl_episode_summary.json").write_text(
                json.dumps({
                    "recording": record_summary,
                    "q1_top_features": q1.head(10).to_dict(orient="records"),
                    "q2": q2_summary,
                }, indent=2, default=str), encoding="utf-8"
            )
            print(
                f"  Episode {episode}: {record_summary['steps']} steps, "
                f"reward={record_summary['total_reward']:.3f}; "
                f"Q1/Q2 saved."
            )

        # Q3 is intentionally opt-in and only runs for a verified TFT schema.
        if args.forecast_start_offset is not None:
            _run_q3(
                config, model, feature_names, env_kwargs, out_dir,
                args.deterministic, args.forecast_start_offset, args.split,
            )
            print("  Q3 counterfactual saved.")
        else:
            print("  Q3 skipped (no --forecast-start-offset supplied).")
        return True
    finally:
        env.close()


def main(argv=None):
    args = configure_xrl_cli(argv)
    chosen = ("dqn", "ppo", "sac") if args.algorithm == "all" else (args.algorithm,)
    config_modules = {
        "dqn": args.dqn_config,
        "ppo": args.ppo_config,
        "sac": args.sac_config,
    }
    failures = []
    completed = 0

    for algorithm in chosen:
        module_name = config_modules[algorithm]
        if not module_name:
            print(f"[SKIP] {algorithm.upper()}: no --{algorithm}-config supplied.")
            continue
        try:
            config = _load_config(module_name)
            run_dirs = _discover_run_dirs(config.SAVE_PATH, args.runs)
            if not run_dirs:
                print(f"[SKIP] {algorithm.upper()}: no matching run directories in {config.SAVE_PATH}.")
                continue
        except Exception as exc:
            print(f"[SKIP] {algorithm.upper()}: cannot initialise configuration: {exc}")
            failures.append((algorithm, str(exc)))
            continue

        for run_dir in run_dirs:
            try:
                ok = _analyse_one(algorithm, config, run_dir, args)
                completed += int(ok)
            except Exception as exc:
                print(f"[SKIP] {algorithm.upper()} {run_dir.name}: {exc}")
                failures.append((f"{algorithm}/{run_dir.name}", str(exc)))
                traceback.print_exc()
                continue

    print(f"\nXRL finished: {completed} run(s) analysed; {len(failures)} skipped/failed.")
    if completed == 0:
        print("No compatible checkpoints were analysed. Check config modules, run paths, "
              "model/VecNormalize pairs and observation dimensions.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
