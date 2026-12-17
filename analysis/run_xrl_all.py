"""
Run Q1 and Q2 for the nine trained German battery model groups.

Run from the repository root:
    python -m analysis.run_xrl_all --split test --episodes 1

This script does not train models and does not modify benchmark outputs.
It reuses the saved best_model/VecNormalize pairs and writes to xrl_results/all_models.
Q3 is deliberately not enabled here: the current run_xrl.py passes a
forecast_start_offset argument that is not accepted by the installed
battery_xrl_components Q3 helper. Q3 needs the paired same-state implementation
before it is safe to run.
"""
from __future__ import annotations

import argparse
import copy
import importlib
from pathlib import Path
from types import SimpleNamespace

from envs import env_params
from analysis import run_xrl


ROOT = Path(__file__).resolve().parents[1]

# Each entry maps a trained experiment directory to the exact environment
# schema used by that checkpoint. The run names below are from the checkpoint
# inventory supplied for this project.
EXPERIMENTS = [
    # DQN: baseline, TFT, TFT + classifier
    ("DQN", "main.run_dqn", env_params.de_bat_baseline,
     "log/de_bat_baseline/dqn/run/dqn_baseline_5runs_20ep"),
    ("DQN", "main.run_dqn", env_params.de_bat_tft,
     "log/de_bat_tft/dqn/run/dqn_tft_5runs_20ep"),
    ("DQN", "main.run_dqn", env_params.de_bat_tft_classifier,
     "log/de_bat_tft_classifier/dqn/run/dqn_tft_classifier_5runs_20ep"),

    # PPO: baseline, TFT, TFT + classifier (119D)
    ("PPO", "main.run_ppo_baseline_tuned_epochs10", env_params.de_bat_ppo,
     "log/de_bat_ppo/ppo/run/ppo_baseline_tuned_epochs10_v1"),
    ("PPO", "main.run_ppo_tft_tuned_epochs10", env_params.de_bat_ppo_tft,
     "log/de_bat_ppo_tft/ppo/run/ppo_tft_tuned_epochs10_v1"),
    ("PPO", "main.run_ppo_119d_tuned_epochs10", env_params.de_bat_ppo_tft_classifier,
     "log/de_bat_ppo_tft_classifier/ppo/run/ppo_119d_tuned_epochs10_v1"),

    # SAC: baseline, TFT, TFT + classifier (119D)
    ("SAC", "main.run_sac", env_params.de_bat_sac,
     "log/de_bat_sac/sac/run/sac_baseline_5runs_20ep"),
    ("SAC", "main.run_sac", env_params.de_bat_sac_tft,
     "log/de_bat_sac_tft/sac/run/sac_tft_5runs_20ep"),
    ("SAC", "main.run_sac", env_params.de_bat_sac_tft_classifier,
     "log/de_bat_sac_tft/sac/run/sac-119D"),
]


def make_config(module_name: str, environment: dict, experiment_dir: str):
    module = importlib.import_module(module_name)
    required = ("ENV", "EXP_PARAMS", "RL_PARAMS", "DISCRETE_ACTIONS")
    missing = [key for key in required if not hasattr(module, key)]
    if missing:
        raise AttributeError(f"{module_name} is missing: {missing}")

    # Keep model-specific algorithm parameters from the actual training module,
    # but bind the environment schema and run directory to the trained batch.
    return SimpleNamespace(
        ENV=module.ENV,
        ENV_KWARGS=copy.deepcopy(environment),
        EXP_PARAMS=copy.deepcopy(module.EXP_PARAMS),
        RL_PARAMS=copy.deepcopy(module.RL_PARAMS),
        DISCRETE_ACTIONS=copy.deepcopy(module.DISCRETE_ACTIONS),
        SAVE_PATH=str(ROOT / experiment_dir),
        get_rl_env_config=env_params.get_rl_env_config,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("test", "validation"), default="test")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--runs", type=int, nargs="*", default=None,
                        help="Optional run indices, e.g. --runs 0 1 2 3 4")
    parser.add_argument("--output-dir", default="xrl_results/all_models")
    parser.add_argument("--max-q1-rows", type=int, default=2000)
    parser.add_argument("--q1-seed", type=int, default=22)
    parser.add_argument("--stochastic", action="store_true")
    args = parser.parse_args()

    if args.episodes < 1:
        parser.error("--episodes must be >= 1")

    failures = []
    completed = 0

    # Adapt the arguments expected by the existing per-run analysis function.
    runner_args = SimpleNamespace(
        split=args.split,
        episodes=args.episodes,
        runs=args.runs,
        output_dir=args.output_dir,
        max_q1_rows=args.max_q1_rows,
        q1_seed=args.q1_seed,
        deterministic=not args.stochastic,
        forecast_start_offset=None,  # Q3 deliberately not called by this version
    )

    for algorithm, module_name, environment, experiment_dir in EXPERIMENTS:
        config_name = environment["env_name"]
        print(f"\n=== {algorithm}: {config_name} ===")
        try:
            config = make_config(module_name, environment, experiment_dir)
            run_dirs = run_xrl._discover_run_dirs(config.SAVE_PATH, args.runs)
            if not run_dirs:
                raise FileNotFoundError(
                    f"No run_# folders with checkpoints found in {config.SAVE_PATH}"
                )
        except Exception as exc:
            print(f"[SKIP CONFIG] {config_name}: {exc}")
            failures.append((config_name, str(exc)))
            continue

        algorithm_key = algorithm.lower()
        for run_dir in run_dirs:
            try:
                ok = run_xrl._analyse_one(
                    algorithm_key, config, run_dir, runner_args
                )
                completed += int(bool(ok))
            except Exception as exc:
                print(f"[FAILED] {config_name}/{run_dir.name}: {exc}")
                failures.append((f"{config_name}/{run_dir.name}", str(exc)))
                continue

    print(f"\nFinished: {completed} run(s) analysed; {len(failures)} skipped/failed.")
    if failures:
        print("\nFailures:")
        for name, reason in failures:
            print(f" - {name}: {reason}")
    return 0 if completed else 2


if __name__ == "__main__":
    raise SystemExit(main())
