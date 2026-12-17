"""Record one episode from a single-environment Stable-Baselines3 VecEnv."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

def _episode_info(env):
    # SB3 VecEnv.env_method traverses wrappers and calls the underlying Gymnasium env.
    result = env.env_method("return_episode_info")
    if not result:
        raise RuntimeError("The environment returned no episode-tracking payload.")
    return result[0] or {}

def record_vec_episode(model, vec_env, output_dir, *, feature_names=None,
                       pool_prices=None, timestamps=None, deterministic=True):
    """Record policy inputs/actions/rewards and tracked battery economics.

    `feature_names` must be in the actual FlattenObservation order. Observations
    saved in the CSV are post-VecNormalize policy inputs, exactly as passed to
    model.predict. `pool_prices` and `timestamps`, if supplied, must start at
    the first decision step of this evaluation episode.
    """
    if getattr(vec_env, "num_envs", 1) != 1:
        raise ValueError("Use num_envs=1 to preserve chronological episode tracking.")
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    obs = vec_env.reset()
    rows = []; done = np.array([False]); step = 0
    while not bool(done[0]):
        policy_obs = np.asarray(obs, dtype=np.float32)
        if policy_obs.ndim != 2 or policy_obs.shape[0] != 1:
            raise ValueError(f"Expected policy observation shape (1,n); got {policy_obs.shape}.")
        if feature_names is not None and len(feature_names) != policy_obs.shape[1]:
            raise ValueError("Feature-name count does not match policy observation dimension.")
        action, _ = model.predict(obs, deterministic=deterministic)
        next_obs, rewards, dones, infos = vec_env.step(action)
        info = infos[0] if infos else {}
        row = {
            "step": step, "reward": float(np.asarray(rewards).reshape(-1)[0]),
            "action_policy": json.dumps(np.asarray(action).reshape(-1).tolist()),
            "observation": json.dumps(policy_obs[0].tolist()),
            "terminated_or_done": bool(np.asarray(dones).reshape(-1)[0]),
        }
        if feature_names is not None:
            row.update({f"obs::{name}": float(value) for name, value in zip(feature_names, policy_obs[0])})
        if "actions" in info: row["environment_action"] = json.dumps(info["actions"])
        if pool_prices is not None:
            if step >= len(pool_prices): raise ValueError("Price series is shorter than the episode.")
            row["pool_price"] = float(pool_prices[step])
        if timestamps is not None:
            if step >= len(timestamps): raise ValueError("Timestamp series is shorter than the episode.")
            row["timestamp"] = str(timestamps[step])
        rows.append(row); obs = next_obs; done = np.asarray(dones).reshape(-1); step += 1

    frame = pd.DataFrame(rows)
    tracked = _episode_info(vec_env)
    mapping = {"socs": "soc", "bes_energy_flows": "energy_flow",
               "degr_costs": "degradation_cost", "rewards": "tracked_reward",
               "actions": "tracked_action"}
    for source, target in mapping.items():
        values = tracked.get(source)
        if values is not None and len(values) == len(frame):
            frame[target] = values
    if "degradation_cost" in frame:
        frame["grid_cash_flow"] = frame["reward"] + frame["degradation_cost"]
    frame["cumulative_reward"] = frame["reward"].cumsum()
    frame.to_csv(out / "step_recording.csv", index=False)
    (out / "episode_info.json").write_text(
        json.dumps(tracked, indent=2, default=lambda x: np.asarray(x).tolist()), encoding="utf-8")
    summary = {
        "steps": len(frame), "total_reward": float(frame.reward.sum()),
        "mean_step_reward": float(frame.reward.mean()),
        "observation_dimension": len(json.loads(frame.iloc[0].observation)),
        "observations_are_policy_inputs": True, "tracked_fields": sorted(tracked),
        "tracking_series_aligned": {
            target: (source in tracked and len(tracked[source]) == len(frame))
            for source, target in mapping.items()
        },
    }
    (out / "recording_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return frame, tracked, summary
