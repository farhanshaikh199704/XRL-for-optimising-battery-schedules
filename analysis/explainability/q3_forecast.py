"""Q3: paired fixed-policy forecast-input counterfactual for TFT observations."""
import numpy as np
import pandas as pd

class PerfectForecastPolicyCounterfactual:
    """Replace forecast quantiles with realised prices using an explicit time offset.

    `forecast_start_offset` is mandatory: 0 means h00 is the price at decision
    time t; 1 means h00 is the next hourly interval t+1. Establish this convention
    from the TFT feature-generation pipeline before running the analysis.
    """
    GROUPS = ("TFT_p10", "TFT_p50", "TFT_p90", "TFT_uncertainty")

    def __init__(self, model, vec_env_factory, feature_names, *,
                 forecast_start_offset=None, deterministic=True):
        if forecast_start_offset not in (0, 1):
            raise ValueError("Set forecast_start_offset explicitly to 0 or 1 after verifying TFT alignment.")
        self.model = model; self.vec_env_factory = vec_env_factory
        self.feature_names = list(feature_names)
        self.forecast_start_offset = int(forecast_start_offset)
        self.deterministic = deterministic
        self.indices = {}
        for group in self.GROUPS:
            names = [f"{group}_h{h:02d}" for h in range(24)]
            missing = [name for name in names if name not in self.feature_names]
            if missing: raise ValueError(f"Missing TFT features: {missing[:3]}")
            self.indices[group] = [self.feature_names.index(name) for name in names]

    def _modify(self, env, obs, t, prices):
        vecnorm = env if hasattr(env, "unnormalize_obs") and hasattr(env, "normalize_obs") else None
        raw = vecnorm.unnormalize_obs(obs) if vecnorm is not None else np.array(obs, copy=True)
        raw = np.asarray(raw, dtype=np.float32).copy()
        start = t + self.forecast_start_offset
        future = np.asarray(prices[start:start + 24], dtype=np.float32)
        if len(future) != 24:
            raise ValueError(f"Insufficient realised prices for 24 forecast horizons at decision step {t}.")
        for group in ("TFT_p10", "TFT_p50", "TFT_p90"):
            raw[0, self.indices[group]] = future
        raw[0, self.indices["TFT_uncertainty"]] = 0.0
        return vecnorm.normalize_obs(raw) if vecnorm is not None else raw

    def _rollout(self, prices, perfect):
        env = self.vec_env_factory()
        if getattr(env, "num_envs", 1) != 1:
            env.close()
            raise ValueError("Counterfactual evaluation requires num_envs=1.")
        obs = env.reset(); done = np.array([False]); rows = []; t = 0
        try:
            while not bool(done[0]):
                policy_obs = self._modify(env, obs, t, prices) if perfect else obs
                action, _ = self.model.predict(policy_obs, deterministic=self.deterministic)
                next_obs, reward, dones, infos = env.step(action)
                rows.append({"step": t, "reward": float(np.asarray(reward).reshape(-1)[0]),
                             "action": np.asarray(action).reshape(-1).tolist()})
                obs = next_obs; done = np.asarray(dones).reshape(-1); t += 1
        finally:
            env.close()
        frame = pd.DataFrame(rows)
        return frame, float(frame.reward.sum()) if len(frame) else 0.0

    def compare(self, realised_prices):
        prices = np.asarray(realised_prices, dtype=np.float32).reshape(-1)
        if not np.isfinite(prices).all(): raise ValueError("Realised prices must be finite.")
        actual, reward_actual = self._rollout(prices, False)
        counterfactual, reward_cf = self._rollout(prices, True)
        if len(actual) != len(counterfactual):
            raise RuntimeError("Paired rollouts have different lengths; do not compare unpaired episodes.")
        paired = pd.DataFrame({
            "step": actual.step,
            "reward_forecast_policy": actual.reward,
            "reward_perfect_forecast_input_policy": counterfactual.reward,
            "reward_difference": counterfactual.reward - actual.reward,
            "action_forecast_policy": actual.action.map(str),
            "action_perfect_forecast_input_policy": counterfactual.action.map(str),
        })
        summary = {
            "forecast_policy_total_reward": reward_actual,
            "perfect_forecast_input_policy_total_reward": reward_cf,
            "reward_difference": reward_cf - reward_actual,
            "paired_steps": len(paired),
            "action_change_fraction": float(np.mean(
                paired.action_forecast_policy != paired.action_perfect_forecast_input_policy)),
            "forecast_start_offset": self.forecast_start_offset,
            "counterfactual": "Frozen policy; realised prices substituted into TFT p10/p50/p90; uncertainty set to zero; classifier probabilities retained.",
        }
        return paired, summary
