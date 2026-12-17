"""Integration tests requiring the project's declared Gymnasium dependency."""
import numpy as np
import pytest

pytest.importorskip("gymnasium")

from envs.environments import FreeBatteryEnv
from envs.env_params import de_bat_tft, get_rl_env_config
from forecasters.causal_forecast_provider import CausalTFTForecastProvider
from planning.mpc_optimisers import CEMMPC, GeneticMPC, run_rolling_mpc


@pytest.mark.parametrize(
    "optimiser_cls, optimiser_kwargs",
    [
        (CEMMPC, {"population_size": 8, "iterations": 2}),
        (GeneticMPC, {"population_size": 8, "generations": 2}),
    ],
)
def test_rolling_mpc_against_real_battery_environment(optimiser_cls, optimiser_kwargs):
    config = get_rl_env_config(de_bat_tft, "validation")
    env = FreeBatteryEnv(**config, tracking=True)
    provider = CausalTFTForecastProvider.from_csv(config["data_file"])

    env.reset(seed=17)
    current_soc = float(env.storage.soc)
    starting_count = env.storage.count
    starting_tracker_length = len(env.storage.socs)

    decision_time = env.data.iloc[0]["timestamp"]
    first_obs, _ = env.reset(seed=17)
    assert "timestamp" not in first_obs  # timestamp is internal metadata only
    forecast = provider.get_horizon(decision_time, horizon=24)
    env.simulate_transition(
        current_soc=current_soc,
        action=-0.5,
        pool_price=float(forecast.values["p50"][0]),
    )

    # Candidate simulation must not mutate live battery state or trackers.
    assert float(env.storage.soc) == current_soc
    assert env.storage.count == starting_count
    assert len(env.storage.socs) == starting_tracker_length

    # Shared simulation and live step must agree at the realised current price.
    current_price = float(env.data.iloc[0]["pool_price"])
    predicted = env.simulate_transition(current_soc, -0.5, current_price)
    _, actual_reward, _, _, _ = env.step(np.asarray([-0.5], dtype=np.float32))
    assert np.isclose(predicted["reward"], actual_reward, rtol=1e-6, atol=1e-5)

    env.reset(seed=17)
    optimiser = optimiser_cls(env, horizon=24, seed=17, **optimiser_kwargs)
    records, rewards = run_rolling_mpc(env, optimiser, provider, max_steps=4)

    assert len(records) == 4
    assert rewards.shape == (4,)
    assert all(-1.0 <= record["action"] <= 1.0 for record in records)
    assert all(record["optimiser_evaluations"] > 0 for record in records)
    assert all(np.isfinite(rewards))
    assert env.storage.count == 4
