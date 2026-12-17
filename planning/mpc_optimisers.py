"""Rolling-horizon CEM and genetic-algorithm MPC optimisers.

Both optimisers evaluate candidate action sequences through the environment's
non-mutating ``simulate_transition`` method. They receive forecast prices from
the caller; realised future prices must never be passed to ``optimise``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional

import numpy as np


@dataclass
class MPCPlan:
    actions: np.ndarray
    predicted_return: float
    evaluations: int


class BatteryMPCBase:
    def __init__(
        self,
        env,
        horizon: int = 24,
        *,
        avail_power: float = np.inf,
        terminal_soc_target: Optional[float] = None,
        terminal_soc_penalty: float = 0.0,
        seed: int = 42,
    ):
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        if terminal_soc_penalty < 0:
            raise ValueError("terminal_soc_penalty must be non-negative")
        self.env = env
        self.horizon = int(horizon)
        self.avail_power = float(avail_power)
        self.terminal_soc_target = terminal_soc_target
        self.terminal_soc_penalty = float(terminal_soc_penalty)
        self.rng = np.random.default_rng(seed)

    def evaluate(self, actions, current_soc: float, forecast_prices) -> float:
        actions = np.asarray(actions, dtype=float)
        prices = np.asarray(forecast_prices, dtype=float)
        if actions.shape != (self.horizon,):
            raise ValueError(f"Expected {self.horizon} actions, got {actions.shape}")
        if prices.shape != (self.horizon,):
            raise ValueError(f"Expected {self.horizon} prices, got {prices.shape}")
        if not np.isfinite(actions).all() or np.any(actions < -1) or np.any(actions > 1):
            raise ValueError("Candidate actions must be finite and in [-1, 1]")
        if not np.isfinite(prices).all():
            raise ValueError("Forecast prices must be finite")

        soc = float(current_soc)
        total_reward = 0.0
        for action, price in zip(actions, prices):
            transition = self.env.simulate_transition(
                current_soc=soc,
                action=float(action),
                pool_price=float(price),
                avail_power=self.avail_power,
            )
            soc = float(transition["next_soc"])
            total_reward += float(transition["reward"])

        target = self.terminal_soc_target
        if target is not None and self.terminal_soc_penalty:
            capacity = float(self.env.storage.total_cap)
            terminal_energy_gap = abs(soc - float(target)) * capacity
            total_reward -= self.terminal_soc_penalty * terminal_energy_gap
        return float(total_reward)

    def optimise(self, current_soc: float, forecast_prices) -> MPCPlan:
        raise NotImplementedError


class CEMMPC(BatteryMPCBase):
    """Cross-Entropy Method optimiser for a continuous action sequence."""

    def __init__(
        self, env, horizon: int = 24, *, population_size: int = 64,
        iterations: int = 8, elite_fraction: float = 0.10,
        smoothing: float = 0.70, initial_std: float = 0.8, **kwargs,
    ):
        super().__init__(env, horizon, **kwargs)
        if population_size < 2 or iterations < 1:
            raise ValueError("population_size >= 2 and iterations >= 1 required")
        if not 0 < elite_fraction < 1:
            raise ValueError("elite_fraction must be between 0 and 1")
        if not 0 <= smoothing < 1:
            raise ValueError("smoothing must be in [0, 1)")
        if initial_std <= 0:
            raise ValueError("initial_std must be positive")
        self.population_size = int(population_size)
        self.iterations = int(iterations)
        self.elite_count = max(1, int(np.ceil(population_size * elite_fraction)))
        self.smoothing = float(smoothing)
        self.initial_std = float(initial_std)

    def optimise(self, current_soc: float, forecast_prices) -> MPCPlan:
        mean = np.zeros(self.horizon, dtype=float)
        std = np.full(self.horizon, self.initial_std, dtype=float)
        best_actions, best_score, evaluations = None, -np.inf, 0

        for _ in range(self.iterations):
            population = np.clip(
                self.rng.normal(mean, std, size=(self.population_size, self.horizon)),
                -1.0, 1.0,
            )
            scores = np.asarray([
                self.evaluate(candidate, current_soc, forecast_prices)
                for candidate in population
            ])
            evaluations += len(population)
            order = np.argsort(scores)[::-1]
            if scores[order[0]] > best_score:
                best_score = float(scores[order[0]])
                best_actions = population[order[0]].copy()

            elites = population[order[:self.elite_count]]
            new_mean = elites.mean(axis=0)
            new_std = np.maximum(elites.std(axis=0), 0.03)
            mean = self.smoothing * mean + (1.0 - self.smoothing) * new_mean
            std = self.smoothing * std + (1.0 - self.smoothing) * new_std

        return MPCPlan(best_actions, best_score, evaluations)


class GeneticMPC(BatteryMPCBase):
    """Genetic-algorithm optimiser for a continuous action sequence."""

    def __init__(
        self, env, horizon: int = 24, *, population_size: int = 64,
        generations: int = 8, elite_count: int = 2,
        tournament_size: int = 3, crossover_rate: float = 0.8,
        mutation_rate: float = 0.10, mutation_scale: float = 0.20,
        **kwargs,
    ):
        super().__init__(env, horizon, **kwargs)
        if population_size < 4 or generations < 1:
            raise ValueError("population_size >= 4 and generations >= 1 required")
        if not 1 <= elite_count < population_size:
            raise ValueError("elite_count must be in [1, population_size)")
        if not 2 <= tournament_size <= population_size:
            raise ValueError("tournament_size must be in [2, population_size]")
        if not 0 <= crossover_rate <= 1 or not 0 <= mutation_rate <= 1:
            raise ValueError("crossover_rate and mutation_rate must be in [0, 1]")
        if mutation_scale <= 0:
            raise ValueError("mutation_scale must be positive")
        self.population_size = int(population_size)
        self.generations = int(generations)
        self.elite_count = int(elite_count)
        self.tournament_size = int(tournament_size)
        self.crossover_rate = float(crossover_rate)
        self.mutation_rate = float(mutation_rate)
        self.mutation_scale = float(mutation_scale)

    def _select(self, population, scores):
        candidates = self.rng.integers(0, len(population), size=self.tournament_size)
        winner = candidates[np.argmax(scores[candidates])]
        return population[winner]

    def optimise(self, current_soc: float, forecast_prices) -> MPCPlan:
        population = self.rng.uniform(-1.0, 1.0, (self.population_size, self.horizon))
        best_actions, best_score, evaluations = None, -np.inf, 0

        for _ in range(self.generations):
            scores = np.asarray([
                self.evaluate(candidate, current_soc, forecast_prices)
                for candidate in population
            ])
            evaluations += len(population)
            order = np.argsort(scores)[::-1]
            if scores[order[0]] > best_score:
                best_score = float(scores[order[0]])
                best_actions = population[order[0]].copy()

            next_population = [population[i].copy() for i in order[:self.elite_count]]
            while len(next_population) < self.population_size:
                parent_a = self._select(population, scores)
                parent_b = self._select(population, scores)
                child = parent_a.copy()
                if self.rng.random() < self.crossover_rate:
                    mask = self.rng.random(self.horizon) < 0.5
                    child[mask] = parent_b[mask]
                mutation_mask = self.rng.random(self.horizon) < self.mutation_rate
                child[mutation_mask] += self.rng.normal(
                    0.0, self.mutation_scale, int(mutation_mask.sum())
                )
                next_population.append(np.clip(child, -1.0, 1.0))
            population = np.asarray(next_population)

        return MPCPlan(best_actions, best_score, evaluations)


def run_rolling_mpc(env, optimiser, forecast_provider, *, max_steps=None):
    """Run one complete rolling MPC episode on an already-reset environment.

    The provider supplies forecasts at each current decision timestamp. The
    optimiser sees only the forecast P50 vector; the live environment applies
    the selected first action and calculates reward using the realised current
    pool price. No future realised prices are read by this function.
    """
    if max_steps is None:
        max_steps = len(env.data) - env.count
    rewards, records = [], []
    done = False
    while not done and len(rewards) < max_steps:
        row = env.data.iloc[env.count]
        decision_time = row["timestamp"]
        horizon = forecast_provider.get_horizon(
            decision_time, horizon=optimiser.horizon
        )
        current_soc = float(env.storage.soc)
        plan = optimiser.optimise(current_soc, horizon.values["p50"])
        action = float(plan.actions[0])
        _, reward, done, truncated, _ = env.step(np.asarray([action]))
        rewards.append(float(reward))
        records.append({
            "timestamp": decision_time,
            "action": action,
            "predicted_horizon_return": plan.predicted_return,
            "optimiser_evaluations": plan.evaluations,
            "tft_forecast_hours": int(horizon.is_tft.sum()),
            "fallback_forecast_hours": int(horizon.fallback_mask.sum()),
            "forecast_source_dates": "|".join(horizon.source_delivery_dates),
            "realised_reward": float(reward),
        })
        if truncated:
            break
    return records, np.asarray(rewards, dtype=float)
