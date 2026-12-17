import unittest
import numpy as np

from planning.mpc_optimisers import CEMMPC, GeneticMPC


class FakeStorage:
    total_cap = 10.0


class FakeEnv:
    storage = FakeStorage()

    def simulate_transition(self, current_soc, action, pool_price, avail_power=np.inf):
        # Simple deterministic battery/reward stand-in for optimiser unit tests.
        next_soc = float(np.clip(current_soc - 0.05 * action, 0.1, 0.9))
        energy_flow = action * 2.0
        return {
            "next_soc": next_soc,
            "energy_flow": energy_flow,
            "degradation_cost": 0.0,
            "grid_cash_flow": energy_flow * pool_price,
            "reward": energy_flow * pool_price,
        }


class TestMPCOptimisers(unittest.TestCase):
    def setUp(self):
        self.env = FakeEnv()
        self.prices = np.array([20.0, 25.0, 30.0, 15.0] * 6)

    def test_cem_returns_bounded_plan(self):
        opt = CEMMPC(self.env, horizon=24, population_size=12, iterations=3, seed=7)
        plan = opt.optimise(0.5, self.prices)
        self.assertEqual(plan.actions.shape, (24,))
        self.assertTrue(np.all(plan.actions >= -1) and np.all(plan.actions <= 1))
        self.assertEqual(plan.evaluations, 36)

    def test_ga_returns_bounded_plan(self):
        opt = GeneticMPC(self.env, horizon=24, population_size=12, generations=3, seed=7)
        plan = opt.optimise(0.5, self.prices)
        self.assertEqual(plan.actions.shape, (24,))
        self.assertTrue(np.all(plan.actions >= -1) and np.all(plan.actions <= 1))
        self.assertEqual(plan.evaluations, 36)

    def test_invalid_forecast_rejected(self):
        opt = CEMMPC(self.env, horizon=24, population_size=8, iterations=1)
        with self.assertRaises(ValueError):
            opt.optimise(0.5, np.zeros(23))

    def test_deterministic_seed(self):
        a = CEMMPC(self.env, population_size=10, iterations=2, seed=123)
        b = CEMMPC(self.env, population_size=10, iterations=2, seed=123)
        pa = a.optimise(0.5, self.prices)
        pb = b.optimise(0.5, self.prices)
        np.testing.assert_allclose(pa.actions, pb.actions)


if __name__ == "__main__":
    unittest.main()
