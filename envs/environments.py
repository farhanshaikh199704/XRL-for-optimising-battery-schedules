"""
Manuel Sage, January 2024

Environment classes
"""
from typing import Optional
import numpy as np
from gymnasium import spaces

from envs.base_envs import BatteryBaseEnv


class FreeBatteryEnv(BatteryBaseEnv):
    """
    An environment class based on gym, with a battery as a dispatched component.

    This is a single battery working on energy arbitrage.

    :param env_name: A string that represents the name of the environment.
    :param data_file: A string that represents the path to the data file.
    :param state_vars: A list that represents the state variables.
    :param storage: A dictionary that represents the storage configuration of the environment.
    :param grid: A dictionary that represents the grid configuration of the environment.
    :param resolution_h: A float that represents the resolution of the simulation (in hours). Default is 1.0.
    :param modeling_period_h: An integer that represents the modeling period (in hours). Default is 8760.
    :param tracking: A boolean that indicates whether to track the variables. Default is True.
    :param debug: A boolean that indicates whether to show debug information. Default is False.
    :param precision_level: A string that represents the precision level of the variables. Must be either 'low',
    'medium', or 'high'. Default is 'low'.
    """
    def __init__(self,
                 env_name: str,
                 data_file: str,
                 state_vars: list,
                 storage: dict,
                 grid: dict,
                 resolution_h: float = 1.0,
                 modeling_period_h: int = 8760,
                 tracking: bool = True,
                 debug: bool = False,
                 precision_level: Optional[str] = "low",
                 tft_24h: Optional[str]=None
                 ):
        """
        Initializes the FreeBatteryEnv class.

        :param env_name: A string that represents the name of the environment.
        :param data_file: A string that represents the path to the data file.
        :param state_vars: A list that represents the state variables.
        :param storage: A dictionary that represents the storage configuration of the environment.
        :param grid: A dictionary that represents the grid configuration of the environment.
        :param resolution_h: A float that represents the resolution of the simulation (in hours). Default is 1.0.
        :param modeling_period_h: An integer that represents the modeling period (in hours). Default is 8760.
        :param tracking: A boolean that indicates whether to track the variables. Default is True.
        :param debug: A boolean that indicates whether to show debug information. Default is False.
        :param precision_level: A string that represents the precision level of the variables. Must be either 'low',
        'medium', or 'high'. Default is 'low'.
        """
        super().__init__(env_name=env_name,
                         storage=storage,
                         grid=grid,
                         resolution_h=resolution_h,
                         modeling_period_h=modeling_period_h,
                         tracking=tracking,
                         precision_level=precision_level,
                         )

        self.data_file = data_file
        self.state_vars = list(state_vars)
        self.debug = debug

        reserved_names = {"soc", "pool_price", "tft_forecasts"}
        conflicts = sorted(reserved_names.intersection(self.state_vars))
        if conflicts:
            raise ValueError(f"state_vars contains reserved names: {conflicts}")
        if len(self.state_vars) != len(set(self.state_vars)):
            raise ValueError("state_vars must not contain duplicate names.")

        # TFT Forecaster
        self.tft_forecaster=None

        if tft_24h is not None:
            # Legacy runtime-forecast mode. Do not combine it with precomputed
            # TFT columns already selected in state_vars.
            if any(name.startswith("TFT_") for name in self.state_vars):
                raise ValueError(
                    "tft_24h cannot be set when state_vars already contains "
                    "precomputed TFT columns; choose one TFT feature source."
                )
            from forecasters.tft_forecaster import TFTForecaster
            self.tft_forecaster = TFTForecaster(
                checkpoint_path=tft_24h,
                csv_path=data_file
            )

        # PREPARE MAIN DATA FILE
        self.data = self._init_data(data_file=data_file,
                                    state_vars=state_vars,
                                    demand_file=None,
                                    num_wind_turbines=0,
                                    pv_capacity_mw=0)

        # DEFINE OBS SPACE
        self.observation_space = spaces.Dict(
            {
                'soc': spaces.Box(low=0, high=1, shape=(1,)),
            }
        )
        for clm in self.state_vars:  # add selected CSV columns to observation space
            low = float(self.data[clm].min())
            high = float(self.data[clm].max())
            self.observation_space[clm] = spaces.Box(
                low=low, high=high, shape=(1,), dtype=self.precision["float"]
            )
        
        # ── ADD TFT DIMS TO OBS SPACE IF ACTIVE ──────────────────
        if self.tft_forecaster is not None:
            self.observation_space["tft_forecasts"] = spaces.Box(
                low=-1000, high=2000, shape=(96,), dtype=self.precision["float"]
            )

        # DEFINE ACTION SPACE
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=self.precision['float'])

    def _reward_from_transition(self, energy_flow: float, degradation_cost: float,
                                pool_price: float) -> tuple[float, float]:
        """Shared market/reward calculation for live and simulated transitions."""
        grid_cash_flow = float(self.grid.get_grid_interaction(
            e_flow=float(energy_flow), pool_price=float(pool_price)
        ))
        reward = grid_cash_flow - float(degradation_cost)
        if not np.isfinite(reward):
            raise ValueError(f"Calculated reward is not finite: {reward}")
        return grid_cash_flow, float(reward)

    def simulate_transition(self, current_soc: float, action: float,
                            pool_price: float, avail_power: float = np.inf) -> dict:
        """Simulate one candidate action without mutating the live environment.

        The caller supplies the price explicitly. For an operational benchmark,
        pass only information available at the decision time (e.g. a forecast),
        not realised future market prices. Realised prices belong in live
        evaluation/reward calculation, not candidate optimisation.

        Returns a dict containing next_soc, energy_flow, degradation_cost,
        grid_cash_flow, and reward. No environment/storage state, counters, or
        trackers are changed.
        """
        next_soc, energy_flow, degradation_cost = self.storage.simulate_step(
            current_soc=current_soc,
            action=action,
            avail_power=avail_power,
        )
        grid_cash_flow, reward = self._reward_from_transition(
            energy_flow=energy_flow,
            degradation_cost=degradation_cost,
            pool_price=pool_price,
        )
        return {
            "next_soc": next_soc,
            "energy_flow": energy_flow,
            "degradation_cost": degradation_cost,
            "grid_cash_flow": grid_cash_flow,
            "reward": reward,
        }

    def step(self, action: np.array):
        """Apply one action to the live battery and advance the environment."""
        if self.count >= len(self.data):
            raise RuntimeError("step() called after episode termination; call reset().")

        action = np.asarray(action, dtype=self.precision["float"])
        self._action_checker(action)
        if action.shape != (1,):
            raise ValueError(f"Expected action shape (1,), got {action.shape}.")

        pool_price = float(self.data.iloc[self.count]["pool_price"])
        self.storage_flow, bat_degr_cost = self.storage.step(
            action=float(action[0]), avail_power=np.inf
        )
        e_sales, reward = self._reward_from_transition(
            energy_flow=self.storage_flow,
            degradation_cost=bat_degr_cost,
            pool_price=pool_price,
        )

        if self.debug:
            print("#####################################")
            print(f"Time-step: {self.count}")
            print(f"\tObservation: {self.obs}")
            print(f"\tAction: {action} (Battery)")
            print(f"\tStorage flow: {self.storage_flow:.3f} | ")
            print(f"\tDegradation cost: {bat_degr_cost:.3f}")
            print(f"\tGrid sales: {e_sales:.3f} | Reward: {reward:.3f}")
            print()

        if self.tracking:
            self._tracking(
                action=[round(float(x), 3) for x in action.tolist()],
                reward=round(reward, 3),
            )

        self.count += 1
        next_obs, done = self._get_obs()
        return next_obs, reward, done, False, self._get_info()

    def _get_obs(self):
        """
        Returns the observation from the current timestep.

        :return: A tuple of (observation, done).
        """
        if self.count >= self.data.shape[0]:  # Check termination
            self.env_log = self._get_episode_info()
            return self.obs, True

        row = self.data.iloc[self.count]
        obs = {
            'soc': np.array([self.storage.soc], dtype=self.precision["float"])
        }
        for i in self.state_vars:
            obs[i] = np.array([row[i]], dtype=self.precision["float"])

        if self.tft_forecaster is not None:
            forecasts = np.asarray(
                self.tft_forecaster.build_state_extension(
                    current_time_idx=self.count
                ),
                dtype=self.precision["float"]
            )
            if forecasts.shape != (96,):
                raise ValueError(
                    f"TFT state extension must have shape (96,), got {forecasts.shape}."
                )
            if not np.isfinite(forecasts).all():
                raise ValueError("TFT state extension contains NaN or infinite values.")
            obs["tft_forecasts"] = forecasts

        self.obs = obs
        return obs, False
