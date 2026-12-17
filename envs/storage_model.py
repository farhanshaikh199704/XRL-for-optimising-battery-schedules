import warnings
import numpy as np
from typing import Optional, Tuple, Union
from numpy.random import Generator


class BESS:
    """
    A class to model a battery energy storage system (BESS).

    :param total_cap: A float or integer that represents the total capacity of the storage (MWh).
    :param max_soc: A float that represents the maximum allowed state of charge of total capacity (fraction).
    :param min_soc: A float that represents the minimum allowed state of charge of total capacity (fraction).
    :param max_charge_rate: A float or integer that represents the maximum possible rate of charge (MW).
    :param max_discharge_rate: A float or integer that represents the maximum possible rate of discharge (MW) NEGATIVE!
    :param charge_eff: A float that represents the charging efficiency (fraction).
    :param discharge_eff: A float that represents the discharging efficiency (fraction).
    :param aux_equip_eff: An optional float that represents the efficiency of auxiliary equipment applied to charge
    and discharge cycles (fraction). Default is 1.0.
    :param self_discharge: An optional float that represents the discharge of storage, applied at every time step
    (fraction). Default is 0.0.
    :param init_strategy: An optional string that determines the initial state of charge. Must be 'min', 'max',
    'half', or 'random'. Default is 'half'.
    :param resolution_h: An optional float that represents the resolution in hours. Default is 1.0.
    :param degradation: An optional boolean that represents whether ageing is considered. Default is None.
    :param tracking: An optional boolean that represents whether to track variables in step function. Default is True.
    """
    def __init__(self,
                 total_cap: Union[int, float],
                 max_soc: float,
                 min_soc: float,
                 max_charge_rate: Union[int, float],
                 max_discharge_rate: Union[int, float],
                 charge_eff: float,
                 discharge_eff: float,
                 aux_equip_eff: float = 1.0,
                 self_discharge: float = 0.0,
                 init_strategy: str = 'half',
                 resolution_h: float = 1.0,
                 degradation=None,
                 tracking: Optional[bool] = True,
                 ):
        """
        Constructs a new BESS object.

        :param total_cap: A float or integer that represents the total capacity of the storage (MWh).
        :param max_soc: A float that represents the maximum allowed state of charge of total capacity (fraction).
        :param min_soc: A float that represents the minimum allowed state of charge of total capacity (fraction).
        :param max_charge_rate: A float or integer that represents the maximum possible rate of charge (MW).
        :param max_discharge_rate: A float or integer that represents the maximum possible rate of discharge (MW) NEGATIVE!
        :param charge_eff: A float that represents the charging efficiency (fraction).
        :param discharge_eff: A float that represents the discharging efficiency (fraction).
        :param aux_equip_eff: An optional float that represents the efficiency of auxiliary equipment applied to charge
        and discharge cycles (fraction). Default is 1.0.
        :param self_discharge: An optional float that represents the discharge of storage, applied at every time step
        (fraction). Default is 0.0.
        :param init_strategy: An optional string that determines the initial state of charge. Must be 'min', 'max',
        'half', or 'random'. Default is 'half'.
        :param resolution_h: An optional float that represents the resolution in hours. Default is 1.0.
        :param degradation: An optional boolean that represents whether ageing is considered. Default is None.
        :param tracking: An optional boolean that represents whether to track variables in step function. Default is
        True.
        """
        assert init_strategy in ['min', 'max', 'half', 'random'], \
            "init_strategy must be 'min', 'max', 'half', or 'random'."
        assert 0 <= charge_eff <= 1, "Charge efficiency must be between 0 and 1."
        assert 0 <= discharge_eff <= 1, "Discharge efficiency must be between 0 and 1."
        assert 0 <= aux_equip_eff <= 1, "Auxiliary equipment efficiency must be between 0 and 1."
        assert 0 <= self_discharge <= 1, "Self-discharge must be between 0 and 1."
        assert 0 <= min_soc <= 1, "Min SOC must be between 0 and 1."
        assert 0 <= max_soc <= 1, "Max SOC must be between 0 and 1."
        assert degradation is None, "BESS class cannot handle battery degradation."
        assert max_soc > min_soc, "Max SOC must be greater than min SOC."

        # ARGUMENTS
        self.total_cap = total_cap  # MWh
        self.max_soc = max_soc  # fraction of total capacity
        self.min_soc = min_soc  # fraction of total capacity
        self.max_charge_rate = max_charge_rate  # MW
        self.max_discharge_rate = max_discharge_rate  # MW
        self.charge_eff = charge_eff  # fraction
        self.discharge_eff = discharge_eff  # fraction
        self.aux_equip_eff = aux_equip_eff  # fraction, applied to charge & discharge
        self.self_discharge = self_discharge  # fraction, applied to every step
        self.init_strategy = init_strategy
        self.resolution_h = resolution_h  # resolution in hours
        self.degradation = degradation
        self.tracking = tracking

        self.init_soc = None
        self.soc = None

        # TRACKERS
        self.count = 0
        self.socs = []  # tracks SOCs
        self.energy_flows = []  # tracks energy flows from plant view
        self.degr_costs = []  # tracks degradation cost

    def simulate_step(self, current_soc: float, action: float,
                      avail_power: float = np.inf) -> Tuple[float, float, float]:
        """Evaluate one battery transition without changing live state or trackers.

        Args:
            current_soc: Starting SOC as a fraction of total capacity.
            action: Normalised battery command in [-1, 1] (negative charges).
            avail_power: Available charging power in MW.

        Returns:
            (next_soc, energy_flow, degradation_cost). This method is pure:
            it does not modify SOC, counters, or tracking lists.
        """
        current_soc = float(current_soc)
        action = float(action)
        avail_power = float(avail_power)
        if not np.isfinite(current_soc) or not self.min_soc <= current_soc <= self.max_soc:
            raise ValueError(f"current_soc must be finite and within [{self.min_soc}, {self.max_soc}].")
        if not np.isfinite(action) or not -1.0 <= action <= 1.0:
            raise ValueError(f"action must be finite and within [-1, 1], got {action}.")
        if np.isnan(avail_power) or avail_power < 0:
            raise ValueError("avail_power must be non-negative and not NaN.")

        # Match the live transition exactly: self-discharge occurs before dispatch.
        soc_after_self_discharge = current_soc * (1.0 - self.self_discharge)
        if action > 0.0:
            requested_energy = self.max_discharge_rate * action * self.resolution_h
            next_soc = max(
                soc_after_self_discharge - requested_energy / self.total_cap,
                self.min_soc,
            )
            energy_flow = ((soc_after_self_discharge - next_soc)
                           * self.discharge_eff * self.aux_equip_eff * self.total_cap)
        elif action < 0.0:
            charge_power = min(self.max_charge_rate * (-action), avail_power)
            available_energy = charge_power * self.resolution_h
            next_soc = min(
                soc_after_self_discharge
                + (available_energy * self.charge_eff * self.aux_equip_eff) / self.total_cap,
                self.max_soc,
            )
            efficiency = self.charge_eff * self.aux_equip_eff
            energy_flow = ((soc_after_self_discharge - next_soc)
                           * self.total_cap / efficiency)
        else:
            next_soc = soc_after_self_discharge
            energy_flow = 0.0

        degradation_cost = self._degradation_cost_for_transition(
            next_soc=next_soc, previous_soc=current_soc
        )
        return float(next_soc), float(energy_flow), float(degradation_cost)

    def _degradation_cost_for_transition(self, next_soc: float, previous_soc: float) -> float:
        """Hook for subclasses with degradation; base BESS has no degradation."""
        return 0.0

    def step(self, action: float, avail_power: float) -> Tuple[float, float]:
        """Apply one transition to the live battery and update trackers."""
        next_soc, energy_flow, degr_cost = self.simulate_step(
            current_soc=self.soc, action=action, avail_power=avail_power
        )
        self.soc = next_soc
        if self.tracking:
            self._tracking(energy_flow, degr_cost)
        self.count += 1
        return energy_flow, degr_cost

    def _soc_change(self, action: float, avail_power: float) -> float:
        """Backward-compatible mutating SOC transition helper."""
        next_soc, energy_flow, _ = self.simulate_step(
            current_soc=self.soc, action=action, avail_power=avail_power
        )
        self.soc = next_soc
        return energy_flow

    def _charge(self, rate: float, avail_power: float) -> float:
        """
        Charges the storage.

        Notes:
        - Charges with desired rate unless less power is available
        - Charges with desired rate unless less max SOC is reached
        - Efficiencies are reflected through lower SOC values after charging

        :param rate: A float that represents the charge rate in MW.
        :param avail_power: A float that represents the available power for charging in MW.
        :return: A float that represents the energy used to charge the storage.
        """
        assert rate <= 0, "Charge rate must not be positive!"
        rate = -rate  # Charge rate is negative -> make positive
        # Pick min of desired charge rate and available power, multiply by time to obtain energy
        available_energy = min(rate, avail_power) * self.resolution_h

        # Update SOC
        old_soc = self.soc
        new_soc = self.soc + (available_energy * self.charge_eff * self.aux_equip_eff) / self.total_cap
        self.soc = min(new_soc, self.max_soc)  # avoids overcharging

        # Compute effective energy flow
        energy_flow = (old_soc - self.soc) * self.total_cap / (self.charge_eff * self.aux_equip_eff)

        return energy_flow

    def _discharge(self, rate: float) -> float:
        """
        Discharges the storage.

        Notes:
        - Charges with desired rate unless min SOC is reached
        - Efficiencies are reflected through less energy flow compared to SOC reduction

        :param rate: A float that represents the discharge rate in MW (negative).
        :return: A float that represents the energy drawn from storage (as available for use).
        """
        assert rate >= 0, "Charge rate must not be negative!"

        # Update SOC, no efficiencies here
        old_soc = self.soc
        new_soc = self.soc - (rate * self.resolution_h) / self.total_cap
        self.soc = max(new_soc, self.min_soc)

        # Compute effective energy flow, factor in losses during discharge
        energy_flow = (old_soc - self.soc) * self.discharge_eff * self.aux_equip_eff * self.total_cap

        return energy_flow

    def _tracking(self, energy_flow: float, degr_cost: float):
        """
        Keeps track of storage behavior over time.

        :param energy_flow: A float that represents the energy flow.
        :param degr_cost: A float that represents the degradation cost.
        """
        self.socs.append(self.soc)
        self.energy_flows.append(round(energy_flow, 2))
        self.degr_costs.append(round(degr_cost, 2))

    def _init_state(self, rng: np.random.Generator):
        """
        Initializes the state of charge (SOC) of the storage.

        :param rng: An instance of np.random.Generator used for random number generation.
        """
        if self.init_strategy == 'min':
            self.init_soc = self.min_soc
        elif self.init_strategy == 'max':
            self.init_soc = self.max_soc
        elif self.init_strategy == 'half':
            self.init_soc = 0.5
        elif self.init_strategy == 'random':
            self.init_soc = float(rng.uniform(self.min_soc, self.max_soc))

    def reset(self, rng: Optional[Generator] = None, options=None):
        """
        Resets the storage.

        :param rng: An optional instance of np.random.Generator used for random number generation. Default is None.
        :param options: An optional string that determines the reset options. If set to 'full', the initial state of
        charge (SOC) will be randomly initialized. Default is None.
        """
        rng: Generator = np.random.default_rng(None) if rng is None else rng
        self.count = 0
        self.socs = []
        self.energy_flows = []
        self.degr_costs = []

        # Reset options are optional. A full reset redraws random initial SOC.
        if options is None:
            options = {}
        elif options == 'full':  # backward-compatible legacy form
            options = {'full': True}
        else:
            options = dict(options)
        self.tracking = options.get('tracking', self.tracking)
        full_reset = bool(options.get('full', False))

        if self.init_soc is None or (full_reset and self.init_strategy == 'random'):
            self._init_state(rng=rng)

        self.soc = self.init_soc

    def partial_reset(self, n):
        """
        Resets the storage partially.

        :param n: An integer that represents the number of steps to reset.
        """
        if self.count > n:
            self.count -= n
            self.socs = self.socs[:-n]
            self.energy_flows = self.energy_flows[:-n]
            self.degr_costs = self.degr_costs[:-n]

            self.soc = self.socs[-1]
        else:
            self.reset()


class DODDegradingBESS(BESS):
    """
    A subclass of BESS that adds battery ageing cost based on DOD changes.

    Based on the work of Yi Dong et al. (2021) and others cited in the paper.

    :param total_cap: A float or integer that represents the total capacity of the storage (MWh).
    :param max_soc: A float that represents the maximum allowed state of charge of total capacity (fraction).
    :param min_soc: A float that represents the minimum allowed state of charge of total capacity (fraction).
    :param max_charge_rate: A float or integer that represents the maximum possible rate of charge (MW).
    :param max_discharge_rate: A float or integer that represents the maximum possible rate of discharge (MW) NEGATIVE!
    :param charge_eff: A float that represents the charging efficiency (fraction).
    :param discharge_eff: A float that represents the discharging efficiency (fraction).
    :param degradation: A dictionary that contains the degradation parameters. The dictionary must include the
    following keys: 'battery_capex' (battery capital expenditure in USD/kWh), 'k_p' (a constant that determines
    the rate of degradation), 'N_fail_100' (the number of cycles at which the battery fails with 100% depth of
    discharge), 'add_cal_age' (a boolean that determines whether calendar ageing is considered), and 'battery_life'
    (the expected battery life in years).
    :param aux_equip_eff: An optional float that represents the efficiency of auxiliary equipment applied to charge
    and discharge cycles (fraction). Default is 1.0.
    :param self_discharge: An optional float that represents the discharge of storage, applied at every time step
    (fraction). Default is 0.0.
    :param init_strategy: An optional string that determines the initial state of charge. Must be 'min', 'max',
    'half', or 'random'. Default is 'half'.
    :param resolution_h: An optional float that represents the resolution in hours. Default is 1.0.
    :param tracking: An optional boolean that represents whether to track variables in step function. Default is True.
    """
    def __init__(self,
                 total_cap: Union[int,float],
                 max_soc: float,
                 min_soc: float,
                 max_charge_rate: Union[int,float],
                 max_discharge_rate: Union[int,float],
                 charge_eff: float,
                 discharge_eff: float,
                 degradation: dict,
                 aux_equip_eff: float = 1.0,
                 self_discharge: float = 0.0,
                 init_strategy: str = 'half',
                 resolution_h: float = 1.0,
                 tracking: bool = True,
                 ):
        """
        Constructs a new DODDegradingBESS object.
        """
        super().__init__(total_cap=total_cap,
                         max_soc=max_soc,
                         min_soc=min_soc,
                         max_charge_rate=max_charge_rate,
                         max_discharge_rate=max_discharge_rate,
                         charge_eff=charge_eff,
                         discharge_eff=discharge_eff,
                         aux_equip_eff=aux_equip_eff,
                         self_discharge=self_discharge,
                         init_strategy=init_strategy,
                         resolution_h=resolution_h,
                         tracking=tracking)

        self.investment_cost = self.total_cap * degradation['battery_capex']
        self.k_p = degradation['k_p']
        self.N_fail_100 = degradation['N_fail_100']
        self.add_cal_age = degradation['add_cal_age']
        self.battery_life = degradation['battery_life']

    def _degradation_cost_for_transition(self, next_soc: float, previous_soc: float) -> float:
        return float(self._get_degr_cost(next_soc, previous_soc))

    def _get_degr_cost(self, soc: float, soc_old: float) -> float:
        """
        Calculates the degradation cost based on the change in state of charge (SOC) of the battery.

        :param soc: A float that represents the current state of charge (SOC) of the battery.
        :param soc_old: A float that represents the previous state of charge (SOC) of the battery.
        :return: A float that represents the degradation cost.
        """
        denominator = 2 * self.N_fail_100
        numerator = np.abs((1 - soc) ** self.k_p - (1 - soc_old) ** self.k_p)
        degr_cost = self.investment_cost * numerator / denominator

        # Add calendar age if desired
        if self.add_cal_age:
            degr_cost = max(degr_cost, self.investment_cost / self.battery_life / 8760)
        return degr_cost
