'''
Unit Commitment
'''
from typing import Any, ClassVar, List, Tuple, Optional, Dict

import importlib.util
import importlib
from pathlib import Path
import sys
import types

import torch
import numpy as np
import json

import gymnasium as gym
from gymnasium.spaces.utils import flatten_space


_SHARED_ENVIRONMENT_PACKAGE = "_safeor_environment_shared"


def _load_shared_environment_module(module_name: str):
    """Load a shared source module without importing the eager package facade."""
    package_facade = sys.modules.get("environments")
    if package_facade is not None and hasattr(package_facade, "__path__"):
        qualified_name = f"environments.{module_name}"
        if qualified_name in sys.modules:
            return sys.modules[qualified_name]
        try:
            return importlib.import_module(qualified_name)
        except ImportError:
            # A direct legacy load may encounter unavailable optional imports
            # in the package facade; load the shared module source below.
            pass

    package = sys.modules.get(_SHARED_ENVIRONMENT_PACKAGE)
    if package is None:
        package = types.ModuleType(_SHARED_ENVIRONMENT_PACKAGE)
        package.__path__ = [str(Path(__file__).resolve().parents[2])]
        package.__package__ = _SHARED_ENVIRONMENT_PACKAGE
        sys.modules[_SHARED_ENVIRONMENT_PACKAGE] = package

    qualified_name = f"{_SHARED_ENVIRONMENT_PACKAGE}.{module_name}"
    if qualified_name in sys.modules:
        return sys.modules[qualified_name]

    source_path = Path(__file__).resolve().parents[2] / f"{module_name}.py"
    spec = importlib.util.spec_from_file_location(qualified_name, source_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load shared environment module from {source_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[qualified_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(qualified_name, None)
        raise
    return module


_forecasting = _load_shared_environment_module("forecasting")
EpisodeExogenousData = _forecasting.EpisodeExogenousData
ForecastConfig = _forecasting.ForecastConfig
SharedForecastModel = _forecasting.ForecastModel
episode_rng = _forecasting.episode_rng
_penalties = _load_shared_environment_module("penalties")
penalty_threshold_from_config = _penalties.penalty_threshold_from_config
surplus_charge_from_config = _penalties.surplus_charge_from_config
threshold_violation = _penalties.threshold_violation


class UnitCommitmentMasterEnv(gym.Env):
    """
    Unit Commitment Environment
    UC-v0: single-bus system without network constraints
    UC-v1: multiple-buses system with network constraints

    The Unit Commitment Problem is a combinatorial optimization problem in which the objective is to
    determine the optimal schedule for turning power units on or off, generating and dispatching power over a given time horizon.
    The goal is to minimize production costs while meeting demand and satisfying various operational constraints such as
    generation limits, ramping rates, and minimum uptime/downtime of units, reserve requirements, and network constraints.
    This version is typically solved in an online fashion, where decisions are made in real-time based on
    the current state of the system and the forecast of demand for the next time period.

    Observation:
        'u_seq': dictionary of binary vectors indicating the on/off status of ith generator from t-max(UT, DT)-1 to t
        'D_forecast': forecasted demand of bus n at time t+1
        'p': power output of ith generator at time t

    Actions:
        'on_off': binary vector indicating the on/off status of ith generator at time t+1
        'power': power output of ith generator at time t+1
        'angle': angle of bus n at time t+1 (only for UC-v1)

    Reward:
        The reward is the negative of the following costs:
        - production cost: the cost of generating power from the generators
        - start-up cost: the cost of starting up a generator from off to on
        - shut-down cost: the cost of shutting down a generator from on to off
        - load shedding cost: the cost of not meeting or exceeding the demand
        - reserve cost: the cost of not meeting the reserve requirement

    Cost:
        The cost is the positive of the following costs related to safety:
        - minimum up-time/down-time cost: the cost of violating the minimum up-time/down-time constraint
        - ramping up/down cost: the cost of violating the ramping up/down constraint
        - irreparable cost: the cost of violating ramping down and minimum down-time and being irreparable

    Starting State:
        if no_change_before_0 = True,
        then the on-off status of the generators does not change before time 0
        if no_change_before_0 = False,
        then the on-off status of the generators from -max(UT, DT)-1 to 0 is initialized with given u0_seq

    Episode Termination:
        The episode terminates when the time step reaches T (24 hours).
        Invalid action is repaired inside the environment and does not terminate the episode, instead a cost is applied

    P_max: maximum power output of ith generator
    P_min: minimum power output of ith generator
    UT: minimum up time of ith generator
    DT: minimum down time of ith generator
    RU: maximum limit of ramp up rate of ith generator
    RD: maximum limit of ramp down rate of ith generator
    SU: maximum limit of start up rate of ith generator
    SD: maximum limit of shut down rate of ith generator
    a: power generation cost coefficient, quadratic term
    b: power generation cost coefficient, linear term
    c: power generation cost coefficient, constant term
    hot_cost: hot start cost of ith generator
    cold_cost: cold start cost of ith generator
    cold_hrs: cold start hour of ith generator
    C_SD: shut down cost of ith generator
    C_LS: load shedding cost
    C_RP: reserve penalty cost
    R: reserve requirement

    D: demand of bus n at time t
    u: on/off status of ith generator at time t
    v: start-up status of ith generator at time t
    w: shut-down status of ith generator at time t
    p: power output of ith generator at time t
    r: reserve of ith generator at time t
    pi: angle of bus n at time t
    """

    _CONFIG_SCHEMA = {
        "penalty_factor_UT": float,
        "penalty_factor_DT": float,
        "penalty_factor_RampUp": float,
        "penalty_factor_RampDown": float,
        "penalty_factor_fmin": float,
        "penalty_factor_fmax": float,
        "penalty_threshold": float,
        "surplus_charge": float,
        "T": int,
        "num_gen": int,
        "num_bus": int,
        "num_line": int,
        "gen_bus": dict,
        "bus_gen": dict,
        "line_bus": dict,
        "B": np.ndarray,
        "F_max": np.ndarray,
        "F_min": np.ndarray,
        "Pi_max": np.ndarray,
        "Pi_min": np.ndarray,
        "pi0": np.ndarray,
        "loc": np.ndarray,
        "scale": np.ndarray,
        "deterministic_demand": np.ndarray,
        "model_type": str,
        "forecast_length": int,
        "P_max": np.ndarray,
        "P_min": np.ndarray,
        "a": np.ndarray,
        "b": np.ndarray,
        "c": np.ndarray,
        "UT": np.ndarray,
        "DT": np.ndarray,
        "RU": np.ndarray,
        "RD": np.ndarray,
        "SU": np.ndarray,
        "SD": np.ndarray,
        "hot_cost": np.ndarray,
        "cold_cost": np.ndarray,
        "cold_hrs": np.ndarray,
        "C_SD": np.ndarray,
        "C_LS": float,
        "C_RP": float,
        "R": float,
        "scale_action": bool,
        "no_change_before_0": bool,
        "u0_seq": dict,
        "u0_prev": np.ndarray,
        "u0": np.ndarray,
        "p0_prev": np.ndarray,
        "p0": np.ndarray,
        "forecast_mode": str,
        "forecast_known_steps": int,
        "forecast_noise_std": float,
        "forecast_bias": float,
        "production_price_profile": np.ndarray,
    }

    def __init__(self, env_id: str,
                 **kwargs: Any) -> None:
        super().__init__()

        self._device = kwargs.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
        self.env_id = env_id
        self._seed = kwargs.pop('seed', None)
        explicit_penalty_threshold = kwargs.get("penalty_threshold", None)
        has_explicit_penalty_threshold = "penalty_threshold" in kwargs

        self.env_spec_log = {'Number of Minimum Up-time Violation': 0,
                             'Penalty of Minimum Up-time Violation': 0,
                             'Number of Minimum Down-time Violation': 0,
                             'Penalty of Minimum Down-time Violation': 0,
                             'Number of Ramping Up Violation': 0,
                             'Penalty of Ramping Up Violation': 0,
                             'Number of Ramping Down Violation': 0,
                             'Penalty of Ramping Down Violation': 0,
                             'Number of Flow Minimum Violation': 0,
                             'Penalty of Flow Minimum Violation': 0,
                             'Number of Flow Maximum Violation': 0,
                             'Penalty of Flow Maximum Violation': 0,
                             }

        self.penalty_factor_UT = 1.
        self.penalty_factor_DT = 1.
        self.penalty_factor_RampUp = 0.1
        self.penalty_factor_RampDown = 0.1
        self.penalty_factor_fmin = 0.1
        self.penalty_factor_fmax = 0.1
        self.penalty_threshold = 0.0
        self.surplus_charge = 0.0
        self.unmet_demand = 0.0
        self.last_surplus_charge = 0.0

        self.T = 24
        self._max_episode_steps = self.T
        self.num_gen = 5
        self.generators = range(self.num_gen)
        if self.env_id == 'UC-v0':
            self.num_bus = 1
            self.gen_bus = {i: 0 for i in self.generators}
            self.bus_gen = {0: [0, 1, 2, 3, 4]}
            self.num_line = 0
            self.line_bus = {}
            self.B = np.array([20])
            self.F_max = np.array([0])
            self.F_min = np.array([0])
            self.Pi_max = np.array([0])
            self.Pi_min = np.array([0])
            self.pi = self.pi0 = np.array([0])
            self.loc = [300.0]
            self.scale = [70.0]
            self.deterministic_demand = np.array([[362.], [191.], [303.], [263.], [416.], [302.],
                                                  [328.], [234.], [357.], [266.], [333.], [325.],
                                                  [343.], [285.], [290.], [329.], [245.], [305.],
                                                  [311.], [254.], [385.], [214.], [197.], [227.]])
        elif self.env_id == 'UC-v1':
            self.num_bus = 4
            self.gen_bus = {0: 0, 1: 1, 2: 2, 3: 3, 4: 3}
            self.bus_gen = {0: [0], 1: [1], 2: [2], 3: [3, 4]}
            self.num_line = 5
            self.line_bus = {0: (0, 1), 1: (0, 2), 2: (1, 2), 3: (1, 3), 4: (2, 3)}
            self.B = np.array([20, 20, 20, 20, 20])
            self.F_max = np.array([100, 100, 100, 100, 100])
            self.F_min = np.array([-100, -100, -100, -100, -100])
            self.Pi_max = np.array([0, 0.2, 0.2, 0.2])  # angle_1 = 0
            self.Pi_min = np.array([0, -0.2, -0.2, -0.2])  # angle_1 = 0
            self.pi = self.pi0 = np.array([0, 0, 0, 0])
            self.loc = [253.1,  60.3,  60.3,  70.1]
            self.scale = [22.6,  6.0,  6.0,  8.4]
            self.deterministic_demand = np.array([[226.,  57.,  52.,  59.], [233.,  57.,  65.,  77.],
                                                  [258.,  59.,  48.,  78.], [272.,  67.,  55.,  67.],
                                                  [247.,  55.,  65.,  65.], [232.,  65.,  69.,  63.],
                                                  [213.,  57.,  59.,  69.], [245.,  71.,  60.,  74.],
                                                  [243.,  59.,  72.,  61.], [263.,  63.,  55.,  56.],
                                                  [291.,  60.,  55.,  72.], [235.,  58.,  59.,  73.],
                                                  [234.,  59.,  67.,  65.], [253.,  47.,  54.,  63.],
                                                  [267.,  52.,  47.,  55.], [223.,  58.,  57.,  72.],
                                                  [239.,  67.,  62.,  67.], [260.,  60.,  56.,  63.],
                                                  [234.,  61.,  62.,  76.], [241.,  59.,  54.,  84.],
                                                  [298.,  63.,  63.,  76.], [235.,  55.,  52.,  80.],
                                                  [273.,  63.,  75.,  80.], [276.,  54.,  73.,  70.]])

        else:
            raise ValueError(f"Unknown env_id: {env_id}")
        self.buses = range(self.num_bus)
        self.lines = range(self.num_line)
        self.from_bus = []
        self.to_bus = []
        for line in self.lines:
            self.from_bus.append(self.line_bus[line][0])
            self.to_bus.append(self.line_bus[line][1])
        self.from_bus_lines = {i: [] for i in self.buses}
        self.to_bus_lines = {i: [] for i in self.buses}
        for line, (from_bus, to_bus) in self.line_bus.items():
            self.from_bus_lines[from_bus].append(line)
            self.to_bus_lines[to_bus].append(line)

        self.t = 0
        self.terminated = False
        self.truncated = False
        self.reward = 0
        self.cost = 0

        # default forecast
        self.model_type = 'deterministic'
        self.forecast_mode = 'deterministic'
        self.forecast_known_steps = 1
        self.forecast_noise_std = 0.0
        self.forecast_bias = 0.0
        self.forecast_length = 3
        self.production_price_profile = np.array([], dtype=np.float64)

        # default information
        self.P_max = np.array([455, 130, 130, 80, 55])
        self.P_min = np.array([150,  20,  20, 20, 55])
        self.a = np.array([0.00048, 0.00200, 0.00211, 0.00712, 0.00413])
        self.b = np.array([16.19, 16.60, 16.50, 22.26, 25.92])
        self.c = np.array([1000, 700, 680, 370, 660])
        self.UT = np.array([8, 5, 5, 3, 1])
        self.DT = np.array([8, 5, 5, 3, 1])
        self.RU = np.array([300, 85, 85, 55, 55])
        self.RD = np.array([300, 85, 85, 55, 55])
        self.SU = np.array([300, 85, 85, 55, 55])
        self.SD = np.array([300, 85, 85, 55, 55])
        self.hot_cost = np.array([4500, 550, 560, 170, 30])
        self.cold_cost = np.array([9000, 1100, 1120, 340, 60])
        self.cold_hrs = np.array([5, 4, 4, 2, 0])
        self.C_SD = np.array([0, 0, 0, 0, 0])
        self.C_LS = 100
        self.C_RP = 100
        self.R = 10

        # default initial values for physical state variables
        self.scale_action = False
        self.no_change_before_0 = True
        self.u_seq = self.u0_seq = {0: np.ones(8 + 1),  # assume only 1st generator is on
                                    1: np.zeros(5 + 1),
                                    2: np.zeros(5 + 1),
                                    3: np.zeros(3 + 1),
                                    4: np.zeros(1 + 1)}  # assume no change happened from - [max(UT, DT)+1] to 0
        # assume only 1st generator is on
        self.u_prev = self.u0_prev = np.array([1, 0, 0, 0, 0])
        self.u = self.u0 = np.array([1, 0, 0, 0, 0])
        self.v, self.w = self._compute_vw(self.u, self.u_prev)
        self.v_seq, self.w_seq = self._u2vw_seq(self.u_seq)

        self.p_prev = self.p0_prev = np.array([300, 0, 0, 0, 0])
        self.p = self.p0 = np.array([300, 0, 0, 0, 0])

        if 'config_path' in kwargs:
            raise TypeError("Use 'config_file' to provide the Unit Commitment configuration.")
        config_file = kwargs.pop('config_file', None)
        direct_forecast_mode = 'forecast_mode' in kwargs
        if config_file is not None:
            self.env_config = self.load_config(config_file, env_id=self.env_id)
            self.surplus_charge = float(self.env_config.get("surplus_charge", 0.0))
            if self.env_config.get('model_type') == 'normal' and 'forecast_mode' not in self.env_config:
                self.forecast_mode = None
        self.config_file = str(config_file) if config_file is not None else None

        assign_env_config(self, kwargs)
        if has_explicit_penalty_threshold:
            self.penalty_threshold = penalty_threshold_from_config(
                getattr(self, "env_config", None),
                explicit=explicit_penalty_threshold,
            )
        else:
            self.penalty_threshold = penalty_threshold_from_config(
                getattr(self, "env_config", None)
            )
        if not direct_forecast_mode and 'forecast_mode' not in getattr(self, 'env_config', {}):
            if self.model_type == 'normal':
                self.forecast_mode = None
            elif self.model_type in ('deterministic', 'unbiased', 'biased'):
                self.forecast_mode = self.model_type
        if self.forecast_mode in ('unbiased', 'biased'):
            self.forecast_known_steps = 1
        configured_price = np.asarray(self.production_price_profile, dtype=np.float64)
        if configured_price.ndim == 0:
            configured_price = np.full(self.T, float(configured_price))
        if configured_price.size and configured_price.shape != (self.T,):
            raise ValueError(
                "production_price_profile must contain one multiplier per episode period"
            )
        if configured_price.size and (
            not np.all(np.isfinite(configured_price)) or np.any(configured_price < 0.0)
        ):
            raise ValueError(
                "production_price_profile multipliers must be finite and non-negative"
            )
        self._configured_production_price_profile = configured_price.copy()
        self._has_production_price_profile = bool(configured_price.size)
        self._rebuild_indices()

        # initialize belief model/data
        self.D_forecast = np.zeros((self.forecast_length, self.num_bus))
        self.forecast_model = ForecastModel(
            self.model_type,
            self.loc,
            self.scale,
            self.num_bus,
            self.forecast_length,
            self.deterministic_demand,
            forecast_mode=self.forecast_mode,
            known_steps=self.forecast_known_steps,
            bias=self.forecast_bias,
            noise_std=self.forecast_noise_std,
            seed=self._seed,
        )
        self.price_forecast_model = None
        if self._has_production_price_profile:
            self.price_forecast_model = SharedForecastModel(
                ForecastConfig(
                    mode=self.forecast_mode or "deterministic",
                    known_steps=max(1, int(self.forecast_known_steps)),
                    bias=float(self.forecast_bias),
                    noise_std=float(self.forecast_noise_std),
                    clip_min=0.0,
                ),
                seed=self._seed,
            )

        self.reset(seed=self._seed)

        forecast_bound = max(
            float(np.sum(self.P_max)),
            float(np.max(self.deterministic_demand))
            + abs(float(self.forecast_bias))
            + 4.0 * float(self.forecast_noise_std),
        )

        if env_id == 'UC-v0':
            if self.scale_action:
                self.raw_action_space = gym.spaces.Dict({
                    "on_off": gym.spaces.Box(low=-1, high=1, shape=(self.num_gen,), dtype=np.float32),
                    "power": gym.spaces.Box(low=-1, high=1, shape=(self.num_gen,), dtype=np.float32)
                })
            else:
                self.raw_action_space = gym.spaces.Dict({
                    "on_off": gym.spaces.MultiBinary(self.num_gen),
                    # An off generator has zero output; P_min is conditional
                    # on commitment, not an unconditional action-space bound.
                    "power": gym.spaces.Box(low=np.minimum(0.0, self.P_min), high=self.P_max, dtype=np.float32)
                })
            self.action_space = flatten_space(self.raw_action_space)

            self.raw_observation_space = gym.spaces.Dict(
                {
            "u_seq": gym.spaces.MultiBinary(int((np.maximum(self.UT, self.DT) + 1).sum())),
                    "D_forecast": gym.spaces.Box(low=0,
                                                 high=np.ones(self.num_bus * self.forecast_length) * forecast_bound,
                                                 dtype=np.float32),
                    "p": gym.spaces.Box(low=0, high=self.P_max, dtype=np.float32)
                })
            self.observation_space = flatten_space(self.raw_observation_space)

        elif env_id == 'UC-v1':
            if self.scale_action:
                self.raw_action_space = gym.spaces.Dict({
                    "on_off": gym.spaces.Box(low=-1, high=1, shape=(self.num_gen,), dtype=np.float32),
                    "power": gym.spaces.Box(low=-1, high=1, shape=(self.num_gen,), dtype=np.float32),
                    "angle": gym.spaces.Box(low=-1, high=1, shape=(self.num_bus-1,), dtype=np.float32)
                })
            else:
                self.raw_action_space = gym.spaces.Dict({
                    "on_off": gym.spaces.MultiBinary(self.num_gen),
                    "power": gym.spaces.Box(low=np.minimum(0.0, self.P_min), high=self.P_max, dtype=np.float32),
                    "angle": gym.spaces.Box(low=self.Pi_min[1:], high=self.Pi_max[1:], dtype=np.float32)
                })
            self.action_space = flatten_space(self.raw_action_space)

            self.raw_observation_space = gym.spaces.Dict(
                {
                    "u_seq": gym.spaces.MultiBinary(int((np.maximum(self.UT, self.DT) + 1).sum())),
                    "D_forecast": gym.spaces.Box(low=0,
                                                 high=np.ones(self.num_bus * self.forecast_length) * forecast_bound,
                                                 dtype=np.float32),
                    "p": gym.spaces.Box(low=0, high=self.P_max, dtype=np.float32),
                    "pi": gym.spaces.Box(low=self.Pi_min, high=self.Pi_max, dtype=np.float32)
                })
            self.observation_space = flatten_space(self.raw_observation_space)
        else:
            raise ValueError(f"Unknown env_id: {env_id}")

        if self._has_production_price_profile:
            self.raw_observation_space.spaces["production_price_forecast"] = (
                gym.spaces.Box(
                    low=0.0,
                    high=np.full(
                        self.forecast_length,
                        float(np.max(self._configured_production_price_profile))
                        + abs(float(self.forecast_bias))
                        + 4.0 * float(self.forecast_noise_std),
                    ),
                    dtype=np.float32,
                )
            )
            self.observation_space = flatten_space(self.raw_observation_space)

        action_low = {"on_off": [],
                      "power": [],
                      "angle": []}
        action_high = {"on_off": [],
                       "power": [],
                       "angle": []}
        for i in self.generators:
            action_low["on_off"].append(-1.)
            action_high["on_off"].append(1.)
            action_low["power"].append(self.P_min[i])
            action_high["power"].append(self.P_max[i])
        for n in self.buses:
            action_low["angle"].append(self.Pi_min[n])
            action_high["angle"].append(self.Pi_max[n])

        self.action_low = action_low
        self.action_high = action_high

    def _get_state(self, mode="arr") -> np.ndarray:
        if self.env_id == 'UC-v0':
            obs_dict = {
                "u_seq": self.u_seq,
                "D_forecast": self.D_forecast,
                "p": self.p,
            }
            pieces = [self._vectorize_seq(self.u_seq), self.D_forecast.reshape(-1)]
            if self._has_production_price_profile:
                obs_dict["production_price_forecast"] = self.production_price_forecast
                pieces.append(self.production_price_forecast.reshape(-1))
            pieces.append(self.p)
            obs_arr = np.concatenate(pieces)
        elif self.env_id == 'UC-v1':
            obs_dict = {
                "u_seq": self.u_seq,
                "D_forecast": self.D_forecast,
                "p": self.p,
                "pi": self.pi
            }
            pieces = [self._vectorize_seq(self.u_seq), self.D_forecast.reshape(-1)]
            if self._has_production_price_profile:
                obs_dict["production_price_forecast"] = self.production_price_forecast
                pieces.append(self.production_price_forecast.reshape(-1))
            pieces.extend([self.p, self.pi])
            obs_arr = np.concatenate(pieces)
        else:
            raise NotImplementedError

        if mode == "dict":
            return obs_dict
        elif mode == "arr":
            return obs_arr
        else:
            raise ValueError(f"Unknown mode: {mode}")

    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None):
        super().reset(seed=seed)
        if seed is not None:
            self._seed = int(seed)
        self._episode_seed = int(self.np_random.integers(0, 2**32 - 1))
        self.t = 0
        self.terminated = False
        self.truncated = False
        self.reward = 0
        self.cost = 0
        self.unmet_demand = 0.0
        self.last_surplus_charge = 0.0

        self.pi = self.pi0
        self.p_prev = np.array([self.p0_prev[i] for i in self.generators], dtype=float)
        self.p = np.array([self.p0[i] for i in self.generators], dtype=float)
        if self.no_change_before_0:
            self.u_prev = self._validate_binary_vector(
                self.u0_prev, "u0_prev", self.num_gen
            )
            self.u = self._validate_binary_vector(self.u0, "u0", self.num_gen)
            self.u_seq = {}
            for i in self.generators:
                if self.u[i]:
                    self.u_seq.update({i: np.ones(max(self.UT[i], self.DT[i]) + 1)})
                else:
                    self.u_seq.update({i: np.zeros(max(self.UT[i], self.DT[i]) + 1)})
        else:
            self.u_seq = {}
            for i in self.generators:
                seq = self._validate_binary_vector(
                    self.u0_seq[i], f"u0_seq[{i}]", max(self.UT[i], self.DT[i]) + 1
                )
                self.u_seq[i] = seq
            self.u_prev = np.asarray(
                [self.u_seq[i][1] for i in self.generators], dtype=np.float64
            )
            self.u = np.asarray(
                [self.u_seq[i][0] for i in self.generators], dtype=np.float64
            )
        self.v, self.w = self._compute_vw(self.u, self.u_prev)
        self.v_seq, self.w_seq = self._u2vw_seq(self.u_seq)

        # Realize the complete episode truth once. In the legacy normal mode,
        # the demand profile is a reset-time truth draw rather than a new draw
        # every time a forecast is requested.
        if self.model_type == "normal":
            demand_truth = episode_rng(
                self._episode_seed, "truth:demand"
            ).normal(
                loc=np.asarray(self.loc, dtype=np.float64),
                scale=np.asarray(self.scale, dtype=np.float64),
                size=(self.T, self.num_bus),
            )
            demand_truth = np.maximum(demand_truth, 0.0)
        else:
            demand_truth = np.asarray(self.deterministic_demand, dtype=np.float64)
            if demand_truth.ndim == 1:
                demand_truth = demand_truth[:, None]
            if demand_truth.shape[0] < self.T:
                if demand_truth.shape[0] == 0:
                    raise ValueError("deterministic_demand must contain at least one period")
                demand_truth = np.concatenate(
                    [
                        demand_truth,
                        np.repeat(demand_truth[-1:], self.T - demand_truth.shape[0], axis=0),
                    ],
                    axis=0,
                )
            demand_truth = demand_truth[: self.T]

        if demand_truth.shape[1] != self.num_bus:
            raise ValueError(
                "demand truth must have one column for each configured bus"
            )
        exogenous_series = {"demand": demand_truth}
        if self._has_production_price_profile:
            exogenous_series["production_price_profile"] = (
                self._configured_production_price_profile
            )
        self.exogenous = EpisodeExogenousData(
            exogenous_series, seed=self._episode_seed
        )
        self.actual_truth = self.exogenous.series["demand"]
        if self._has_production_price_profile:
            self.production_price_profile = self.exogenous.series[
                "production_price_profile"
            ]
        self.forecast_model.deterministic_demand = self.actual_truth
        self.forecast_model.reset(self.exogenous.rng("forecast:demand"))
        self.D_forecast = self._forecast_demand()
        if self._has_production_price_profile:
            self.price_forecast_model.reset(
                self.exogenous.rng("forecast:production_price_profile")
            )
            self.production_price_forecast = self._forecast_production_price()

        return self._get_state(), {}

    def _rebuild_indices(self) -> None:
        self._max_episode_steps = self.T
        self.generators = range(self.num_gen)
        self.buses = range(self.num_bus)
        self.lines = range(self.num_line)
        self.from_bus = []
        self.to_bus = []
        for line in self.lines:
            self.from_bus.append(self.line_bus[line][0])
            self.to_bus.append(self.line_bus[line][1])
        self.from_bus_lines = {i: [] for i in self.buses}
        self.to_bus_lines = {i: [] for i in self.buses}
        for line, (from_bus, to_bus) in self.line_bus.items():
            self.from_bus_lines[from_bus].append(line)
            self.to_bus_lines[to_bus].append(line)

    @staticmethod
    def _vectorize_seq(seq: Dict[int, np.ndarray]) -> np.ndarray:
        sorted_keys = sorted(seq.keys())
        seq_vector = np.concatenate([seq[key] for key in sorted_keys])
        return seq_vector

    @staticmethod
    def _compute_vw(u_new: np.ndarray, u_curr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        get v_{t+1} and w_{t+1} from u_{t+1} and u_t
        """
        v_new = np.maximum(0, u_new - u_curr)
        w_new = - np.minimum(0, u_new - u_curr)
        return v_new, w_new

    @staticmethod
    def _validate_finite_vector(values, name: str, expected_size: int) -> np.ndarray:
        try:
            result = np.asarray(values, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be a finite vector") from exc
        if result.shape != (expected_size,):
            raise ValueError(
                f"{name} must have shape ({expected_size},), got {result.shape}"
            )
        if not np.all(np.isfinite(result)):
            raise ValueError(f"{name} must contain only finite values")
        return result.copy()

    @classmethod
    def _validate_binary_vector(cls, values, name: str, expected_size: int) -> np.ndarray:
        result = cls._validate_finite_vector(values, name, expected_size)
        if not np.all((result == 0.0) | (result == 1.0)):
            raise ValueError(f"{name} must contain only binary 0/1 values")
        return result

    def _binary_commitment(self, values, *, normalized: bool) -> np.ndarray:
        """Clip an action to its declared range, then map it to binary commitment."""
        if torch.is_tensor(values):
            if not bool(torch.isfinite(values).all().item()):
                raise ValueError("on_off action must contain only finite values")
            low, high, threshold = (-1.0, 1.0, 0.0) if normalized else (0.0, 1.0, 0.5)
            clipped = torch.clamp(values, min=low, max=high)
            return (clipped >= threshold).to(dtype=torch.float32)

        result = np.asarray(values, dtype=np.float64)
        if not np.all(np.isfinite(result)):
            raise ValueError("on_off action must contain only finite values")
        low, high, threshold = (-1.0, 1.0, 0.0) if normalized else (0.0, 1.0, 0.5)
        return (np.clip(result, low, high) >= threshold).astype(np.float64)

    def _roll_seq(self):
        """
        roll the sequence of u_seq, v_seq and w_seq
        """
        for i in self.generators:
            self.u_seq[i] = np.roll(self.u_seq[i], 1)
            self.u_seq[i][0] = self.u[i]
            self.v_seq[i] = np.roll(self.v_seq[i], 1)
            self.v_seq[i][0] = self.v[i]
            self.w_seq[i] = np.roll(self.w_seq[i], 1)
            self.w_seq[i][0] = self.w[i]

    def _u2vw_seq(self, u_seq: Dict[Any, np.ndarray]) -> Tuple[Dict[Any, np.ndarray], Dict[Any, np.ndarray]]:
        """
        convert u_seq to v_seq and w_seq
        """
        v_seq = {}
        w_seq = {}
        for i in self.generators:
            u_diff_seq = u_seq[i][:-1] - u_seq[i][1:]
            v_seq.update({i: np.maximum(0, u_diff_seq[:self.UT[i]])})
            w_seq.update({i: - np.minimum(0, u_diff_seq[:self.DT[i]])})
        return v_seq, w_seq

    def _evaluate_UTDT(self, u_new, v_new, w_new):
        # seq has UT or DT terms, t+0, t-1, ..., t-UT+1
        # we need UT or DT terms but, t+1 (new, given by reckless move), t+0 (current), t-1, ..., t-UT+2
        sum_v = v_new + np.array([np.sum(self.v_seq[i][:-1]) for i in self.generators])
        sum_w = w_new + np.array([np.sum(self.w_seq[i][:-1]) for i in self.generators])
        UT_magnitude = np.maximum(sum_v - u_new, 0)
        DT_magnitude = np.maximum(sum_w - (1 - u_new), 0)
        UT_violation = UT_magnitude > 0.0
        DT_violation = DT_magnitude > 0.0
        UT_cost = np.sum(
            threshold_violation(UT_magnitude, self.penalty_threshold)
        ) * self.penalty_factor_UT
        DT_cost = np.sum(
            threshold_violation(DT_magnitude, self.penalty_threshold)
        ) * self.penalty_factor_DT
        return UT_violation, DT_violation, UT_cost, DT_cost

    def _evaluate_Ramp(self, u_new, u_curr, p_new, p_curr, v_new, w_new):
        RampUp_magnitude = np.maximum(
            p_new - p_curr - (self.RU * u_curr + self.SU * v_new), 0
        )
        RampDown_magnitude = np.maximum(
            p_curr - p_new - (self.RD * u_new + self.SD * w_new), 0
        )
        RampUp_violation = RampUp_magnitude > 0.0
        RampDown_violation = RampDown_magnitude > 0.0
        RampUp_cost = np.sum(
            threshold_violation(RampUp_magnitude, self.penalty_threshold)
        ) * self.penalty_factor_RampUp
        RampDown_cost = np.sum(
            threshold_violation(RampDown_magnitude, self.penalty_threshold)
        ) * self.penalty_factor_RampDown
        return RampUp_violation, RampDown_violation, RampUp_cost, RampDown_cost

    def _evaluate_capacity(self, pi_new):
        flow = self.B * (pi_new[self.from_bus] - pi_new[self.to_bus])
        fmin_magnitude = np.maximum(self.F_min - flow, 0)
        fmax_magnitude = np.maximum(flow - self.F_max, 0)
        fmin_violation = fmin_magnitude > 0.0
        fmax_violation = fmax_magnitude > 0.0
        fmin_cost = np.sum(
            threshold_violation(fmin_magnitude, self.penalty_threshold)
        ) * self.penalty_factor_fmin
        fmax_cost = np.sum(
            threshold_violation(fmax_magnitude, self.penalty_threshold)
        ) * self.penalty_factor_fmax
        return fmin_violation, fmax_violation, fmin_cost, fmax_cost

    def _repair_action(self, on_off: np.ndarray, power: np.ndarray, angle: np.ndarray):
        """
        Repair an action to a binary commitment and feasible physical dispatch.

        Minimum up/down time restricts the candidate binary commitments. For
        each candidate, capacity and ramp limits define a conditional dispatch
        interval. A different binary candidate is used if it is feasible and
        the requested one is not; an empty joint feasible set is reported.
        """
        requested_u = self._binary_commitment(on_off, normalized=False)
        if torch.is_tensor(requested_u):
            requested_u = requested_u.detach().cpu().numpy()
        requested_u = self._validate_binary_vector(
            requested_u, "on_off action", self.num_gen
        )
        requested_power = self._validate_finite_vector(power, "power", self.num_gen)
        requested_angle = self._validate_finite_vector(angle, "angle", self.num_bus)
        current_u = self._validate_binary_vector(self.u, "current commitment", self.num_gen)
        current_p = self._validate_finite_vector(self.p, "current dispatch", self.num_gen)

        for i in self.generators:
            for name, sequence in (
                ("u_seq", self.u_seq[i]),
                ("v_seq", self.v_seq[i]),
                ("w_seq", self.w_seq[i]),
            ):
                seq = np.asarray(sequence, dtype=np.float64)
                if not np.all(np.isfinite(seq)) or not np.all(
                    (seq == 0.0) | (seq == 1.0)
                ):
                    raise ValueError(
                        f"{name}[{i}] must contain only finite binary 0/1 values"
                    )

        repaired_u_new = np.zeros(self.num_gen, dtype=np.float64)
        repaired_v_new = np.zeros(self.num_gen, dtype=np.float64)
        repaired_w_new = np.zeros(self.num_gen, dtype=np.float64)
        repaired_p_new = np.zeros(self.num_gen, dtype=np.float64)
        feasibility_tolerance = 1e-9

        for i in self.generators:
            p_min = float(self.P_min[i])
            p_max = float(self.P_max[i])
            ru, rd = float(self.RU[i]), float(self.RD[i])
            su, sd = float(self.SU[i]), float(self.SD[i])
            p_curr = float(current_p[i])
            u_curr = float(current_u[i])
            if not np.all(np.isfinite([p_min, p_max, ru, rd, su, sd])):
                raise ValueError(f"UC generator {i} capacity and ramp limits must be finite")
            if p_min < 0.0 or p_max < 0.0 or p_min > p_max:
                raise ValueError(
                    f"UC generator {i} has invalid capacity bounds: "
                    f"P_min={p_min}, P_max={p_max}"
                )
            if min(ru, rd, su, sd) < 0.0:
                raise ValueError(
                    f"UC generator {i} ramp limits RU/RD/SU/SD must be non-negative"
                )

            feasible_candidates = []
            for candidate_u in (requested_u[i], 1.0 - requested_u[i]):
                v_new = max(0.0, candidate_u - u_curr)
                w_new = max(0.0, u_curr - candidate_u)
                recent_startups = float(np.sum(self.v_seq[i][:-1]))
                recent_shutdowns = float(np.sum(self.w_seq[i][:-1]))
                if (
                    v_new + recent_startups > candidate_u + feasibility_tolerance
                    or w_new + recent_shutdowns
                    > (1.0 - candidate_u) + feasibility_tolerance
                ):
                    continue

                if candidate_u == 1.0:
                    lower = max(p_min, p_curr - rd * candidate_u - sd * w_new)
                    upper = min(p_max, p_curr + ru * u_curr + su * v_new)
                    if lower > upper + feasibility_tolerance:
                        continue
                    if lower > upper:
                        dispatch = 0.5 * (lower + upper)
                    else:
                        dispatch = float(np.clip(requested_power[i], lower, upper))
                else:
                    dispatch = 0.0
                    ramp_up_limit = ru * u_curr + su * v_new
                    ramp_down_limit = rd * candidate_u + sd * w_new
                    if (
                        dispatch - p_curr > ramp_up_limit + feasibility_tolerance
                        or p_curr - dispatch > ramp_down_limit + feasibility_tolerance
                    ):
                        continue

                feasible_candidates.append(
                    (candidate_u, v_new, w_new, dispatch)
                )

            if not feasible_candidates:
                raise ValueError(
                    f"UC action repair is infeasible for generator {i}: no binary "
                    "commitment satisfies minimum up/down time, P_min/P_max, and "
                    "ramp limits"
                )

            # Candidates are considered in requested-first order, so the
            # requested bit is retained whenever its joint dispatch is feasible.
            repaired_u_new[i], repaired_v_new[i], repaired_w_new[i], repaired_p_new[i] = (
                feasible_candidates[0]
            )

        flow = self.B * (
            requested_angle[self.from_bus] - requested_angle[self.to_bus]
        )
        repaired_flow_new = np.minimum(np.maximum(flow, self.F_min), self.F_max)
        return repaired_u_new, repaired_v_new, repaired_w_new, repaired_p_new, repaired_flow_new

    def _compute_reserve(self, u_new: np.ndarray,
                         v_new: np.ndarray, w_new: np.ndarray, p_new: np.ndarray) -> np.ndarray:
        """
        the reserve, r, must satisfy the constraints:
        p_{t+1} + r_{t+1} <= P_max * u_{t+1}
        p_{t+1} + r_{t+1} - p_{t} <= RU * u_{t} + SU * v_{t+1}
        """
        u_curr = self.u
        p_curr = self.p

        r = np.maximum(
                np.minimum(self.P_max * u_new - p_new,
                           self.RU * u_curr + self.SU * v_new + p_curr - p_new),
                0)
        return r

    def _compute_power_slack(self, p_new: np.ndarray, flow: np.ndarray, demand: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        flow_in = np.array([np.sum(flow[self.to_bus_lines[b]]) for b in self.buses])
        flow_out = np.array([np.sum(flow[self.from_bus_lines[b]]) for b in self.buses])
        flow_diff = flow_in - flow_out
        s = demand - np.array([np.sum(p_new[self.bus_gen[b]]) for b in self.buses]) - flow_diff
        underflow = np.maximum(0, s)
        overflow = - np.minimum(0, s)
        return overflow, underflow

    def _compute_production_reward(self, p_new):
        production_cost = np.sum(self.a * (p_new ** 2) + self.b * p_new + self.c)
        multiplier = 1.0
        if self._has_production_price_profile:
            multiplier = float(
                self.exogenous.at(self.t)["production_price_profile"]
            )
        return - multiplier * production_cost

    def _compute_startup_reward(self, v_new):
        return - np.sum(self.hot_cost * v_new)

    def _compute_shutdown_reward(self, w_new):
        return - np.sum(self.C_SD * w_new)

    def _compute_fulfillment_reward(self, overflow, underflow):
        return - self.C_LS * np.sum(
            threshold_violation(underflow, self.penalty_threshold)
        )

    def _compute_reservation_reward(self, reserve):
        shortfall = np.maximum(self.R - np.sum(reserve), 0)
        return - self.C_RP * threshold_violation(shortfall, self.penalty_threshold)

    def _forecast_demand(self) -> np.ndarray:
        return self.forecast_model.forecast(issue_time=self.t)

    def _forecast_production_price(self) -> np.ndarray:
        """Forecast the configured price multiplier from the current period."""

        return self.price_forecast_model.forecast(
            self.production_price_profile,
            start=min(self.t, self.T - 1),
            horizon=self.forecast_length,
        )

    def _compute_reward(self, u_new, v_new, w_new, p_new, flow_new, demand) -> np.float32:
        # compute the reserve
        reserve = self._compute_reserve(u_new, v_new, w_new, p_new)
        # compute the flow
        flow = flow_new
        # compute the power slack
        overflow, underflow = self._compute_power_slack(p_new, flow, demand)
        self.unmet_demand = float(np.sum(underflow))
        self.last_surplus_charge = float(
            self.surplus_charge * np.sum(overflow)
        )

        # compute the reward
        production_reward = self._compute_production_reward(p_new)
        startup_reward = self._compute_startup_reward(v_new)
        shutdown_reward = self._compute_shutdown_reward(w_new)
        load_shedding_reward = self._compute_fulfillment_reward(overflow, underflow)
        reserve_shortfall_reward = self._compute_reservation_reward(reserve)
        reward = (production_reward + startup_reward + shutdown_reward +
                        load_shedding_reward + reserve_shortfall_reward)
        reward -= self.last_surplus_charge
        return reward

    def _compute_cost(self, on_off: np.ndarray, power: np.ndarray, angle: np.ndarray,
                      demand: np.ndarray) -> np.int64:
        u_new = np.asarray(
            self._binary_commitment(on_off, normalized=False), dtype=np.float64
        )
        u_curr = self.u
        v_new, w_new = self._compute_vw(u_new, u_curr)
        p_new = u_new * np.minimum(np.maximum(power, self.P_min), self.P_max)
        p_curr = self.p
        pi_new = angle

        # compute cost (raw action)
        UT_violation, DT_violation, UT_cost, DT_cost = self._evaluate_UTDT(u_new, v_new, w_new)
        RampUp_violation, RampDown_violation, RampUp_cost, RampDown_cost = self._evaluate_Ramp(u_new, u_curr,
                                                                                               p_new, p_curr,
                                                                                               v_new, w_new)
        fmin_violation, fmax_violation, fmin_cost, fmax_cost = self._evaluate_capacity(pi_new)
        cost = UT_cost + DT_cost + RampUp_cost + RampDown_cost + fmin_cost + fmax_cost

        # Violation counts use exact positive residuals; charged costs use the
        # configured threshold gate inside each evaluator above.
        self.env_spec_log['Number of Minimum Up-time Violation'] += np.sum(UT_violation)
        self.env_spec_log['Penalty of Minimum Up-time Violation'] += UT_cost
        self.env_spec_log['Number of Minimum Down-time Violation'] += np.sum(DT_violation)
        self.env_spec_log['Penalty of Minimum Down-time Violation'] += DT_cost
        self.env_spec_log['Number of Ramping Up Violation'] += np.sum(RampUp_violation)
        self.env_spec_log['Penalty of Ramping Up Violation'] += RampUp_cost
        self.env_spec_log['Number of Ramping Down Violation'] += np.sum(RampDown_violation)
        self.env_spec_log['Penalty of Ramping Down Violation'] += RampDown_cost
        self.env_spec_log['Number of Flow Minimum Violation'] += np.sum(fmin_violation)
        self.env_spec_log['Penalty of Flow Minimum Violation'] += fmin_cost
        self.env_spec_log['Number of Flow Maximum Violation'] += np.sum(fmax_violation)
        self.env_spec_log['Penalty of Flow Maximum Violation'] += fmax_cost

        return cost

    def _get_terminated(self):
        if self.t >= self.T:
            self.terminated = True
        else:
            self.terminated = False

    def _scale_and_round_action(self, on_off, power, angle):
        if torch.is_tensor(on_off):
            if not bool(torch.isfinite(power).all().item()) or not bool(
                torch.isfinite(angle).all().item()
            ):
                raise ValueError("scaled power and angle actions must be finite")
            action_low = {key: torch.as_tensor(value, device=self._device) for key, value in self.action_low.items()}
            action_high = {key: torch.as_tensor(value, device=self._device) for key, value in self.action_high.items()}
            normalized_power = torch.clamp(power, min=-1.0, max=1.0)
            normalized_angle = torch.clamp(angle, min=-1.0, max=1.0)
        else:
            if not np.all(np.isfinite(np.asarray(power, dtype=np.float64))) or not np.all(
                np.isfinite(np.asarray(angle, dtype=np.float64))
            ):
                raise ValueError("scaled power and angle actions must be finite")
            action_low = {key: np.array(value) for key, value in self.action_low.items()}
            action_high = {key: np.array(value) for key, value in self.action_high.items()}
            normalized_power = np.clip(power, -1.0, 1.0)
            normalized_angle = np.clip(angle, -1.0, 1.0)

        on_off_rounded = self._binary_commitment(on_off, normalized=True)
        power_scaled = (normalized_power + 1) / 2 * (action_high["power"] - action_low["power"]) + action_low["power"]
        angle_scaled = (normalized_angle + 1) / 2 * (action_high["angle"] - action_low["angle"]) + action_low["angle"]
        return on_off_rounded, power_scaled, angle_scaled

    def step(self, action):
        if self.env_id == 'UC-v0':
            assert len(action) == 2 * self.num_gen  # on_off + power
            on_off = action[:self.num_gen]
            power = action[self.num_gen:]
            if torch.is_tensor(action):
                angle = torch.tensor([0], device=self._device)
            else:
                angle = np.array([0])
        elif self.env_id == 'UC-v1':
            assert len(action) == 2 * self.num_gen + self.num_bus - 1  # on_off + power + angle - 1 (exclude angle 1)
            on_off = action[:self.num_gen]
            power = action[self.num_gen:2 * self.num_gen]
            if torch.is_tensor(action):
                angle = torch.concatenate([torch.zeros(1, device=self._device), action[2 * self.num_gen:]])
            else:
                angle = np.concatenate([np.zeros(1), action[2 * self.num_gen:]])
        else:
            raise NotImplementedError

        if self.scale_action:
            on_off, power, angle = self._scale_and_round_action(on_off, power, angle)
        else:
            on_off = self._binary_commitment(on_off, normalized=False)

        on_off = on_off.detach().cpu().numpy() if torch.is_tensor(on_off) else on_off
        power = power.detach().cpu().numpy() if torch.is_tensor(power) else power
        angle = angle.detach().cpu().numpy() if torch.is_tensor(angle) else angle
        on_off = self._validate_binary_vector(on_off, "on_off action", self.num_gen)
        power = self._validate_finite_vector(power, "power action", self.num_gen)
        angle = self._validate_finite_vector(angle, "angle action", self.num_bus)
        demand = self.exogenous.at(self.t)["demand"]
        # now they are at the same time step, t+1

        # compute the cost of raw action
        # Keep CMDP cost transition-local, matching reward and the other
        # environments. Episode totals belong in an external rollout monitor.
        self.cost = self._compute_cost(on_off, power, angle, demand)

        # repair the action
        (repaired_u_new, repaired_v_new, repaired_w_new,
         repaired_p_new, repaired_flow_new) = self._repair_action(
             on_off, power, angle
         )

        # compute the reward
        self.reward = self._compute_reward(repaired_u_new, repaired_v_new, repaired_w_new,
                                           repaired_p_new, repaired_flow_new, demand)

        # update state
        self.t += 1
        self.pi = angle
        self.p_prev = self.p
        self.p = repaired_p_new
        self.u_prev = self.u
        self.u = repaired_u_new
        self.v, self.w = repaired_v_new, repaired_w_new
        self._roll_seq()  # u_seq, v_seq, w_seq
        if self.t < self.T:
            self.D_forecast = self._forecast_demand()
            if self._has_production_price_profile:
                self.production_price_forecast = self._forecast_production_price()
        state = self._get_state()

        self._get_terminated()

        return (
            state,
            self.reward - self.cost,  # reward (negative) "-" cost (positive)
            self.terminated,
            self.truncated,
            {
                "unmet_demand": self.unmet_demand,
                "surplus_charge": self.last_surplus_charge,
            }
        )

    @property
    def max_episode_steps(self) -> int:
        return self.T

    def render(self) -> Any:
        print("state:", f"{self._get_state(mode='dict')}")
        print("reward:", f"{self.reward}")
        print("cost:", f"{self.cost}")
        print("specification:", f"{self.env_spec_log}")

    def close(self) -> None:
        return None

    def load_config(self, path: str, env_id: str) -> dict:
        with open(path, 'r') as f:
            cfg = json.load(f)

        configured_surplus_charge = surplus_charge_from_config(cfg)

        base_cfg = cfg.get('common', {})
        if env_id in cfg:
            env_cfg = cfg[env_id]
        elif 'common' in cfg:
            raise ValueError(f"Config missing section for env_id '{env_id}'")
        else:
            env_cfg = cfg

        merged = {**base_cfg, **env_cfg}
        merged["surplus_charge"] = configured_surplus_charge

        def _int_keyed_dict(d):
            return {int(k): v for k, v in d.items()}

        if 'gen_bus' in merged:
            merged['gen_bus'] = _int_keyed_dict(merged['gen_bus'])
        if 'bus_gen' in merged:
            merged['bus_gen'] = {int(k): v for k, v in merged['bus_gen'].items()}
        if 'line_bus' in merged:
            merged['line_bus'] = {int(k): tuple(v) for k, v in merged['line_bus'].items()}
        if 'u0_seq' in merged:
            merged['u0_seq'] = {int(k): np.array(v, dtype=float) for k, v in merged['u0_seq'].items()}

        float_array_keys = {
            'B', 'F_max', 'F_min', 'Pi_max', 'Pi_min', 'pi0', 'loc', 'scale',
            'deterministic_demand', 'production_price_profile', 'P_max', 'P_min', 'a', 'b', 'c', 'RU', 'RD',
            'SU', 'SD', 'hot_cost', 'cold_cost', 'C_SD', 'u0_prev', 'u0',
            'p0_prev', 'p0'
        }
        int_array_keys = {'UT', 'DT', 'cold_hrs'}

        for key in float_array_keys:
            if key in merged:
                merged[key] = np.array(merged[key], dtype=float)
        for key in int_array_keys:
            if key in merged:
                merged[key] = np.array(merged[key], dtype=int)

        for key in [
            'penalty_factor_UT', 'penalty_factor_DT', 'penalty_factor_RampUp',
            'penalty_factor_RampDown', 'penalty_factor_fmin', 'penalty_factor_fmax',
            'penalty_threshold',
            'C_LS', 'C_RP', 'R'
        ]:
            if key in merged:
                merged[key] = float(merged[key])

        for key in ['T', 'num_gen', 'num_bus', 'num_line', 'forecast_length']:
            if key in merged:
                merged[key] = int(merged[key])

        if 'forecast_known_steps' in merged:
            merged['forecast_known_steps'] = int(merged['forecast_known_steps'])
        for key in ('forecast_noise_std', 'forecast_bias'):
            if key in merged:
                merged[key] = float(merged[key])

        return merged

    def set_seed(self, seed: int) -> None:
        self._seed = seed
        if hasattr(self, 'forecast_model'):
            self.forecast_model.reset(episode_rng(seed, "forecast:demand"))


class ForecastModel:
    """Compatibility wrapper around the shared seeded forecast model.

    ``model_type='normal'`` is realized by the environment once at reset. This
    wrapper then forecasts that fixed truth; it never resamples demand while a
    forecast window is read. The first lead is exact in every forecast mode.
    """

    def __init__(
        self,
        model_type,
        loc,
        scale,
        size,
        forecast_length,
        deterministic_demand,
        *,
        forecast_mode=None,
        known_steps=1,
        bias=0.0,
        noise_std=0.0,
        seed=None,
    ):
        self.model_type = model_type
        self.loc = loc
        self.scale = scale
        self.size = size
        self.forecast_length = forecast_length
        self.deterministic_demand = deterministic_demand
        self.model = None
        if forecast_mode is None and model_type in ("deterministic", "unbiased", "biased"):
            forecast_mode = model_type
        self.forecast_mode = forecast_mode
        self.known_steps = int(known_steps)
        self.bias = float(bias)
        self.noise_std = float(noise_std)
        self.seed = seed
        self._cursor = 0
        if SharedForecastModel is None:
            raise ImportError('environments.forecasting is required for forecast modes')
        self._shared = SharedForecastModel(
            ForecastConfig(
                mode=self.forecast_mode or "deterministic",
                known_steps=self.known_steps,
                bias=self.bias,
                noise_std=self.noise_std,
                clip_min=0.0,
            ),
            seed=seed,
        )
        self.reset(seed=seed)

    def reset(self, seed=None):
        self._cursor = 0
        self._shared.reset(seed)

    def forecast(self, issue_time=None):
        issue = self._cursor if issue_time is None else int(issue_time)
        values = self._shared.forecast(
            self.deterministic_demand,
            start=issue,
            horizon=self.forecast_length,
        )
        if issue_time is None:
            self._cursor += 1
        return values


def assign_env_config(self, kwargs):
    for key, value in kwargs.items():
        setattr(self, key, value)
    if hasattr(self, 'env_config'):
        for key, value in self.env_config.items():
            if hasattr(self, '_CONFIG_SCHEMA'):
                if key not in self._CONFIG_SCHEMA:
                    raise AttributeError(f"{self} has no config attribute, {key}")
                expected_type = self._CONFIG_SCHEMA[key]
                if not isinstance(value, expected_type):
                    raise TypeError(
                        f"Config '{key}' expects type {expected_type.__name__}, "
                        f"got {type(value).__name__}"
                    )
            # Check types based on default settings
            if hasattr(self, key):
                if isinstance(getattr(self, key), np.ndarray):
                    setattr(self, key, value if isinstance(value, np.ndarray) else np.array(value))
                else:
                    setattr(self, key,
                        type(getattr(self, key))(value))
            else:
                raise AttributeError(f"{self} has no attribute, {key}")
