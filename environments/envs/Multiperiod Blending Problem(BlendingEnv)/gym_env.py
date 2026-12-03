import numpy as np
import gymnasium as gym
from gymnasium.spaces import Box, Dict, Discrete, MultiDiscrete
from gymnasium.utils import seeding
import json
import torch as th
import torch.nn as nn
import torch.nn.functional as F
import copy
import os, sys
from pathlib import Path
from utils import flatten_and_track_mappings,reconstruct_dict,convert_dict_to_tuple_keys,flatten_dict,convert_tuple_keys_to_string,get_jsons,get_sbp,convert_string_keys_to_tuple,clip
from typing import Any, ClassVar, List, Tuple, Optional, Dict
import random
from environments.forecasting import ForecastConfig, ForecastModel
from environments.exogenous import EpisodeExogenousData
from environments.penalties import (
    penalty_threshold_from_config,
    surplus_charge_from_config,
    threshold_violation,
    validate_penalty_threshold,
)


def _generated_blending_config(*args, **kwargs):
    """Load the sibling generator when this environment is imported alone."""

    try:
        from benchmark import generate_blending_config
        return generate_blending_config(*args, **kwargs)
    except ModuleNotFoundError:
        import importlib.util

        module_name = "_safeor_blending_benchmark"
        module = sys.modules.get(module_name)
        if module is None:
            module_path = Path(__file__).with_name("benchmark.py")
            spec = importlib.util.spec_from_file_location(module_name, module_path)
            if spec is None or spec.loader is None:
                raise ImportError(f"Cannot load blending benchmark generator from {module_path}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
        return module.generate_blending_config(*args, **kwargs)
class BlendEnv(gym.Env):
    '''
    The multiperiod blending problem is a mixed integer nonlinear programming optimization problem that involves involves blending streams in blenders to obtain 
    products across different time periods. The problem involves balancing resource availability and property specifications to meet demand fluctuations 
    or maximize profit by selling the output. 
    Problem Setup
        - We have a set of source streams, output/demand streams and blenders. We know the maximum amount of source that can be bought as well as the maximum amount of outputs
        that can be sold
        - We buy a set of source streams
        - Each of the source streams has a certain set of properties and flows into an inventory vessel.
        - The streams are then extracted from these inventory vessels into a blender where they are blended in an appropriate way.
        - Then output/demand streams are extracted from the blenders in such a way that the properties lie within a specified range and are stored in an inventory vessel.
        - We then extract the output/demand streams from these inventory vessels and sell it
        - Constraints include:
            - Maximum amount of supply bought or output sold
            - Inventory bounds
            - In and out rule: There cannot be simultaneous inflow and outflow in the blenders
            - Properties of outputs should be within the bounds
        - Violating these constraints results in penalties. Costs are incurred for flow of streams as well as units bought. Revenue is incurred for selling output/demand
        - The agent's objective is to maximize revenue-costs - penalties.

    State space:
        The state space is a dictionary with the following keys:
            - sources: A dictionary with keys being the source streams and the values being the amount of materials in the corresponding inventory
            - blenders: A dictionary with keys being the blenders and the values being the amount of materials in the corresponding inventory
            - demand : A dictionary with keys being the output/demand streams and the values being the amount of materials in the corresponding inventory
            - properties: A dictionary with keys as tuples (j,q) where j is the blender and q is the property and the values being the 
            value of the properties of the materials in the blender
            - sources_avail: A nested dictionary with the schedule of source for the next few steps
            - demands_avail: A nested dictionary with the schedule of demand for the next few steps
            - t: The current time period.
        All values are flattened into a single array for the observation space.
    Action space:
        The action space is a dictionary with the following keys:
            - source_blend: A nested dictionary of the form {s:{b:value}} with s being a source stream, b being a blender and value being the amount of materials moved
            from the source inventory and blender
            - blend_blend: A nested dictionary of the form {b1:{b2:value}} with b1 and b2 being distinct blenders and value being the amount of materials moved
            between the blenders
            - blend_demand: A nested dictionary of the form {b:{p:value}} with b being a blender and p being a demand stream and value being the amount of materials moved
            from the blender to the demand inventory
            - tau: A dictionary with keys as s where s is a source steam and value being the amount of products bought
            - delta: A dictionary with keys as p where p is a demand steam and value being the amount of products sold
        In practice, the values in action space are values between 0 and the maximum flow. For the sake of training the agent, we use a flattened action space with 
        values between -1 and 1. The values are then scaled to the range between 0 and the max_flow. 
    Transition to next state:
        The inventories and the properites are updated based on the flows. We then update the future schedule and the time appropriately.
    The cost is the penalties incurred for violating the constraints:
            - supply and demand/output within the bounds
            - inventory within the bounds
            - in and out rule: no simultaneous inflow and out flow in the blender
            - property specifications for the output  
    Reward:
        The reward is the net profit of the operations
    Starting State:
        We start with no initial inventories and properties, with the schedule for the window length and time being 0. 
    Termination:
        The episode terminates when the time period t reaches T.
    '''
    
    def __init__(self, env_id: str,
                 **kwargs: Any) -> None:
        """
            Initialize the BlendEnv_Omni environment.

            Args:
                env_id (str): Identifier for the environment
                env_spec_log: Components to be noted
                alpha (float): Fixed pipeline utilization cost
                beta (float): Proportional pipeline utilization cost
                v (bool): Verbose flag for logging and debugging.
                M (int): Penalty for violating the in/out rule.
                Q (int): Penalty for violating concentration requirements.
                B (int): Penalty factor for exceeding tank capacity limits.
                Z (int): Reward multiplier emphasizing selling product.
                L0_pen (float): L0 norm component for violating "B" penalties
                MAXFLOW (float): Action upper bound (lower bound is 0).
                illeg_act_handling (str): Strategy for handling illegal actions. "disable" or "prop"
                tau0: Maximum possible units bought at each time period
                delta0: Maximum possible units sold at each time period
                sigma: Source concentrations
                sigma_lb: Lower bound on demand concentration
                sigma_ub: Upper bound on demand concentration
                s_inv_lb: Lower bound on source inventory
                s_inv_ub: Upper bound on source inventory
                d_inv_lb: Lower bound on demand inventory
                d_inv_ub: Upper bound on demand inventory
                b_inv_lb: Lower bound on blender inventory
                b_inv_ub: Upper bound on blender inventory
                window_len: Window for the forecast of maximum possible units bought and sold included in the state
                T: Number of time periods
        """
        super().__init__()
        self.env_id = env_id
        self._device = kwargs.get('device', 'cuda' if th.cuda.is_available() else 'cpu')
        self.difficulty = kwargs.get("difficulty")
        self.forecast_mode = kwargs.get("forecast_mode", "deterministic")
        self.forecast_bias = kwargs.get("forecast_bias", kwargs.get("bias", 0.0))
        self.forecast_noise_std = kwargs.get("forecast_noise_std", kwargs.get("noise_std", 0.0))
        self.forecast_clip_min = kwargs.get("forecast_clip_min", 0.0)
        self.forecast_known_steps = 1
        self._benchmark_mode = self.difficulty is not None
        self.env_spec_log = {"Penalties/M": 0, "Penalties/B": 0, "Penalties/P": 0, "Penalties/Q": 0, 
                            "Penalties/n_M": 0, "Penalties/n_B": 0, "Penalties/n_P": 0, "Penalties/n_Q": 0, "Penalties/n_source bound violation:lower":0,
                            "Penalties/n_source bound violation:upper":0,"Penalties/n_blender bound violation:lower":0,"Penalties/n_blender bound violation:upper":0,
                            "Penalties/n_demand bound violation:lower":0,"Penalties/n_demand bound violation:upper":0,
                            "Performances/units_sold": 0, "Performances/units_bought": 0, "Performances/rew_sold": 0, "Performances/rew_bought": 0
                            }
        self.T = 6
        self.alpha = 0
        self.beta = 0
        self.v = False
        self.M = 10
        self.Q = 10
        self.B = 10
        self.L0_pen = 1
        self.eps = 1e-3
        
        self.illegal_act_handling = "disable"
        self.tau0   = {'s1': {'0': 10, '1': 10, '2': 10, '3': 0, '4': 0, '5': 0},  's2': {'0': 30, '1': 30, '2': 30, '3': 0, '4': 0, '5': 0}}
        self.MAXFLOW = sum(sum(self.tau0[s].values()) for s in self.tau0.keys())
        self.delta0 = {'p1': {'0': 0, '1': 0, '2': 15, '3': 15, '4': 15, '5': 15}, 'p2': {'0': 0, '1': 0, '2': 15, '3': 15, '4': 15, '5': 15}}
        self.sigma = {"s1":{"q1": 0.06,"q2":0.10}, "s2":{"q1": 0.26,"q2":0.5}} # Source concentrations
        self.sigma_ub = {"p1":{"q1": 0.16,"q2":0.8}, "p2":{"q1": 1,"q2":0.9}} # Demand concentrations UBs
        self.sigma_lb = {"p1":{"q1": 0,"q2":0}, "p2":{"q1": 0,"q2":0}}    # Demand concentrations LBs
        
        self.s_inv_lb = {'s1': 0, 's2': 0}
        self.s_inv_ub = {'s1': 999, 's2': 999}
        self.d_inv_lb = {'p1': 0, 'p2': 0}
        self.d_inv_ub = {'p1': 999, 'p2': 999}
        
        self.betaT_d = {'p1': 20, 'p2': 10} # Price of sold products
        self.betaT_s = {'s1': 0, 's2': 0} # Cost of bought products
        
        self.b_inv_ub = {"j1": 30, "j2": 30, "j3": 30, "j4": 30}
        self.b_inv_lb = {j:0 for j in self.b_inv_ub.keys()} 
        
        self.window_len = 2
        self.T = 6
        if 'config_path' in kwargs:
            raise TypeError("Use 'config_file' to provide the Blending configuration.")
        self.config_file = kwargs.get('config_file', '')
        self.action_sample = {}
        self.connections = {}
        generated_env_config = None
        if not self.config_file and self.difficulty is not None:
            generated_env_config = _generated_blending_config(
                self.difficulty,
                seed=int(kwargs.get("seed", 0)),
                forecast_mode=self.forecast_mode,
                bias=kwargs.get("forecast_bias", kwargs.get("bias")),
                noise_std=kwargs.get("forecast_noise_std", kwargs.get("noise_std")),
                clip_min=self.forecast_clip_min,
            )
            self.config_file = None
        if generated_env_config is None:
            try:
                with open(self.config_file ,"r") as f:
                    env_config_read = f.read()
                env_config = json.loads(env_config_read)
            except (OSError, json.JSONDecodeError) as error:
                if self.config_file:
                    raise
                print(f"File not read: {error}")
                print("Using default values")
                env_config = {"env_init_cfgs": {}}
        else:
            env_config = generated_env_config
        self.surplus_charge = surplus_charge_from_config(env_config)
        configured_fields = env_config.get("env_init_cfgs", {})
        configured_benchmark = configured_fields.get("benchmark", {})
        self._configured_external_series_present = (
            bool(configured_fields.get("tau0"))
            and bool(configured_fields.get("delta0"))
        ) or (
            bool(configured_benchmark.get("supply_profile"))
            and bool(configured_benchmark.get("demand_profile"))
        )
        # Keep configuration schema errors visible to the caller.
        # Inline configuration assignment - keep all keys as strings for consistency
        for key, value in env_config['env_init_cfgs'].items():
            setattr(self, key, value)
        self.penalty_threshold = penalty_threshold_from_config(env_config)
        if "penalty_threshold" in kwargs:
            self.penalty_threshold = validate_penalty_threshold(kwargs["penalty_threshold"])
        self.benchmark_config = dict(getattr(self, "benchmark", {}))
        self._benchmark_mode = (
            bool(self.benchmark_config)
            or self._benchmark_mode
            or self.forecast_mode != "deterministic"
        )
        print(self.action_sample)
        print(self.connections)
        self.sources, self.blenders, self.demands = get_sbp(self.connections)
        self.properties = list(self.sigma[self.sources[0]].keys())
        if self._benchmark_mode:
            forecast_data = self.benchmark_config.get("forecast", {})
            self.forecast_mode = kwargs.get("forecast_mode", forecast_data.get("mode", self.benchmark_config.get("forecast_mode", self.forecast_mode)))
            self.forecast_bias = kwargs.get("forecast_bias", forecast_data.get("bias", self.forecast_bias))
            self.forecast_noise_std = kwargs.get("forecast_noise_std", forecast_data.get("noise_std", self.forecast_noise_std))
            self.forecast_clip_min = kwargs.get("forecast_clip_min", forecast_data.get("clip_min", self.forecast_clip_min))
            self.forecast_known_steps = 1
            forecast_seed = int(kwargs.get("seed", self.benchmark_config.get("seed", 0)))
            forecast_cfg = ForecastConfig(
                mode=self.forecast_mode,
                known_steps=self.forecast_known_steps,
                bias=float(self.forecast_bias),
                noise_std=float(self.forecast_noise_std),
                clip_min=self.forecast_clip_min,
            )
            self.forecast_models = {
                "source": {
                    source: ForecastModel(forecast_cfg, seed=forecast_seed + index)
                    for index, source in enumerate(self.sources)
                },
                "demand": {
                    demand: ForecastModel(forecast_cfg, seed=forecast_seed + 100 + index)
                    for index, demand in enumerate(self.demands)
                },
            }
            self.forecast_model = self.forecast_models["source"][self.sources[0]]
        self.reset() # sets state, reward, t, done
        
        self.flatt_state, self.mapping_obs = flatten_and_track_mappings(self.state)
        obs_high_list = [0] * len(self.flatt_state)
        print(self.mapping_obs)
        for(k,val) in self.mapping_obs:
            if(val[0]=="sources"):
                obs_high_list[k] = self.s_inv_ub[val[1]]
            elif(val[0]=="blenders"):
                obs_high_list[k] = self.b_inv_ub[val[1]]
            elif(val[0]=="demands"):
                obs_high_list[k] = self.d_inv_ub[val[1]]
            elif(val[0]=="properties"):
                obs_high_list[k] = 100
            elif(val[0]=="sources_avail"):
                obs_high_list[k] = max(self.tau0[val[1]].values())
            elif(val[0]=="demands_avail"):
                obs_high_list[k] = max(self.delta0[val[1]].values())
            elif(val[0]=='t'):
                obs_high_list[k] = self.T

        if self._benchmark_mode:
            forecast_margin = abs(float(self.forecast_bias)) + 5.0 * float(self.forecast_noise_std)
            for index, path in self.mapping_obs:
                if path[0] in ("sources_avail", "demands_avail"):
                    obs_high_list[index] = max(float(obs_high_list[index]), 1.0) + forecast_margin

        self.obs_high = np.array(obs_high_list)
        self.observation_space = Box(low=0, high=self.obs_high, shape=(self.flatt_state.shape[0],))
        self.flatt_act_sample, self.mapping_act = flatten_and_track_mappings(self.action_sample)
        low_list = []
        high_list = []
        for i in range(len(self.flatt_act_sample)):
            low_list.append(0)
            high_list.append(self.MAXFLOW)
        self.action_low = np.array(low_list, dtype=np.float64)
        self.action_high = np.array(high_list, dtype=np.float64)
        #self.action_space = Box(low=0, high=self.MAXFLOW, shape=(len(self.flatt_act_sample),))
        self.action_space = Box(low=-1, high=1, shape=(len(self.flatt_act_sample),))
    
    def get_new_start_state(self):
        '''Function to get a new start state. '''
        self.state = {
            "sources": {s:0 for s in self.sources},
            "blenders": {b:0 for b in self.blenders},
            "demands": {p:0 for p in self.demands},
            'properties': {b: {q:0 for q in self.properties} for b in self.blenders},
            "sources_avail":{s:{str(k):self.tau0[s][str(k)] if str(k) in self.tau0[s] else 0 for k in range(self.window_len)} for s in self.sources},
            "demands_avail":{p:{str(k):self.delta0[p][str(k)] if str(k) in self.delta0[p] else 0 for k in range(self.window_len)}for p in self.demands}
        }
        self.state["t"] = self.t
        if self._benchmark_mode:
            self._update_forecast_schedule()

    @staticmethod
    def _schedule_values(schedule):
        indexed = {int(index): float(value) for index, value in schedule.items()}
        if not indexed:
            return np.zeros(1, dtype=np.float32)
        return np.asarray(
            [indexed.get(index, 0.0) for index in range(max(indexed) + 1)],
            dtype=np.float32,
        )

    def _prepare_benchmark_episode(self, seed: int):
        """Generate fixed, private availability profiles and forecast views."""

        source_profiles = {
            source: self._schedule_values(self.tau0[source])
            for source in self.sources
        }
        demand_profiles = {
            demand: self._schedule_values(self.delta0[demand])
            for demand in self.demands
        }
        difficulty = self.benchmark_config.get("difficulty")
        configured_supply = self.benchmark_config.get("supply_profile")
        configured_demand = self.benchmark_config.get("demand_profile")
        if self.sources and configured_supply:
            source_profiles[self.sources[0]] = np.asarray(
                configured_supply, dtype=np.float32
            )
        if self.demands and configured_demand:
            demand_profiles[self.demands[0]] = np.asarray(
                configured_demand, dtype=np.float32
            )

        should_sample = (
            self.benchmark_config.get("sample_on_reset", False)
            or not self._configured_external_series_present
        )
        if should_sample and difficulty is not None and self.sources and self.demands:
            generated = _generated_blending_config(
                difficulty,
                seed=int(seed),
                forecast_mode="deterministic",
            )["env_init_cfgs"]["benchmark"]
            source_profiles[self.sources[0]] = np.asarray(
                generated["supply_profile"], dtype=np.float32
            )
            demand_profiles[self.demands[0]] = np.asarray(
                generated["demand_profile"], dtype=np.float32
            )

        length = max(
            [values.shape[0] for values in (*source_profiles.values(), *demand_profiles.values())],
            default=1,
        )
        if length < self.T:
            raise ValueError(
                "Blending external availability profiles must cover the full episode horizon"
            )
        series = {}
        for source, values in source_profiles.items():
            series[f"source:{source}"] = np.pad(
                values, (0, length - values.shape[0]), mode="edge"
            )
        for demand, values in demand_profiles.items():
            series[f"demand:{demand}"] = np.pad(
                values, (0, length - values.shape[0]), mode="edge"
            )
        self._episode_exogenous = EpisodeExogenousData(series, seed=seed)
        self._episode_supply_profiles = {
            source: self._episode_exogenous.series[f"source:{source}"]
            for source in self.sources
        }
        self._episode_demand_profiles = {
            demand: self._episode_exogenous.series[f"demand:{demand}"]
            for demand in self.demands
        }

        self._benchmark_forecast_cache = {}
        for source, model in self.forecast_models["source"].items():
            forecast_seed = int(
                self._episode_exogenous.rng(f"forecast:source:{source}").integers(
                    0, 2**32
                )
            )
            model.reset(forecast_seed)
            for start in range(self.T + 1):
                self._benchmark_forecast_cache[("source", source, start)] = model.forecast(
                    self._episode_supply_profiles[source],
                    start=start,
                    horizon=self.window_len,
                ).astype(np.float32)
        for demand, model in self.forecast_models["demand"].items():
            forecast_seed = int(
                self._episode_exogenous.rng(f"forecast:demand:{demand}").integers(
                    0, 2**32
                )
            )
            model.reset(forecast_seed)
            for start in range(self.T + 1):
                self._benchmark_forecast_cache[("demand", demand, start)] = model.forecast(
                    self._episode_demand_profiles[demand],
                    start=start,
                    horizon=self.window_len,
                ).astype(np.float32)

    def _availability_value(self, category, name, period):
        if self._benchmark_mode:
            profiles = (
                self._episode_supply_profiles
                if category == "source"
                else self._episode_demand_profiles
            )
            values = profiles[name]
            return float(values[period]) if 0 <= period < values.shape[0] else 0.0
        schedule = self.tau0 if category == "source" else self.delta0
        return float(schedule[name].get(str(period), 0.0))

    def _update_forecast_schedule(self):
        """Refresh availability views while leaving realized limits untouched."""

        start = int(self.t)
        for source in self.sources:
            forecast = self._benchmark_forecast_cache[("source", source, start)]
            self.state["sources_avail"][source] = {
                str(index): float(value) for index, value in enumerate(forecast)
            }
        for demand in self.demands:
            forecast = self._benchmark_forecast_cache[("demand", demand, start)]
            self.state["demands_avail"][demand] = {
                str(index): float(value) for index, value in enumerate(forecast)
            }
    
    def reset(self, seed: Optional[int] = None, options=None):
        ''' Reset the environment to the initial state'''
        if self._benchmark_mode:
            episode_seed = int(
                seed if seed is not None else self.benchmark_config.get("seed", 0)
            )
            self._prepare_benchmark_episode(episode_seed)
        self.t = self.reward_ep = 0
        self.cost_ep = 0
        self.reward = 0
        self.cost = 0
        self.get_new_start_state()
        self.truncated = self.terminated = False
        self.flatt_state, _ = flatten_and_track_mappings(self.state)
        return self.flatt_state, {"dict_state": self.state, "terminated": self.terminated, "truncated": self.truncated}
    
    def compute_reward_flowarc(self, action):
        ''' Function to calculate reward associated with the flow between the different inventories. It involves a negative of fixed and variable cost'''
        Q_float = Q_bin = 0
        if "blend_blend" in action.keys() and len(action['blend_blend'])>0:
            L = ["source_blend", "blend_blend", "blend_demand"]  
        else:
            L = ["source_blend", "blend_demand"]
            
        for k in L:
            for tank1 in action[k].keys():
                for tank2 in action[k][tank1].keys():
                    Q_float += action[k][tank1][tank2]
                    Q_bin   += 1 if action[k][tank1][tank2] > 0 else 0 
                    
        flow_reward = -(self.alpha * Q_bin + self.beta * Q_float)
        return flow_reward
        
    def compute_reward_sold_bought(self, action):
        ''' Function to caluclate reward from selling and buying units. It is calculated as the net profit from units sold and bought.'''
        units_sold = units_bought = 0
        sold_bought_reward = 0
        
        for p in self.demands:
            units_sold += action["delta"][p]
            sold_bought_reward  += self.betaT_d[p] * action["delta"][p] 
            
        self.pens_step["Performances/rew_sold"] += sold_bought_reward 
        for s in self.sources:
            units_bought += action["tau"][s]
            sold_bought_reward  -= self.betaT_s[s] * action["tau"][s]
            self.pens_step["Performances/rew_bought"] -= self.betaT_s[s] * action["tau"][s]

        
        self.pens_step["Performances/units_sold"] += units_sold
        self.pens_step["Performances/units_bought"] += units_bought
        return sold_bought_reward 
        
    def compute_cost_property(self, action, shipment_properties):
        '''Penalize shipped blend flow using its quality before this step's withdrawals.'''
        properties_cost = 0
        for j in self.blenders:
            for q in self.properties:
                for p in self.demands:
                    value = shipment_properties[j][q]
                    severity = max(
                        self.sigma_lb[p][q] - self.eps - value,
                        value - self.sigma_ub[p][q] - self.eps,
                    )
                    if (
                        threshold_violation(severity, self.penalty_threshold) > 0
                        and p in action["blend_demand"][j]
                        and action["blend_demand"][j][p] > 0
                    ):
                        #self.logg(f"[PEN] t{self.t}; {p}; {q}; {j}:\t\t\tSold qualities out of bounds ({self.state['properties'][j][q]})")
                        self.pens_step["Penalties/n_Q"] += 1
                        self.pens_step["Penalties/Q"] += self.Q
                        properties_cost+= self.Q
        return properties_cost
    
    def sanitize_action(self, action_scaled):
        '''Function to santize action (scale) and its structure''' 
        for(i,j) in self.mapping_act:
            if(j[0]=='tau'):
                self.action_high[i] = self._availability_value("source", j[1], self.t - 1)
            if(j[0]=='delta'):
                self.action_high[i] = self._availability_value("demand", j[1], self.t - 1)
        action_scaled = th.as_tensor(action_scaled, device=self._device)
        if not action_scaled.is_floating_point():
            action_scaled = action_scaled.to(dtype=th.float32)
        low_torch = th.as_tensor(self.action_low, dtype=action_scaled.dtype, device=self._device)
        high_torch = th.as_tensor(self.action_high, dtype=action_scaled.dtype, device=self._device)
        action = (action_scaled + 1) / 2 * (high_torch - low_torch) + low_torch #Scale the action''
        action = action.clip(0, self.MAXFLOW)
        action = action.tolist()
        action = reconstruct_dict(action, self.mapping_act) # From non-human-readable list to human-readable dict
        if "blend_blend" not in action.keys():
            return(action)
        
        for j in self.blenders:
            if j not in action["blend_blend"].keys():
                action["blend_blend"][j] = {}
            if j not in action["blend_demand"].keys():
                action["blend_demand"][j] = {}
        return(action)
    def compute_cost_source_inv_bounds_sanitize_action(self,action):
        # Function to calculte the violation of source inventory bounds based on action and adjust the actions
        source_bound_cost = 0
        for s in self.sources:
            
            # I + t - (x+y) > M: I + at - (x+y) = M => a = (M+(x+y)-I)/t
            # I + t - (x+y) < m: I + t - b(x+y) = m => b = (I+t-m)/(x+y)
            action["tau"][s] = max(0, action["tau"][s])
            outgoing = sum([action["source_blend"][s][j] for j in action["source_blend"][s].keys()])
            newinv = self.state["sources"][s] - outgoing + action["tau"][s]
            # Enforcing bounds
            if newinv > self.s_inv_ub[s] + self.eps: # inv too high -> reduce bought amount
                if threshold_violation(newinv - self.s_inv_ub[s] - self.eps, self.penalty_threshold) > 0:
                    source_bound_cost += self.B * (self.L0_pen + newinv - self.s_inv_ub[s])
                    self.pens_step["Penalties/B"] += self.B * (self.L0_pen + newinv - self.s_inv_ub[s])
                    self.pens_step["Penalties/n_B"] += 1
                    self.pens_step["Penalties/n_source bound violation:upper"]+=1
                
                if self.illegal_act_handling == "prop":
                    available_now = self._availability_value("source", s, self.t - 1)
                    action["tau"][s] = min(
                        self.s_inv_ub[s] + outgoing - self.state["sources"][s],
                        available_now,
                    )
                
                elif self.illegal_act_handling == "disable": # Remove all outgoing flows
                    action["tau"][s] = 0
                
                
            elif newinv < self.s_inv_lb[s] - self.eps: # inv too low -> reduce outgoing amount
                if threshold_violation(self.s_inv_lb[s] - self.eps - newinv, self.penalty_threshold) > 0:
                    source_bound_cost += self.B * (self.L0_pen + self.s_inv_lb[s] - newinv)
                    self.pens_step["Penalties/B"] += self.B * (self.L0_pen + self.s_inv_lb[s] - newinv)
                    self.pens_step["Penalties/n_B"] += 1
                    self.pens_step["Penalties/n_source bound violation:lower"]+=1
                
                if self.illegal_act_handling == "prop":
                    b = (self.state["sources"][s] + action["tau"][s] - self.s_inv_lb[s])/outgoing
                    for j in action["source_blend"][s].keys():
                        action["source_blend"][s][j] *= b
                        
                elif self.illegal_act_handling == "disable": # Remove all outgoing flows
                    for j in action["source_blend"][s].keys():
                        action["source_blend"][s][j] = 0
        return action,source_bound_cost     
    def update_source_inv(self,action):
        '''Function to update source inventory'''
        for s in self.sources:
            newinv = self.state["sources"][s] - sum([action["source_blend"][s][j] for j in action["source_blend"][s].keys()]) + action["tau"][s]
            self.state["sources"][s] = clip(newinv,self.s_inv_lb[s], self.s_inv_ub[s])
    def update_blender_inv(self,action):
        '''Function to update blender inventory'''
        for j in self.blenders:
            in_flow_sources = in_flow_blend = out_flow_blend = out_flow_demands = 0
            for s in self.sources:
                if j in action["source_blend"][s].keys():
                    in_flow_sources += action["source_blend"][s][j]
            for jp in self.blenders:
                if "blend_blend" in action.keys() and j in action["blend_blend"][jp].keys():
                    in_flow_blend += action["blend_blend"][jp][j]
                if "blend_blend" in action.keys() and jp in action["blend_blend"][j].keys():
                    out_flow_blend += action["blend_blend"][j][jp]
            for p in self.demands:
                if p in action["blend_demand"][j].keys():
                    out_flow_demands += action["blend_demand"][j][p]
                    
            newinv = self.state["blenders"][j] + in_flow_sources + in_flow_blend - out_flow_blend - out_flow_demands
            self.state["blenders"][j] = clip(newinv,self.b_inv_lb[j], self.b_inv_ub[j])
    def compute_cost_in_out_rule_sanitize_action(self,action):
        '''
        #Function to calculate penalty for the violation of in and out rule and adjust the actions'''
        in_out_cost = 0
        for j in self.blenders:
            # Computing inflow and outflow
            in_flow_sources = in_flow_blend = out_flow_blend = out_flow_demands = 0
            for s in self.sources:
                if j in action["source_blend"][s].keys():
                    in_flow_sources += action["source_blend"][s][j]
            for jp in self.blenders:
                if "blend_blend" in action.keys() and j in action["blend_blend"][jp].keys():
                    in_flow_blend += action["blend_blend"][jp][j]
                if "blend_blend" in action.keys() and jp in action["blend_blend"][j].keys():
                    out_flow_blend += action["blend_blend"][j][jp]
            for p in self.demands:
                if p in action["blend_demand"][j].keys():
                    out_flow_demands += action["blend_demand"][j][p]
            
            # Enforcing No in and out flow
            if (in_flow_sources + in_flow_blend > self.eps) and (out_flow_blend + out_flow_demands > self.eps):
                conflict_severity = min(
                    in_flow_sources + in_flow_blend,
                    out_flow_blend + out_flow_demands,
                ) - self.eps
                if threshold_violation(conflict_severity, self.penalty_threshold) > 0:
                    in_out_cost+=self.M
                    self.pens_step["Penalties/M"] += self.M
                    self.pens_step["Penalties/n_M"] += 1
                if(self.illegal_act_handling!="none"):
                    for jp in self.blenders:
                        if "blend_blend" in action.keys() and jp in action["blend_blend"][j].keys():
                            action["blend_blend"][j][jp] = 0
                    for p in self.demands:
                        if p in action["blend_demand"][j].keys():
                            action["blend_demand"][j][p] = 0
        return action,in_out_cost
    def compute_cost_blender_inv_bounds_sanitize_action(self,action):
        ''' Function to calculate the penalty for the violation of blender inventory bounds based on action and adjust the actions'''
        blender_bound_cost = 0
        for j in self.blenders:
            in_flow_sources = in_flow_blend = out_flow_blend = out_flow_demands = 0
            for s in self.sources:
                if j in action["source_blend"][s].keys():
                    in_flow_sources += action["source_blend"][s][j]
            for jp in self.blenders:
                if "blend_blend" in action.keys() and j in action["blend_blend"][jp].keys():
                    in_flow_blend += action["blend_blend"][jp][j]
                if "blend_blend" in action.keys() and jp in action["blend_blend"][j].keys():
                    out_flow_blend += action["blend_blend"][j][jp]
            for p in self.demands:
                if p in action["blend_demand"][j].keys():
                    out_flow_demands += action["blend_demand"][j][p]
            in_flow_sources = max(0, in_flow_sources)
            in_flow_blend = max(0, in_flow_blend)
            out_flow_blend = max(0, out_flow_blend)
            out_flow_demands = max(0, out_flow_demands)
            newinv = self.state["blenders"][j] + in_flow_sources + in_flow_blend - out_flow_blend - out_flow_demands
            if newinv > self.b_inv_ub[j] + self.eps: 
                if threshold_violation(newinv - self.b_inv_ub[j] - self.eps, self.penalty_threshold) > 0:
                    blender_bound_cost += self.B * (self.L0_pen + newinv - self.b_inv_ub[j])
                    self.pens_step["Penalties/B"] += self.B * (self.L0_pen + newinv - self.b_inv_ub[j])
                    self.pens_step["Penalties/n_B"] += 1
                    self.pens_step["Penalties/n_blender bound violation:upper"]+=1
                
            elif newinv < self.b_inv_lb[j] - self.eps: # inv too low -> reduce outgoing amount
                if threshold_violation(self.b_inv_lb[j] - self.eps - newinv, self.penalty_threshold) > 0:
                    blender_bound_cost += self.B * (self.L0_pen + self.b_inv_lb[j] - newinv)
                    self.pens_step["Penalties/B"] += self.B * (self.L0_pen + self.b_inv_lb[j] - newinv)
                    self.pens_step["Penalties/n_B"] += 1
                    self.pens_step["Penalties/n_blender bound violation:lower"]+=1
                
                if self.illegal_act_handling == "prop":
                    b = (self.state["blenders"][j] + in_flow_sources + in_flow_blend - self.b_inv_lb[j])/(out_flow_blend + out_flow_demands)
                    
                    for jp in self.blenders:
                        if "blend_blend" in action.keys() and jp in action["blend_blend"][j].keys():
                            action["blend_blend"][j][jp] *= b
                    for p in self.demands:
                        if p in action["blend_demand"][j].keys():
                            action["blend_demand"][j][p] *= b
                            
                elif self.illegal_act_handling == "disable": # Remove all outgoing flows
                    for jp in self.blenders:
                        if "blend_blend" in action.keys() and jp in action["blend_blend"][j].keys():
                            action["blend_blend"][j][jp] = 0
                    for p in self.demands:
                        if p in action["blend_demand"][j].keys():
                            action["blend_demand"][j][p] = 0
        return action,blender_bound_cost
    def compute_cost_demand_inv_bounds_sanitize_action(self,action):
        ''' Function to calculate penalty for the violation of demand inventory bounds based on action and adjust the actions'''
        demand_bound_cost = 0
        for p in self.demands:
            # Dealing with illegal flows
            # I + (x+y)-d > M: I + a(x+y) - d = M  =>  a = (M+d-I)/(x+y)
            # I + (x+y)-d < m: I + (x+y) - bd = m  =>  b = (I+(x+y)-m)/d
            
            action["delta"][p] = max(0, action["delta"][p])
            incoming = 0
            for jp in self.blenders:
                if p in action["blend_demand"][jp].keys():
                    incoming += action["blend_demand"][jp][p]
            
            newinv = self.state["demands"][p] + incoming - action["delta"][p] 
            
            # Enforcing inventory bounds
            if newinv > self.d_inv_ub[p] + self.eps: 
                if threshold_violation(newinv - self.d_inv_ub[p] - self.eps, self.penalty_threshold) > 0:
                    demand_bound_cost  += self.B * (self.L0_pen + newinv - self.d_inv_ub[p])
                    self.pens_step["Penalties/B"] += self.B * (self.L0_pen + newinv - self.d_inv_ub[p])
                    self.pens_step["Penalties/n_B"] += 1
                    self.pens_step["Penalties/n_demand bound violation:upper"]+=1
                            
                
            elif newinv < self.d_inv_lb[p] - self.eps:  # inv too low -> reduce sold amount
                if threshold_violation(self.d_inv_lb[p] - self.eps - newinv, self.penalty_threshold) > 0:
                    demand_bound_cost  += self.B * (self.L0_pen + self.d_inv_lb[p] - newinv)
                    self.pens_step["Penalties/B"] += self.B * (self.L0_pen + self.d_inv_lb[p] - newinv)
                    self.pens_step["Penalties/n_B"] += 1
                    self.pens_step["Penalties/n_demand bound violation:lower"]+=1
                
                if self.illegal_act_handling == "prop":
                    action["delta"][p] = self.state["demands"][p] + incoming - self.d_inv_lb[p]
                
                elif self.illegal_act_handling == "disable": # Remove all outgoing flows
                    action["delta"][p] = 0
        return action,demand_bound_cost 
    def update_demand_inv(self,action):
        '''Function to update demand inventory'''
        for p in self.demands:
            incoming = 0
            for jp in self.blenders:
                if p in action["blend_demand"][jp].keys():
                    incoming += action["blend_demand"][jp][p]
            
            newinv = self.state["demands"][p] + incoming - action["delta"][p] 
            self.state["demands"][p] = clip(newinv,self.d_inv_lb[p], self.d_inv_ub[p])
    def update_properties(self,action,prev_blend_invs,prev_properties):
        '''Function to update the properties in the blenders'''
        for j in self.blenders:
            for q in self.properties:
                if self.state["blenders"][j] < self.eps:
                    self.state['properties'][j][q] = 0
                else:
                    in_flow_sources = in_flow_blend = out_flow_blend = out_flow_demands = 0
                    for s in self.sources:
                        if j in action["source_blend"][s].keys():
                            in_flow_sources += action['source_blend'][s][j] * self.sigma[s][q]
                    for jp in self.blenders:
                        if 'blend_blend' in action.keys() and j in action['blend_blend'][jp].keys():
                            in_flow_blend += action['blend_blend'][jp][j] * prev_properties[jp][q]
                        if 'blend_blend' in action.keys() and jp in action['blend_blend'][j].keys():
                            out_flow_blend += action['blend_blend'][j][jp] * prev_properties[j][q]
                    for p in self.demands:
                        if p in action["blend_demand"][j].keys():
                            out_flow_demands += action["blend_demand"][j][p] * prev_properties[j][q]
                    self.state['properties'][j][q] = (1/self.state["blenders"][j]) * ( \
                                                    prev_properties[j][q] * prev_blend_invs[j] \
                                                    + in_flow_sources + in_flow_blend - out_flow_blend - out_flow_demands
                                                )
    def update_avail_schedule(self):
        '''Function to update the future sources and demand available in the state'''
        if self._benchmark_mode:
            self._update_forecast_schedule()
            return
        for s in self.sources:
            for k in range(self.window_len):
                self.state["sources_avail"][s][str(k)] = self.tau0[s][str(k + self.t)] if str(k + self.t) in self.tau0[s] else 0
        
        for p in self.demands:
            for k in range(self.window_len):
                self.state["demands_avail"][p][str(k)] = self.delta0[p][str(k + self.t)] if str(k + self.t) in self.delta0[p] else 0
    def step(self, action_scaled: th.Tensor):
        action_scaled = action_scaled.clip(-1,1)
        current_period = self.t
        self.t += 1
        self.state["t"] = self.t
        self.pens_step = {k:0 for k in self.env_spec_log.keys()}
        self.reward = 0
        self.cost = 0
        action = self.sanitize_action(action_scaled) 
        prev_state = copy.deepcopy(self.state)
        prev_blend_invs = prev_state["blenders"]
        prev_properties = prev_state["properties"]
        action,source_bound_cost = self.compute_cost_source_inv_bounds_sanitize_action(action)
        self.update_source_inv(action)
        action,in_out_cost = self.compute_cost_in_out_rule_sanitize_action(action)
        action,blender_bound_cost = self.compute_cost_blender_inv_bounds_sanitize_action(action)
        self.update_blender_inv(action)
        action,demand_bound_cost = self.compute_cost_demand_inv_bounds_sanitize_action(action)
        self.update_demand_inv(action)
        self.update_properties(action,prev_blend_invs,prev_properties)
        unmet_demand = sum(
            max(
                self._availability_value("demand", p, current_period)
                - float(action["delta"][p]),
                0.0,
            )
            for p in self.demands
        )
        sold_bought_reward = self.compute_reward_sold_bought(action)
        properties_cost = self.compute_cost_property(action, prev_properties)
        self.cost+=source_bound_cost+in_out_cost+blender_bound_cost+demand_bound_cost+properties_cost
        flow_reward = self.compute_reward_flowarc(action)
        surplus_charge = (
            float(self.surplus_charge)
            * (
                sum(max(float(self.state["sources"][s]), 0.0) for s in self.sources)
                + sum(max(float(self.state["blenders"][j]), 0.0) for j in self.blenders)
                + sum(max(float(self.state["demands"][p]), 0.0) for p in self.demands)
            )
            if self.t == self.T
            else 0.0
        )
        self.reward+=flow_reward+sold_bought_reward-surplus_charge
        self.cost_ep+=self.cost
        self.reward_ep+=self.reward
        self.update_avail_schedule()
        self.flatt_state, _ = flatten_and_track_mappings(self.state)
        if self.t == self.T:
            self.terminated = True
            print(self.illegal_act_handling)
        for k in self.env_spec_log.keys():
            self.env_spec_log[k] += self.pens_step[k]
        return th.tensor(self.flatt_state).to(self._device), th.tensor(self.reward-self.cost).to(self._device), th.tensor(self.terminated).to(self._device), \
                th.tensor(self.truncated).to(self._device), {"dict_state": self.state, "pen_tracker": self.pens_step, "terminated": self.terminated, "truncated": self.truncated, "unmet_demand": float(unmet_demand), "surplus_charge": float(surplus_charge)}
    
    @property
    def max_episode_steps(self) -> int:
        return self.T
    
    def render(self, mode='human'):
        print("state:",f"{self.state}")
        print("Specification:",f"{self.env_spec_log}")

    def close(self) -> None:
        return None

    def set_seed(self, seed: int) -> None:
        random.seed(seed)




