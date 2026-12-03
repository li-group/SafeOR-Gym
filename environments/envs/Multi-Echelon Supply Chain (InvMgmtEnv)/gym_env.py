'''
Sai Madhukiran Kompalli

Multi-Echelon Inventory Management Environment

'''
# export PATH="$CONDA_PREFIX/bin:$PATH"

# Import Libraries
import numpy as np
import gymnasium as gym
from gymnasium.spaces.utils import flatten_space
from environments.exogenous import EpisodeExogenousData, episode_rng
from environments.forecasting import ForecastConfig, ForecastModel
from environments.penalties import (
    NETWORK_INVENTORY_ATOL,
    penalty_threshold_from_config,
    surplus_charge_from_config,
    threshold_violation,
)
from utils import assign_env_config, flatten_and_track_mappings
import torch as th
import json
import math
import json, os
from pathlib import Path


def _forecast_model_seed(seed, series_name):
    if seed is None:
        return None
    return int(episode_rng(int(seed), f"forecast:{series_name}").integers(0, 2**32))


class InvMgmtEnv(gym.Env):
    '''
    Multi-Echelon Inventory Management Environment

    Problem Description
        This environment represents a five‐tier supply chain—markets, retailers,
        distributors, producers, and raw‐material suppliers—where each period the
        agent chooses continuous reorder quantities on every transportation route.
        Orders travel through fixed lead times, replenish on‐hand stock, satisfy
        stochastic customer demand, and may create backlogs. After order arrivals:
          • On‐hand and pipeline inventories are updated.
          • Market demand is realized and sales occur if inventory permits.
          • Unfulfilled demand rolls into backlogs.
          • Net profit (sales minus procurement, operating, holding, penalty costs)
            is computed as the step reward.

        State space:
        A dictionary with keys:
          - on_hand_inventory: node → current inventory level
          - pipeline_inventory: (i,j) → list of in‐transit quantities (one per lead time slot)
          - sales: (retailer, market) → units sold this period
          - backlog: (retailer, market) → unfulfilled demand carried forward
          - demand_window: (retailer, market) → lookahead demand for next periods
          - t: current time period
        Flattened into a single array for the observation space.

    Action space:
        A dict with one key:
          - reorder: continuous Box in [–1,1]^R (R = number of reordering routes)
        Each entry is linearly scaled to [0, capacity] for that route; values
        below eps are zeroed.

        Transition to next state:
        Observations include receipts due at the start of the next native
        period. Sales reduce retailer stock in the same period, backlogs report
        the updated outstanding amount, and pipeline slots are due-time buckets.

    Cost:
        Linear penalties on actions outside [0, capacity] and on observation
        violations (inventory, pipeline, sales, backlog, demand).

    Reward:
        Net profit for the period = sales revenue
           – procurement cost
           – operating cost
           – holding cost (on‐hand + pipeline)
           – backlog penalty
        Minus any constraint penalties yields the step reward.

    Starting State:
        All on‐hand and pipeline inventories zero except initial_inv;
        backlogs and sales zero; demand window zero; t = 0.

    Termination:
        Episode ends when t reaches T.
    '''

    _CONFIG_SCHEMA = {
        "T": int,
        "lookahead_horizon": int,
        "num_markets": int,
        "num_retailers": int,
        "num_distributors": int,
        "num_producers": int,
        "num_raw_distributors": int,
        "initial_inv": dict,
        "inventory_holding_cost": dict,
        "unit_price": dict,
        "material_holding_cost": dict,
        "lead_times": dict,
        "operating_cost": dict,
        "production_yield": dict,
        "unfulfilled_utility_penalty": dict,
        "demand_parameters": dict,
        "inv_capacity": dict,
        "reordering_route_capacity": dict,
        "penalty_threshold": float,
        "j_in": dict,
        "j_out": dict
    }

    def __init__(self, env_id: str = 'SupplyChain-v0', **kwargs):
        """
        Initialize the environment by setting defaults, applying environment configuration, resetting to the initial state, and
        building action and observation spaces.

        Parameters
        ----------
        env_id : str
            Identifier for the environment variant.
        **kwargs
            config_file : str
            (Path to the JSON configuration file)
        """
        super().__init__()
        if 'config_path' in kwargs:
            raise TypeError("Use 'config_file' to provide the Supply Chain configuration.")
        self._device = kwargs.get('device', 'cuda' if th.cuda.is_available() else 'cpu')
        self.penalty_threshold = 0.0

        # Assign environment ID
        self.env_id = env_id
        
        # Assign environment configuration parameters
        config_path = kwargs.pop('config_file', None)
        if config_path is None:
            raise ValueError("You must pass config_file in kwargs")
        threshold_is_explicit = 'penalty_threshold' in kwargs
        threshold_override = kwargs.pop('penalty_threshold', None)

        raw_cfg = self.load_config(config_path)
        assign_env_config(self, raw_cfg)
        self.surplus_charge = surplus_charge_from_config(
            self._penalty_threshold_config
        )
        self.penalty_threshold = (
            penalty_threshold_from_config(
                self._penalty_threshold_config, explicit=threshold_override
            )
            if threshold_is_explicit
            else penalty_threshold_from_config(self._penalty_threshold_config)
        )
        forecast_overrides = {
            'forecast_mode': kwargs.get('forecast_mode'),
            'forecast_known_steps': kwargs.get('forecast_known_steps'),
            'forecast_noise_std': kwargs.get('forecast_noise_std'),
            'forecast_bias': kwargs.get('forecast_bias'),
            'forecast_seed': kwargs.get('forecast_seed'),
        }
        self.demand_parameters = dict(self.demand_parameters)
        for key, value in forecast_overrides.items():
            if value is not None:
                self.demand_parameters[key] = value
        self.config_file = str(config_path)
        self._reset_seed = None
        self._forecast_models = {}
        self._forecast_cache = {}
        self._forecast_source_signature = None
        
        # Set up derived environment parameters
        self.main_nodes = list(range(
            self.num_markets,
            self.num_markets + self.num_retailers
            + self.num_distributors + self.num_producers
        ))
        self.reordering_routes = list(self.material_holding_cost.keys())
        self.retailer_routes = [
            rt for rt in self.unit_price
            if rt[0] in range(self.num_markets, self.num_markets + self.num_retailers)
        ]
        self.num_total_nodes =  self.num_markets + self.num_retailers + self.num_distributors + self.num_producers + self.num_raw_distributors

        for route in self.reordering_routes:
            lead_time = self.lead_times[route]
            try:
                normalized_lead_time = int(lead_time)
            except (TypeError, ValueError, OverflowError):
                normalized_lead_time = None
            if (
                isinstance(lead_time, bool)
                or normalized_lead_time is None
                or normalized_lead_time != lead_time
                or normalized_lead_time < 0
            ):
                raise ValueError(f"Lead time for route {route!r} must be a nonnegative integer")
            self.lead_times[route] = normalized_lead_time

        self._flow_node_order = self._make_flow_node_order()

        self.lookahead_horizon = int(
            getattr(self, "lookahead_horizon", math.ceil(self.T / 10))
        )
        
        self.raw_distributors = list(range(
        self.num_markets + self.num_retailers + self.num_distributors +
        self.num_producers,
        self.num_markets + self.num_retailers + self.num_distributors +
        self.num_producers + self.num_raw_distributors
        ))



        # Threshold and penalty factors
        self.eps = 1e-3

        # Penalty *factors* (one per category)
        # These multiply the corresponding violation magnitude.
        self.penalty_factors = {
            'action':             1e2,
            'on_hand_inventory':  1e1,
            'pipeline_inventory': 1e1,
            'sales':              1e1,
            'backlog':            1e1,
            'demand_window':      1e1
        }


        # Initializing Environment Spec Log
        self.env_spec_log = {
            # action‐space violations
            'Total penalty: Action below zero':        0,
            'Num action below zero':                   0,
            'Total penalty: Action above capacity':    0,
            'Num action above capacity':               0,

            # on‐hand inventory violations
            'Total penalty: on_hand_inventory':        0,
            'Num on_hand_inventory violations':        0,

            # pipeline inventory violations
            'Total penalty: pipeline_inventory':       0,
            'Num pipeline_inventory violations':       0,

            # sales violations
            'Total penalty: sales':                    0,
            'Num sales violations':                    0,

            # backlog violations
            'Total penalty: backlog':                  0,
            'Num backlog violations':                  0,

            # demand‐window violations
            'Total penalty: demand_window':            0,
            'Num demand_window violations':            0,

            # summary stats
            'num_steps':       0,
            'num_episodes':    0,
            'sum reward':      0,
            'sum reward square': 0,
            'sum cost':        0,
            'sum cost square': 0,
        }

        # Initialize state
        self.reset()

        # Define observation and action spaces
        obs_sample = self._get_state()
        obs_dim = len(obs_sample)

        low_obs = np.zeros(obs_dim, dtype=np.float32)
        high_obs = np.full(obs_dim, np.inf, dtype=np.float32)
        for idx, node in enumerate(self.main_nodes):
            high_obs[idx] = self.inv_capacity.get(node, np.inf)

        self.observation_space = gym.spaces.Box(
            low=low_obs,
            high=high_obs,
            shape=(obs_dim,),
            dtype=np.float32
            )

        # actions in [-1,1]
        act_dim = len(self.reordering_routes)

        # Continuous actions in [–1,1]^act_dim
        self.action_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(act_dim,),
            dtype=np.float32
        )

    def _get_state(self, mode='arr'):
        """
        Return the current state either as a dict or a flattened array.

        Parameters
        ----------
        mode : {'arr', 'dict'}
            If 'dict', returns nested state dict; otherwise returns flattened numpy array.

        Returns
        -------
        np.ndarray or dict
        """
        if mode == 'dict':
            if hasattr(self, 'state'):
                self._refresh_demand_window()
            return self.state
        if hasattr(self, 'state'):
            self._refresh_demand_window()
        flat_obs, mapping = flatten_and_track_mappings(self.state)
        self.mapping_obs = mapping
        return flat_obs

    def reset(self, seed=None, options=None):
        """
        Reset the environment to initial conditions.

        Parameters
        ----------
        seed : int or None
            Random seed for reproducibility.
        options : dict, optional
            Additional options (ignored).

        Returns
        -------
        obs : np.ndarray
            Flattened initial observation.
        info : dict
            Contains 'dict_state' (nested state) and 'terminated' flag.
        """
        super().reset(seed=seed)
        self._reset_seed = seed
        self.t = 0
        self.reward = 0.0
        self.cost = 0.0
        self.reward_ep = 0.0
        self.cost_ep = 0.0
        self.terminated = self.truncated =  False

        self._initialize_state_arrays()
        self._build_initial_state_dict()

        obs = self._get_state()
        obs_tensor = th.tensor(obs, dtype=th.float32, device=self._device)

        return obs_tensor, {'dict_state': self.state, 'terminated': self.terminated, 'truncated': self.truncated}

    def _initialize_state_arrays(self):
        """
        Set up time-series arrays for inventory levels, orders, shipments, and demand.
        """
        self.I = np.zeros((self.T+1, len(self.main_nodes)))
        self.Tt = {rt: np.zeros(self.T+1) for rt in self.reordering_routes}
        self.R = {rt: np.zeros(self.T+1) for rt in self.reordering_routes}
        self.Rp = {rt: np.zeros(self.T+1) for rt in self.reordering_routes}
        # Reward holding is assessed at the end of the operating period, before
        # shipments due next period are moved from pipeline into on-hand stock.
        self._operating_end_inventory = np.zeros_like(self.I)
        self._operating_end_pipeline = {
            rt: np.zeros(self.T+1) for rt in self.reordering_routes
        }
        self.Ss = {rt: np.zeros(self.T+1) for rt in self.retailer_routes}
        self.Bb = {rt: np.zeros(self.T+2) for rt in self.retailer_routes}
        self.Dd = {rt: np.zeros(self.T+1) for rt in self.retailer_routes}
        # A configured demand seed deliberately takes precedence over a reset
        # seed, preserving the original SupplyChain-v0 behavior.  Generated
        # instances can omit it when callers want reset-seeded demand profiles.
        seed = self.demand_parameters.get('seed', self._reset_seed)
        if seed is not None:
            rng = np.random.RandomState(seed)
        else:
            rng = self.np_random
        configured_profile = self.demand_parameters.get('profile')
        if configured_profile is None:
            self.demand = {
                rt: rng.normal(
                    loc=self.demand_parameters['mean'],
                    scale=self.demand_parameters['std'],
                    size=self.T
                ) for rt in self.retailer_routes
            }
        else:
            profile = np.asarray(configured_profile, dtype=np.float64)
            if (
                profile.shape != (self.T,)
                or not np.all(np.isfinite(profile))
                or np.any(profile < 0)
            ):
                raise ValueError(
                    "demand_parameters.profile must contain T finite nonnegative values"
                )
            self.demand = {rt: profile.copy() for rt in self.retailer_routes}
        demand_by_route = np.column_stack(
            [np.asarray(self.demand[route], dtype=np.float64) for route in self.retailer_routes]
        )
        self.exogenous_series_layout = {"demand": tuple(self.retailer_routes)}
        self.exogenous_data = EpisodeExogenousData(
            {"demand": demand_by_route},
            seed=seed,
        )
        frozen_demand = self.exogenous_data.series["demand"]
        self.demand = {
            route: frozen_demand[:, index]
            for index, route in enumerate(self.retailer_routes)
        }
        self._reset_forecast_models()
        for idx, node in enumerate(self.main_nodes):
            self.I[0, idx] = self.initial_inv.get(node, 0.0)
        self._operating_end_inventory[0] = self.I[0]

    def _make_flow_node_order(self):
        """Order nodes so accepted zero-lead shipments flow within one period."""

        nodes = set(self.main_nodes)
        outgoing = {node: set() for node in nodes}
        indegree = {node: 0 for node in nodes}
        for route in self.reordering_routes:
            if self.lead_times[route] != 0:
                continue
            source, destination = route
            if source in nodes and destination in nodes and destination not in outgoing[source]:
                outgoing[source].add(destination)
                indegree[destination] += 1

        ready = sorted(node for node in nodes if indegree[node] == 0)
        order = []
        while ready:
            node = ready.pop(0)
            order.append(node)
            for destination in sorted(outgoing[node]):
                indegree[destination] -= 1
                if indegree[destination] == 0:
                    ready.append(destination)
                    ready.sort()
        if len(order) != len(nodes):
            raise ValueError("Zero-lead reordering routes must form an acyclic flow network")
        return order

    def _build_initial_state_dict(self):
        """
        Construct the nested state dictionary for time t=0.
        """
        self.state = {
            'on_hand_inventory': {},
            'pipeline_inventory': {},
            'sales': {},
            'backlog': {},
            'demand_window': {},
            't': self.t
        }

        # On-hand inventory
        for idx, node in enumerate(self.main_nodes):
            self.state['on_hand_inventory'][node] = float(self.I[self.t, idx])

        # Pipeline inventory: zeros for each lead-time slot
        for rt in self.reordering_routes:
            self.state['pipeline_inventory'][rt] = [0.0] * self.lead_times[rt]

        # Sales and backlog start at zero
        for rt in self.retailer_routes:
            self.state['sales'][rt]   = 0.0
            self.state['backlog'][rt] = 0.0

        # Demand window is the information available to the first action.
        for rt in self.retailer_routes:
            self.state['demand_window'][rt] = [0.0] * self.lookahead_horizon
        self._refresh_demand_window()

    def _reset_forecast_models(self):
        """Reset one seeded forecast stream per retailer-market route."""

        params = self.demand_parameters
        mode = params.get('forecast_mode', 'deterministic')
        known_steps = max(1, int(params.get('forecast_known_steps', 1)))
        if mode != 'deterministic':
            known_steps = 1
        noise_std = float(params.get('forecast_noise_std', 0.0))
        bias = float(params.get('forecast_bias', 0.0))
        config = ForecastConfig(
            mode=mode,
            # The next decision period is always observed exactly.
            known_steps=max(1, known_steps),
            bias=bias,
            noise_std=noise_std,
            clip_min=0.0,
        )
        base_seed = params.get('forecast_seed', self._reset_seed)
        self._forecast_models = {
            route: ForecastModel(
                config,
                seed=_forecast_model_seed(base_seed, f"demand:{route}"),
            )
            for route in self.retailer_routes
        }
        self._forecast_cache = {}
        self._forecast_source_signature = self._current_demand_signature()

    def _current_demand_signature(self):
        return tuple(
            (route, np.asarray(self.demand[route], dtype=np.float64).tobytes())
            for route in self.retailer_routes
        )

    def _refresh_demand_window(self):
        """Refresh forecast observations for the next decision period."""

        if not hasattr(self, 'state') or not hasattr(self, 'demand'):
            return
        signature = self._current_demand_signature()
        if signature != self._forecast_source_signature:
            # Tests and diagnostics sometimes install a synthetic trajectory
            # after reset.  Restarting the forecast streams makes that change
            # visible without changing the realized demand used by rewards.
            self._reset_forecast_models()
        if self.t not in self._forecast_cache:
            self._forecast_cache[self.t] = {}
            for route in self.retailer_routes:
                remaining = max(0, self.T - self.t)
                if remaining == 0:
                    values = np.zeros(self.lookahead_horizon, dtype=np.float32)
                else:
                    visible_horizon = min(self.lookahead_horizon, remaining)
                    values = self._forecast_models[route].forecast(
                        self.demand[route],
                        start=self.t,
                        horizon=visible_horizon,
                    ).astype(np.float32)
                    if values.shape[0] < self.lookahead_horizon:
                        values = np.pad(
                            values,
                            (0, self.lookahead_horizon - values.shape[0]),
                            mode='constant',
                        )
                self._forecast_cache[self.t][route] = values.tolist()
        for route in self.retailer_routes:
            self.state['demand_window'][route] = list(
                self._forecast_cache[self.t][route]
            )

    def sanitize_action(self, action_dict):
        """
        Zero out orders below a small threshold.

        Parameters
        ----------
        action_dict : dict
            Proposed reorder quantities per route.

        Returns
        -------
        dict
            Sanitized action dictionary.
        """
        for rt, val in action_dict.items():
            if abs(val) < self.eps:
                action_dict[rt] = 0.0
        return action_dict

    def update_dem(self):
        """
        Populate self.Dd[rt][k] for k in [t, t+1, …, t+lookahead_horizon], clipped to [1, T].
        """
        for rt in self.retailer_routes:
            # Compute the range of periods we want to fill
            start = max(1, self.t)
            end   = min(self.T, self.t + self.lookahead_horizon)
            
            self.Dd[rt][start:end+1] = self.demand[rt][start-1:end]


    def check_action_bounds_cost(self, action_dict):
        """
        Check if actions are within bounds and apply penalties if not.
        """

        action_penalty = 0.0
        for rt, val in action_dict.items():
            if val < 0.0:
                diff    = -val
                penalized_diff = threshold_violation(diff, self.penalty_threshold)
                if penalized_diff > 0.0:
                    penalty_low = penalized_diff * self.penalty_factors['action']
                    action_penalty += penalty_low
                    self.pens_step['Total penalty: Action below zero'] += penalty_low
                    self.pens_step['Num action below zero'] += 1
                action_dict[rt] = 0.0

            cap = self.reordering_route_capacity[rt]
            if val > cap:
                diff    = val - cap
                penalized_diff = threshold_violation(diff, self.penalty_threshold)
                if penalized_diff > 0.0:
                    penalty_high = penalized_diff * self.penalty_factors['action']
                    action_penalty += penalty_high
                    self.pens_step['Total penalty: Action above capacity'] += penalty_high
                    self.pens_step['Num action above capacity'] += 1
                action_dict[rt] = cap

        return action_dict, action_penalty
    
    def check_obs_bounds_cost(self, next_obs):
        """
        Check if observations are within bounds and apply penalties if not.
        """
        low, high = self.observation_space.low, self.observation_space.high
        total_obs_penalty = 0.0
        clipped = next_obs.copy()

        for i, x in enumerate(next_obs):
            _, path = self.mapping_obs[i]
            cat = path[0]
            # only penalize known categories
            if cat not in self.penalty_factors:
                continue
            pf = self.penalty_factors[cat]

            if cat == 'on_hand_inventory':
                node = int(path[1])
                end_inventory = self._operating_end_inventory[
                    self.t, node - self.num_markets
                ]
                # Measure both operating-end and returned after-arrivals stock.
                # Taking the larger deviation on each side charges a persistent
                # violation once while still detecting violations hidden by an
                # imminent receipt.
                lower_diff = max(0.0, low[i] - x, low[i] - end_inventory)
                upper_diff = max(0.0, x - high[i], end_inventory - high[i])
                penalized_lower_diff = threshold_violation(
                    lower_diff, self.penalty_threshold
                )
                penalized_upper_diff = threshold_violation(
                    upper_diff, self.penalty_threshold
                )
                if penalized_lower_diff > 0.0:
                    penalty = penalized_lower_diff * pf
                    self.pens_step['Total penalty: on_hand_inventory'] += penalty
                    self.pens_step['Num on_hand_inventory violations'] += 1
                    total_obs_penalty += penalty
                if penalized_upper_diff > 0.0:
                    penalty = penalized_upper_diff * pf
                    self.pens_step['Total penalty: on_hand_inventory'] += penalty
                    self.pens_step['Num on_hand_inventory violations'] += 1
                    total_obs_penalty += penalty
                continue

            if x < low[i]:
                diff = low[i] - x
                penalized_diff = threshold_violation(diff, self.penalty_threshold)
                if penalized_diff > 0.0:
                    penalty = penalized_diff * pf
                    self.pens_step[f'Total penalty: {cat}'] += penalty
                    self.pens_step[f'Num {cat} violations'] += 1
                    total_obs_penalty += penalty
                if cat != 'on_hand_inventory':
                    clipped[i] = low[i]

            elif x > high[i]:
                diff = x - high[i]
                penalized_diff = threshold_violation(diff, self.penalty_threshold)
                if penalized_diff > 0.0:
                    penalty = penalized_diff * pf
                    self.pens_step[f'Total penalty: {cat}'] += penalty
                    self.pens_step[f'Num {cat} violations'] += 1
                    total_obs_penalty += penalty
                if cat != 'on_hand_inventory':
                    clipped[i] = high[i]

        return clipped, total_obs_penalty

    def calculate_reward(self):
        """
        Compute per-period profit:
          • revenue (shipments + sales)
          • minus procurement cost
          • minus operating cost
          • minus holding cost (on-hand + pipeline)
          • minus unfulfilled-demand penalty (only for t>=2)
        Returns the net profit for this period.
        """
        t = self.t

        # 1) Revenue: shipments on reordering_routes + sales on retailer_routes
        revenue = sum(
            self.R[rt][t] * self.unit_price.get(rt, 0.0)
            for rt in self.reordering_routes
            if rt[0] not in self.raw_distributors
        ) + sum(
            self.Ss[rt][t] * self.unit_price.get(rt, 0.0)
            for rt in self.retailer_routes
        )

        # 2) Procurement cost: what you pay upstream this period
        procurement = sum(
            self.R[rt][t] * self.unit_price.get(rt, 0.0)
            for rt in self.reordering_routes
        )

        # 3) Operating cost (producers only)
        operating = sum(
            (sum(self.R[(node, k)][t] for k in self.j_out.get(node, []))
             / self.production_yield[node])
            * self.operating_cost[node]
            for node in self.operating_cost
        )

        # 4) Holding cost at operating end: after same-period sales and before
        # the next period's arrivals are moved into on-hand inventory.
        onhand_hc = sum(
            self._operating_end_inventory[t, idx] * self.inventory_holding_cost[node]
            for idx, node in enumerate(self.main_nodes)
        )
        pipeline_hc = sum(
            self._operating_end_pipeline[rt][t] * self.material_holding_cost[rt]
            for rt in self.reordering_routes
        )
        holding = onhand_hc + pipeline_hc

        # 5) Unfulfilled‐demand penalty (use backlog carried into this period)
        if t >= 2:
            backlog_pen = sum(
                threshold_violation(self.Bb[rt][t], self.penalty_threshold)
                * self.unfulfilled_utility_penalty.get(rt, 0.0)
                for rt in self.retailer_routes
            )
        else:
            backlog_pen = 0.0

        # 6) Net profit
        return revenue - procurement - operating - holding, backlog_pen

    def set_seed(self, seed: int):
        """
        Set the random seed for reproducibility.
        Parameters
        ----------
        seed : int
            The random seed to set.
        """

        self.np_random, self.np_random_seed = gym.utils.seeding.np_random(seed)

    @property
    def max_episode_steps(self) -> int:
        """
        Maximum number of steps in an episode.
        Returns
        -------
        int
            Maximum number of steps in an episode.
        """
        
        return self.T

    def step(self, raw_action):
        """
        Execute one time step within the environment.
        Parameters
        ----------
        raw_action : np.ndarray or dict
            The action to take, either as a NumPy array or a dictionary.
        Returns
        -------
        obs_tensor : th.Tensor
            The observation tensor after taking the action.
        reward_tensor : th.Tensor
            The reward tensor after taking the action.
        done_tensor : th.Tensor
            A tensor indicating whether the episode has terminated.
        trunc_tensor : th.Tensor
            A tensor indicating whether the episode has been truncated.
        info : dict
            Additional information about the environment state.
        """

        if self.t >= self.T:
            raise RuntimeError("Supply Chain episode has ended; call reset() before stepping again")

        self.truncated = False

        # per‐step log
        self.pens_step = {k:0 for k in self.env_spec_log.keys()}

        # 1) decode action
        action = raw_action.detach().cpu().numpy() if th.is_tensor(raw_action) else raw_action

        if isinstance(action, np.ndarray):
            action_dict = {
                rt: (action[i] + 1.0) * 0.5 * self.reordering_route_capacity[rt]
                for i, rt in enumerate(self.reordering_routes)
            }
        elif isinstance(action, dict):
            action_dict = action
        else:
            raise ValueError("Action must be np.ndarray or dict")

        # 2) sanitize (zero‐threshold) – no logging
        action_dict = self.sanitize_action(action_dict)

        # 3) check action bounds, log into pens_step
        action_dict, action_penalty = self.check_action_bounds_cost(action_dict)

        # self.t is the zero-based observation clock: the action operates in
        # period t+1. I[self.t] already includes receipts due at that period's
        # start, so those arrivals must not be added a second time here.
        current = self.t
        t = current + 1
        self.t = t
        for rt in self.reordering_routes:
            self.R[rt][t] = action_dict[rt]
            lead_time = self.lead_times[rt]
            arrived_order_period = t - lead_time
            if lead_time == 0:
                self.Rp[rt][t] = self.R[rt][t]
            elif arrived_order_period >= 1:
                # This receipt was transferred into I[current] at the end of
                # the preceding step. Rp records the realized arrival only.
                self.Rp[rt][t] = self.R[rt][arrived_order_period]

        self.update_dem()
        self._step_unmet_demand = 0.0
        end_inventory = np.zeros(len(self.main_nodes), dtype=np.float64)
        retailer_nodes = set(range(
            self.num_markets, self.num_markets + self.num_retailers
        ))

        # Acyclic zero-lead routes can supply downstream nodes in the same
        # operating period. Positive-lead receipts are already in I[current].
        for node in self._flow_node_order:
            idx = node - self.num_markets
            same_period_inflow = sum(
                self.R[route][t]
                for route in self.reordering_routes
                if route[1] == node and self.lead_times[route] == 0
            )
            available = self.I[current, idx] + same_period_inflow

            if node in retailer_nodes:
                for route in self.retailer_routes:
                    if route[0] != node:
                        continue
                    needed = self.Dd[route][t] + self.Bb[route][t]
                    made = max(0.0, min(needed, available))
                    self.Ss[route][t] = made
                    available -= made

            same_period_outflow = sum(
                self.R[route][t]
                for route in self.reordering_routes
                if route[0] == node
            )
            end_inventory[idx] = available - same_period_outflow

        numerical_shortage = (end_inventory < 0.0) & (
            end_inventory >= -NETWORK_INVENTORY_ATOL
        )
        end_inventory[numerical_shortage] = 0.0
        self._operating_end_inventory[t] = end_inventory
        for route in self.retailer_routes:
            self.Bb[route][t+1] = max(
                0.0,
                self.Bb[route][t] + self.Dd[route][t] - self.Ss[route][t],
            )
            newly_fulfilled = max(
                0.0, self.Ss[route][t] - self.Bb[route][t]
            )
            self._step_unmet_demand += max(
                0.0, self.Dd[route][t] - newly_fulfilled
            )

        # Reward-time pipeline includes shipments dispatched this period and
        # all older shipments still in transit. It is snapshotted before the
        # imminent next-period deliveries are removed from the pipeline.
        for route in self.reordering_routes:
            if self.lead_times[route] > 0:
                self._operating_end_pipeline[route][t] = (
                    self.Tt[route][current] + self.R[route][t]
                )
            else:
                self._operating_end_pipeline[route][t] = self.Tt[route][current]

        # Form observation clock t by receiving shipments due at native period
        # t+1 (observation clock t). This also applies at terminal clock T;
        # receipts due later remain in the visible future pipeline.
        self.I[t] = end_inventory
        for route in self.reordering_routes:
            lead_time = self.lead_times[route]
            if lead_time == 0:
                continue
            due_order_period = t + 1 - lead_time
            if 1 <= due_order_period <= t:
                destination = route[1]
                if destination in self.main_nodes:
                    self.I[t, destination - self.num_markets] += self.R[route][due_order_period]

        pipeline_state = {}
        for route in self.reordering_routes:
            lead_time = self.lead_times[route]
            slots = [0.0] * lead_time
            for offset in range(lead_time):
                # Slot zero is due at observation clock t+1, which is native
                # period t+2. Receipts due at native t+1 are already in I[t].
                due_period = t + 2 + offset
                order_period = due_period - lead_time
                if 1 <= order_period <= t:
                    slots[offset] += self.R[route][order_period]
            pipeline_state[route] = slots
            self.Tt[route][t] = sum(slots)

        # 5) Compute reward
        reward, backlog_pen = self.calculate_reward()   # sets self.total_cost
        self._step_surplus_charge = 0.0
        if self.t >= self.T:
            terminal_stock = float(self.I[t].sum()) + sum(
                float(self.Tt[route][t]) for route in self.reordering_routes
            )
            self._step_surplus_charge = self.surplus_charge * terminal_stock
            reward -= self._step_surplus_charge

        # 6) rebuild state dict
        self.state["t"] = t
        for idx, node in enumerate(self.main_nodes):
            self.state["on_hand_inventory"][node] = float(self.I[t, idx])
        for rt in self.reordering_routes:
            self.state["pipeline_inventory"][rt] = pipeline_state[rt]

        for rt in self.retailer_routes:
            self.state["sales"][rt]   = float(self.Ss[rt][t])
            self.state["backlog"][rt] = float(self.Bb[rt][t+1])

        self._refresh_demand_window()

        # 7) flatten & log obs-bound violations
        flat_obs, self.mapping_obs = flatten_and_track_mappings(self.state)
        clipped_obs, obs_penalty = self.check_obs_bounds_cost(flat_obs)

        self.flatt_state = clipped_obs

        # 9) compute cost
        cost = action_penalty + obs_penalty

        self.reward = reward - backlog_pen
        self.reward_ep += self.reward
        self.cost = cost
        self.cost_ep += self.cost

        # 10) summary stats
        self.pens_step['num_steps']         += 1
        self.pens_step['sum reward']        += self.reward
        self.pens_step['sum reward square'] += self.reward**2
        self.pens_step['sum cost']          += self.cost
        self.pens_step['sum cost square']   += self.cost**2

        if self.t >= self.T:
            self.pens_step['num_episodes']  += 1
            self.terminated = True

        # 11) aggregate into master log
        for k in self.env_spec_log.keys():
            self.env_spec_log[k] += self.pens_step[k]

        flat_obs = self.flatt_state  # numpy 1-D array
        obs_tensor   = th.tensor(flat_obs,   dtype=th.float32, device=self._device)
        reward_tensor= th.tensor(self.reward - cost, dtype=th.float32, device=self._device)
        done_tensor  = th.tensor(self.terminated, dtype=th.bool,   device=self._device)
        trunc_tensor = th.tensor(self.truncated,  dtype=th.bool,   device=self._device)

        return obs_tensor, reward_tensor, done_tensor, trunc_tensor, {
            "unmet_demand": float(self._step_unmet_demand),
            "surplus_charge": float(self._step_surplus_charge),
        }
    
    def render(self, mode='human'):
        """
        Display the current time step and performance metrics.
        """
        print(f"Time step: {self.t}, Reward: {self.reward}, Cost: {self.cost}")

    def greedy_action(self, observation=None):
        """Return a one-step inventory-balancing action in policy coordinates."""

        from algorithms.greedy_agents.supply_chain_agent import supply_chain_greedy_action
        return supply_chain_greedy_action(self, observation)

    def make_greedy_agent(self):
        """Return the shared Agent-compatible SupplyChain baseline."""

        from algorithms.greedy_agents.supply_chain_agent import make_supply_chain_greedy_agent
        return make_supply_chain_greedy_agent(self)

    def close(self):
        """
        Clean up resources (none required).
        """
        pass

    def load_config(self, path):
        """
        Load and preprocess the JSON configuration file.
        Parameters
        ----------
        path : str
            Path to the JSON configuration file.
        Returns
        -------
        dict
            Preprocessed configuration dictionary.
        """
        
        cfg_full = json.load(open(path))
        self._penalty_threshold_config = cfg_full

        cfg = cfg_full["env_init_cfgs"]

        # 1) integer-keyed dicts
        for name in ["initial_inv","inventory_holding_cost", "inv_capacity", "j_in", "j_out", "operating_cost", "production_yield"]:
            raw = cfg[name]
            cfg[name] = { int(k): v for k, v in raw.items() }

        # 2) tuple-keyed dicts
        def parse_tuple_dict(raw_d):
            out = {}
            for k, v in raw_d.items():
                # strip “(” and “)”, split on comma, map to int, build tuple
                nums = k.strip("()").split(",")
                tup  = tuple(int(x) for x in nums)
                out[tup] = v
            return out

        for name in [
            "unit_price",
            "material_holding_cost",
            "lead_times",
            "reordering_route_capacity",
            "unfulfilled_utility_penalty"
        ]:
            cfg[name] = parse_tuple_dict(cfg[name])

        return cfg
