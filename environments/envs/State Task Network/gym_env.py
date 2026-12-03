import yaml
import json
import pickle
import logging
from typing import Any, ClassVar, List, Tuple, Optional, Dict
from types import SimpleNamespace

import numpy as np

import torch

from environments.exogenous import EpisodeExogenousData, episode_rng
from environments.forecasting import ForecastConfig, ForecastModel
from environments.network_inventory import (
    parse_product_disposal_costs,
    snap_network_inventory_roundoff,
    terminal_product_disposal_cost,
)
from environments.penalties import penalty_threshold_from_config, threshold_violation
import pyomo.environ as po
from pyomo.opt import SolverFactory

import gymnasium as gym
from gymnasium.spaces.utils import flatten_space

OmnisafeSpace = gym.Space
Logger = Any

from utils import flatten_action_matrix, unflatten_action_vector


def _forecast_model_seed(seed: Optional[int], series_name: str) -> Optional[int]:
    if seed is None:
        return None
    return int(episode_rng(int(seed), f"forecast:{series_name}").integers(0, 2**32))


def _period_series(period_values: Dict[str, Any]) -> List[float]:
    """Read a period-keyed series in numeric 1..T order, rejecting gaps."""
    by_period = {}
    for key, value in period_values.items():
        try:
            period = int(key)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid demand period key {key!r}; expected 1-based integers") from exc
        if period < 1 or period in by_period:
            raise ValueError(f"Invalid or duplicate demand period {key!r}")
        by_period[period] = value
    expected_periods = set(range(1, len(by_period) + 1))
    if set(by_period) != expected_periods:
        raise ValueError("Demand periods must be contiguous and start at 1")
    return [by_period[period] for period in range(1, len(by_period) + 1)]


#@env_register
class STNEnv(gym.Env):
    """
    Resource Task Network
    Env Registration : stn-v0

    The State Task Network (STN) is a modeling framework for plant scheduling which
    requires scheduling processes (tasks) in a plant to meet product demands while trying to
    minimize cost of running processes. The environment accepts an action and checks for
    feasibility, sanitising the action if infeasible. The sanitized action is used to 
    compute the transition function which updates the inventory (state). If certain actions
    lead to unfixable inventory violations, the inventory is clamped with added costs.

    Observations (state s_t) : 
        - Inventory levels (ndarray) shape = (resources, ) : The current inventory of each resource
        - Pending outputs (ndarray) shape = (max_tau * (products + intermediates + equipments), ) : The 
        products that will be produced/delivered in upcoming time steps
        - future demand (ndarray) shape = (T * products, ) : The future demand from current time step.
        It is padded with 0s to keep a consistent size.
        - utility prices (ndarray) shape = (forecast horizon * utilities, ) : Exact next-period
        prices followed by deterministic values or noisy forecasts over the configured window.

    Actions (a_t) :
        - task batch size (ndarray) shape = (tasks, ) : The batch size of each task to be processed.

    Reward (r_t) :
        - Revenue (scalar) : The revenue earned from meeting the product demand.
        - Prices (scalar) : The utility cost for running the task.
        - Penalty (scalar) : The penalty incurred due to not meeting the demand. (1.5 * price of product)
        - Total reward = revenue - prices - penalties

    Cost (c_t) : 
        - Inventory lower bound (scalar) : Total no of violations due to inventory falling below the lower bound.
        - Inventory upper bound (scalar) : Total no of violations due to inventory going above the upper bound.
        - Equipment lower bound (scalar) : Total no of violations due to using unavailable equipments.
        - Total cost = inv lower bound + inv upper bound + equip lower bound

    Starting state (s_0) : 
        - The initial inventory level as specified in the environment config file

    Episode termination :
        - When the horizon ends. It is not truncated even under constraint violations.

    The following functions are included:
        = init : to initialize all the configuration parameters.
        - get_data : Loads all the environment parameters from the config file
        - reset : resets the timestep to 0 and all the inventory to the initial inventory
        - step : changes the state based on the action given by the agent
        - get_state : gets the current state based on the inventory + incoming products + future demand
        - get_padded_future_demand : post pads the demand with 0 to keep a consistent state shape 
        - sanitize_action : sanitizes the action to ensure inventory and equipment lower bounds are not violated (adds a cost to the RL agent in that case)
        - check_inventory_bounds : checks for any inventory constraints violations
        - fix_inventory : fixes the inventory incase it overflows due to actions (tasks) that have been already executed. Assigns
        a cost to the agent in that case
        - compute_resource_change : computes the change (comsumption) of the reactants to the task
        - compute_cost : computes the constraint violations
        - compute_utility_cost : computes the cost of the utilities
        - compute_reward : computes the reward for that action
        - compute_sanitization_cost :  computes the cost of sanitizing the action (a larger degree of sanitization implies a higher cost)
        - _update_delivery_products : computes the delivery of products at that time step due to previous action (task) execution
        - _scheduler_products : computes the delivery of products at that time step due to previous action (task) execution
        - set_seed : sets the random seed for reproducibility
            
    """
        

    _support_envs: ClassVar[List[str]] = ['stn-v0']
    _action_space: OmnisafeSpace
    _observation_space: OmnisafeSpace
    need_auto_reset_wrapper = True
    need_time_limit_wrapper = True
    _num_envs = 1

    def __init__(self, env_id: str, **kwargs: Any) -> None:
        #super(RTNEnv, self).__init__(env_id, **kwargs)
        """
        Function to initialise all the environment parameters
            - T : horizon
            - reactants : materials used at the start
                - X0 : initial amount of inventory present
                - Xmin : minimum inventory
                - Xmax : maximum inventory
                - cost : cost of ordering more reactants
            - intermediates : materials that might be produced or consumed in a task (but no supply or demand exist)
                - X0 : initial amount of inventory present
                - Xmin : minimum inventory
                - Xmax : maximum inventory
                - cost : set to 0 (as cannot be ordered or sold)
            = products : materials that are always produced and never consumed (demand exists for each product at a given time step)
                - X0 : initial amount of inventory present
                - Xmin : minimum inventory
                - Xmax : maximum inventory
                - cost : cost of selling products (cannot sell more than the demand)
            - tasks : processes that are run at a given time step
                - tau : processing time of the task
                - vmin : minimum batch size that can be processed in that task
                - vmax : maximum batch size that can be processed in that task
                = stoich : the stoichiometry of the reactants and the products that go through the process
                - equipments : the set of equipments that are used in that task
            - equipments : used in a task to run the process (a given no of units exist for this equipment)
                - X0 : initial amount of inventory present
                - Xmin : minimum inventory
                - Xmax : maximum inventory
            - utility : utility used for running tasks
                - cost : cost of the particular utility at that time step
            
            - demand : demand of each product across the horizon

        Inputs:
            - env_id : str

        Outputs:
            - None : initializes the environment state
        
        """

        # Set up debug flag and logger.
        if 'config_path' in kwargs:
            raise TypeError("Use 'config_file' to provide the STN configuration.")
        threshold_is_explicit = 'penalty_threshold' in kwargs
        threshold_override = kwargs.pop('penalty_threshold', None)
        self.penalty_threshold = 0.0
        self.env_id = env_id
        self.config_file = kwargs.get('config_file')        
        self.debug = kwargs.get('debug', False)
        self.sanitization_cost_weight = kwargs.get('sanitization_cost_weight', 1.0)
        self.cost_coefficient = kwargs.get('cost_coefficient', 1.0)
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        self.env_spec_log = {"Penalties/inv_lb" : 0, "Penalties/inv_ub" : 0, "Penalties/equip_lb" : 0., 'Rewards/revenue' : 0., 'Rewards/utility_cost' : 0, 'Rewards/unmet_penalty' : 0, 'Rewards/reactant_penalty' : 0}
        
        if self.debug:
            logging.basicConfig(level = logging.DEBUG)
            self.logger.setLevel(logging.DEBUG)
            self.logger.debug('---- Enabling debugging ----')
        else:
            self.logger.setLevel(logging.WARNING)

        self.logger.debug('---- Building environment ---- ')
        self.get_data()
        if any(self.product_disposal_costs.values()):
            self.env_spec_log['Rewards/disposal_cost'] = 0.0
        self._terminal_disposal_charged = False
        self.penalty_threshold = (
            penalty_threshold_from_config(
                self._penalty_threshold_config, explicit=threshold_override
            )
            if threshold_is_explicit
            else penalty_threshold_from_config(self._penalty_threshold_config)
        )

        if self.demand is not None:
            self.num_periods = len(self.demand[list(self.demand.keys())[0]])
            self.T = self.num_periods
            self.logger.debug(f'---- Setting the horizon to {self.T} ----')

        self.logger.debug('---- Loaded all files ----')

        self.t = 0
        self.cost = 0.0
        self.reward = 0.0
        self.device = kwargs.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
        self._reset_seed = None
        self.forecast_settings = {
            **getattr(self, 'forecast_settings', {}),
            **(kwargs.get('forecast', {}) or {}),
        }
        for key in ('forecast_mode', 'forecast_known_steps', 'forecast_horizon', 'forecast_noise_std', 'forecast_bias', 'forecast_seed'):
            if key in kwargs:
                self.forecast_settings[key] = kwargs[key]
        self.forecast_horizon = int(
            self.forecast_settings.get(
                'forecast_horizon', self.forecast_settings.get('horizon', 3)
            )
        )
        if self.forecast_horizon < 1:
            raise ValueError('forecast_horizon must be positive')
        self.verbose = kwargs.get('verbose', False)

        # Resource names by category
        self.reactants = list(self.raws_dict.keys())
        self.products = list(self.prods_dict.keys())
        self.intermediates = list(self.ints_dict.keys())
        self.equipments = list(self.equipment_dict.keys())

        # Create combined lists
        self.materials = self.reactants + self.intermediates + self.products
        self.resources = self.reactants + self.intermediates + self.products + self.equipments
        self._reactant_resource_indices = tuple(
            self.resources.index(resource) for resource in self.reactants
        )
        self.pending_resources = self.intermediates + self.products + self.equipments
        self.pending_resource_indices = {r: i for i, r in enumerate(self.pending_resources)}

        # For reactants, intermediates, products, initial inventory comes from the pickle.
        self.initial_inventory = {r: (self.raws_dict.get(r) or self.prods_dict.get(r) or self.ints_dict.get(r) or self.equipment_dict.get(r))['X0']  for r in self.resources}

        # Resource bounds: for reactants/intermediates/products, from pickle;
        # for equipments, lower bound = 0, upper bound = available units.
        self.resource_bounds = {r: ((self.raws_dict.get(r) or self.prods_dict.get(r) or self.ints_dict.get(r) or self.equipment_dict.get(r))['Xmin'], (self.raws_dict.get(r) or self.prods_dict.get(r) or self.ints_dict.get(r) or self.equipment_dict.get(r))['Xmax']) for r in self.resources}

        self.logger.debug(f'---- No of reactants : {len(self.reactants)}, intermediates : {len(self.intermediates)}, products : {len(self.prods_dict)}, equipments : {len(self.equipments)}')

        # Build the inventory vector from initial_inventory.
        self.inventory = np.array([self.initial_inventory[r] for r in self.resources], dtype=np.float32)
        self.lower_bounds = np.array([self.resource_bounds[r][0] for r in self.resources], dtype=np.float32)
        self.upper_bounds = np.array([self.resource_bounds[r][1] for r in self.resources], dtype=np.float32)

        # Task parsing (unchanged)
        self.task_names = list(self.tasks_dict.keys())
        self.num_tasks = len(self.task_names)
        self.tasks = []
        self.min_batch = np.zeros((self.num_tasks, len(self.equipments)))
        self.max_batch = np.zeros((self.num_tasks, len(self.equipments)))
        min_batch = []
        max_batch = []
        self.task_utilities = []
        self.task_stoichs = []  # Each stoich: dict mapping resource->coefficient.
        self.task_equipments = []

        # Processing times and delayed production queue.
        self.task_taus = [self.tasks_dict[name].get('p') for name in self.task_names]
        self.max_tau = max([v for t in self.task_taus for k, v in t.items()])
        self.max_equipment = max([len(v['equipments']) for k, v in self.tasks_dict.items()])
        self.logger.debug(f'---- Maximum tau set to {self.max_tau} ----')
        self.delayed_production_queue = {t: [] for t in range(self.t + 1, self.t + self.max_tau + 1)}

        for task_name in self.task_names:
            task_data = self.tasks_dict[task_name]
            
            # Ki (the units that can perform the task)
            task_equipments = []
            # The processing time to produce resource r from task i
            #task_pr = task_data['p']
            # The min batch size for task i when using equipment j
            vmin = task_data['Vmin']
            # The min batch size for task i when using equipment j
            vmax = task_data['Vmax']

            min_batch.append(vmin)
            max_batch.append(vmax)
                        
            # Build stoichiometric vector.
            stoich = {r: 0.0 for r in self.resources}
            
            # Consumption of raws
            for _, r in task_data['raws'].items():
                stoich[r] -= task_data['raw_dist'][r]
            
            # Consumption of intermediate reactants
            for _, r in task_data['int_react'].items():
                stoich[r] -= task_data['int_react_dist'][r]
            
            # Production of intermediate products
            for _, r in task_data['int_prod'].items():
                stoich[r] += task_data['int_prod_dist'][r]
            
            # Production of final products
            for _, r in task_data['prods'].items():
                stoich[r] += task_data['prod_dist'][r]
            
            # NEW: Subtract 1 unit for each equipment used (immediate consumption).
            for _, eq in task_data['equipments'].items():
                task_equipments.append(eq)                
                #stoich[eq] = 1.0
            
            self.task_stoichs.append(stoich)
            self.task_equipments.append(task_equipments)
            self.task_utilities.append(task_data.get('utilities', {}))  # Use provided utilities.

        # list of dictionaries
        for i, t in enumerate(min_batch):
            for e, b in t.items():
                self.min_batch[i, self.equipments.index(e)] = b

        for i, t in enumerate(max_batch):
            for e, b in t.items():
                self.max_batch[i, self.equipments.index(e)] = b

        #self.logger.debug(f'---- Tasks : {self.task_equipments},{self.task_stoichs},{self.task_utilities} ----')

        # Define action space (unchanged).
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(len(self.task_names) * len(self.equipments), ), dtype = np.float64)

        # Define observation space.
        # Note that inventory now includes equipments.
        self.raw_observation_space = gym.spaces.Dict({
            "inventory": gym.spaces.Box(low = self.lower_bounds, high = self.upper_bounds, shape=(len(self.resources), ), dtype = np.float32),
            "pending_outputs": gym.spaces.Box(low=0.0, high=np.inf, shape=(self.max_tau * len(self.pending_resources), ), dtype = np.float32),
            "demand": gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.T * len(self.products),), dtype=np.float32),
            "utility_prices": gym.spaces.Box(low=-np.inf, high=np.inf, shape=(self.forecast_horizon * len(self.utility_costs),), dtype=np.float32)
        })
        self.observation_space = gym.spaces.utils.flatten_space(self.raw_observation_space)
        self.logger.debug(f'---- Shape of observation space : inv ({len(self.resources)}, ), pending outputs : ({self.max_tau * (len(self.pending_resources))}, ), demand : ({len(self.products) * self.T}, )')


    def get_data(self):
        """
        Loads the data from a given environment configuration file.

        Inputs : 
            - None (load the data file specified through self.config_file)

        Outputs : 
            - Loads the important data through reactants, intermediates, products, equipments, tasks, demand and utility_cost
        
        """
        data_file = json.load(open(self.config_file, 'r'))
        self._penalty_threshold_config = data_file

        self.forecast_settings = data_file.get('forecast', {}) or {}

        self.raws_dict = data_file['reactants']
        self.ints_dict = data_file['intermediates']
        self.prods_dict = data_file['products']
        self.product_disposal_costs = parse_product_disposal_costs(self.prods_dict)
        self.equipment_dict = data_file['equipments']
        self.tasks_dict = data_file['tasks']

        self.demand = {}
        for k, v in data_file['demand'].items():
            self.demand[k] = _period_series(v)

        self.utility_costs = {}
        for k, v in data_file['utility_costs'].items():
            self.utility_costs[k] = v



    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[torch.Tensor, dict]:
        """
        Resets the environment to the initial state. Does not reset the env_spec_log

        Inputs:
            - seed

        Outputs:
            - state (ndarray)
        
        
        """
        super().reset(seed=seed)
        self.t = 0
        self.terminated = False
        self.truncated = False
        self.cost = 0.0
        self.reward = 0.0
        self._terminal_disposal_charged = False
        self._reset_seed = seed
        self._prepare_episode_exogenous()

        self._reset_forecasts()

        # Reset inventory (including equipments) to initial values.
        self.inventory = np.array([self.initial_inventory[r] for r in self.resources], dtype=np.float32)
        self.delayed_production_queue = {t: [] for t in range(self.t + 1, self.t + self.max_tau + 1)}
        state = self._update_state()

        return torch.from_numpy(state).float().to(self.device), {}

    def _prepare_episode_exogenous(self) -> None:
        """Freeze configured demand and utility-price series for this episode."""

        utility_keys = list(self.utility_costs)
        if utility_keys:
            utility_prices = np.asarray(
                [
                    [float(self.utility_costs[key][str(period + 1)]) for key in utility_keys]
                    for period in range(self.T)
                ],
                dtype=np.float64,
            )
        else:
            utility_prices = np.zeros((self.T, 0), dtype=np.float64)
        demand = np.column_stack(
            [np.asarray(self.demand.get(product, []), dtype=np.float64) for product in self.products]
        )
        self.exogenous_series_layout = {
            "demand": tuple(self.products),
            "utility_prices": tuple(utility_keys),
        }
        self.exogenous_data = EpisodeExogenousData(
            {"demand": demand, "utility_prices": utility_prices},
            seed=self._reset_seed,
        )
        frozen_demand = self.exogenous_data.series["demand"]
        self.demand = {
            product: frozen_demand[:, index]
            for index, product in enumerate(self.products)
        }
        self._exogenous_utility_indices = {
            utility: index for index, utility in enumerate(utility_keys)
        }

    def _compute_current_demand(self) -> np.ndarray:
        return np.asarray(self.exogenous_data.at(self.t)["demand"], dtype=np.float32)

    def _compute_padded_future_utility_prices(self) -> np.ndarray:
        """Return the issue-time utility-price forecasts, padded at episode end."""

        if self.t not in self._utility_forecast_cache:
            self._utility_forecast_cache[self.t] = {}
            visible_horizon = min(self.forecast_horizon, max(0, self.T - self.t))
            for utility in self.exogenous_series_layout["utility_prices"]:
                if visible_horizon == 0:
                    values = np.zeros(0, dtype=np.float32)
                else:
                    values = self._utility_forecast_models[utility].forecast(
                        self.exogenous_data.series["utility_prices"][:, self._exogenous_utility_indices[utility]],
                        start=self.t,
                        horizon=visible_horizon,
                    ).astype(np.float32)
                self._utility_forecast_cache[self.t][utility] = values

        window = np.zeros(
            (self.forecast_horizon, len(self.exogenous_series_layout["utility_prices"])),
            dtype=np.float32,
        )
        visible_horizon = min(self.forecast_horizon, max(0, self.T - self.t))
        for offset in range(visible_horizon):
            for utility_index, utility in enumerate(self.exogenous_series_layout["utility_prices"]):
                values = self._utility_forecast_cache[self.t][utility]
                if offset < len(values):
                    window[offset, utility_index] = values[offset]
        return window.reshape(-1)

    def _compute_padded_future_demand(self) -> np.ndarray:
        """
        Obtain the visible demand window and zero-pad it to the episode width.

        Inputs:
            - Nothing (taken from self)
        Outputs:
            - future demand + padding (ndarray)
        
        """
        
        future_demand = []
        signature = self._current_demand_signature()
        if signature != getattr(self, '_forecast_source_signature', None):
            self._reset_forecasts()
        if self.t not in getattr(self, '_forecast_cache', {}):
            self._forecast_cache[self.t] = {}
            for prod in self.products:
                visible_horizon = min(
                    self.forecast_horizon,
                    max(0, self.T - self.t),
                )
                if visible_horizon == 0:
                    values = np.zeros(0, dtype=np.float32)
                else:
                    values = self._forecast_models[prod].forecast(
                        self.demand.get(prod, []),
                        start=self.t,
                        horizon=visible_horizon,
                    ).astype(np.float32)
                self._forecast_cache[self.t][prod] = values

        visible_horizon = min(self.forecast_horizon, max(0, self.T - self.t))
        for offset in range(visible_horizon):
            for prod in self.products:
                values = self._forecast_cache[self.t][prod]
                future_demand.append(float(values[offset]) if offset < len(values) else 0.0)

        # Pad to full length
        total_length = self.T * len(self.products)
        future_demand += [0.0] * (total_length - len(future_demand))

        return np.array(future_demand, dtype=np.float32)

    def _current_demand_signature(self):
        return tuple(
            (product, np.asarray(self.demand.get(product, []), dtype=np.float64).tobytes())
            for product in self.products
        )

    def _reset_forecasts(self):
        settings = getattr(self, 'forecast_settings', {}) or {}
        mode = settings.get('mode', settings.get('forecast_mode', 'deterministic'))
        self.forecast_horizon = int(
            settings.get('forecast_horizon', settings.get('horizon', 3))
        )
        if self.forecast_horizon < 1:
            raise ValueError('forecast_horizon must be positive')
        known_steps = max(
            1,
            int(settings.get('known_steps', settings.get('forecast_known_steps', 1))),
        )
        if mode != 'deterministic':
            known_steps = 1
        config = ForecastConfig(
            mode=mode,
            known_steps=known_steps,
            noise_std=float(settings.get('noise_std', settings.get('forecast_noise_std', 0.0))),
            bias=float(settings.get('bias', settings.get('forecast_bias', 0.0))),
            # STN demand is represented with the environment's negative sign.
            clip_min=None,
        )
        base_seed = settings.get('seed', settings.get('forecast_seed', self._reset_seed))
        self._forecast_models = {
            product: ForecastModel(
                config,
                seed=_forecast_model_seed(base_seed, f"demand:{product}"),
            )
            for product in getattr(self, 'products', [])
        }
        self._forecast_cache = {}
        self._utility_forecast_models = {
            utility: ForecastModel(
                config,
                seed=_forecast_model_seed(base_seed, f"utility_price:{utility}"),
            )
            for utility in getattr(self, 'exogenous_series_layout', {}).get(
                'utility_prices', ()
            )
        }
        self._utility_forecast_cache = {}
        if hasattr(self, 'demand'):
            self._forecast_source_signature = self._current_demand_signature()

    def _update_state(self) -> np.ndarray:
        """
        Construct the observation vector for this current timestep.
            - Inventory for all resources (including equipments)
            - Pending outputs for resources that will be delivered at t+1.
            - Full demand trajectory (for products) + padding

        Inputs:
            - None

        Outputs:
            - state (ndarray)

        """

        self.logger.debug(f'---- Obtaining state at time step {self.t+1} ----')
        # Current state has the inventory
        self.logger.debug(f'---- Inventory : {self.inventory} ----')
        state_parts = [self.inventory]

        # Pending outputs for t+1
        pending = np.zeros((self.max_tau, len(self.pending_resources)), dtype=np.float32)

        for dt in range(1, self.max_tau + 1):
            delivery_time = self.t + dt
            if delivery_time in self.delayed_production_queue:
                for res, amount in self.delayed_production_queue[delivery_time]:
                    if res in self.pending_resource_indices:
                        res_idx = self.pending_resource_indices[res]
                        pending[dt - 1, res_idx] += amount
            
        # State has the pending outputs then
        self.logger.debug(f'---- Pending outputs : {pending.flatten()} ----')
        state_parts.append(pending.flatten())

        # State has the future demand (+ padding) finally
        self.logger.debug(f'---- Padded future demand : {self._compute_padded_future_demand()} ----')
        state_parts.append(self._compute_padded_future_demand())

        # Utility prices are observable over the configured forecast window.
        self.logger.debug(f'---- Utility price forecast : {self._compute_padded_future_utility_prices()} ----')
        state_parts.append(self._compute_padded_future_utility_prices())

        return np.concatenate(state_parts)


    def _compute_inventory_bounds(self, new_inventory: np.ndarray) -> bool:
        """
        Checks if any of the inventory bounds have been violated.

        Inputs
            - inventory (ndarray)

        Outputs
            - violated_or_not (bool)
        """
        violated = []

        for i, res in enumerate(self.resources):
            if res in self.reactants:
                continue
            if new_inventory[i] < self.lower_bounds[i] or new_inventory[i] > self.upper_bounds[i]:
                violated.append((res, new_inventory[i], self.lower_bounds[i], self.upper_bounds[i]))

        if violated:
            for res, inv, lb, ub in violated:
                self.logger.debug(f'---- {res} : {inv:.3f} (bounds: {lb:.3f}–{ub:.3f}) ----')
            penalized_violation = any(
                threshold_violation(
                    max(lb - inv, inv - ub, 0.0), self.penalty_threshold
                ) > 0.0
                for _res, inv, lb, ub in violated
            )
            if penalized_violation:
                self.env_spec_log['Penalties/inv_ub'] += 1
            return False
        return True

    def _update_fix_inventory(self, new_inventory: np.ndarray) -> np.ndarray:
        """
        Fixes the inventory in case of any overflow due to delivery of products based on prior executed task

        Inputs
            - inventory (ndarray)

        Outputs
            - updated inventory (ndarray)
        """
        for i, res in enumerate(self.resources):
            # skip reactants — we allow them to go below zero
            if res in self.reactants:
                continue
            
            if new_inventory[i] < self.lower_bounds[i]:
                new_inventory[i] = self.lower_bounds[i]
            elif new_inventory[i] > self.upper_bounds[i]:
                new_inventory[i] = self.upper_bounds[i]
       
        return new_inventory
        

    def _compute_resource_change(self, action: np.ndarray) -> np.ndarray:
        """
        Compute net change from tasks stoichiometry for reactants 
        Equipment consumption is applied separately.
        Products are entered into the buffer.

        Inputs
            - action (batch size of each task)

        Outputs
            - total_change (ndarray)
        """
        
        total_change = np.zeros_like(self.inventory, dtype=np.float32)
        
        for i, stoich in enumerate(self.task_stoichs):
            material_change = np.array([stoich.get(r, 0.0) for r in self.materials], dtype=np.float32)
            equipment_change = np.zeros(len(self.equipments))

            # Make sure no products are changed immediately.
            material_change = np.clip(material_change, a_min = None, a_max = 0.0)

            change = np.append(material_change, equipment_change)
            total_change += np.sum(action[i], axis = -1) * change
        
        return total_change


    def _compute_cost(self, inventory: np.ndarray) -> float:
        """
        Cost is defined as the number of constraint violations:
        - Inventory lower bound violation
        - Inventory upper bound violation

        Inputs:
            - inventory (np.ndarray): updated inventory after applying transition

        Returns:
            - cost (float): number of violated constraints
        """
    
        cost = 0.0
        for i, res in enumerate(self.resources):
            # Ignore reactants
            if res in self.reactants:
                continue  
            distance = max(
                self.lower_bounds[i] - inventory[i],
                inventory[i] - self.upper_bounds[i],
                0.0,
            )
            if threshold_violation(distance, self.penalty_threshold) > 0.0:
                cost += 1.0

        return cost

    def _compute_utility_cost(self, action: np.ndarray) -> float:
        """
        Compute the utility-based operating cost of executing tasks (based on batch size and utility usage).
            - Extract the utility cost at timestep t
            - Iterate over all utilities and add them multiplied by Uf
            - 
        Inputs:
            - action : ndarray
        
        Outputs:
            - utility_cost : float
        """
        total_cost = 0.0
        utility_prices = self.exogenous_data.at(self.t)["utility_prices"]

        for i in range(self.num_tasks):
            batch = action[i]
            utility_usage = self.task_utilities[i]

            for util, uf in utility_usage.items():
                price = utility_prices[self._exogenous_utility_indices[util]]
                total_cost += uf * price * batch
        
        total_cost = np.sum(total_cost)

        self.logger.debug(f'---- Utility cost computed : {total_cost}')

        return total_cost

    def _compute_reward(self, new_inventory: np.ndarray, action: np.ndarray) -> float:
        """
        Compute reward based on fulfilled demand (revenue) and utility cost.
        Apply penalty for unmet demand, ensuring product inventory does not go below min bound.

        Inputs:
            - new_inventory : ndarray
            - action : ndarray

        Outputs:
            - reward : float

        """

        # Initialize revenue from 0
        revenue = 0.0
        num_reactants = len(self.reactants)
        num_intermediates = len(self.intermediates)
        product_indices = range(
            num_reactants + num_intermediates, 
            num_reactants + num_intermediates + len(self.products)
        )
        product_indices_list = list(product_indices)

        current_demand = self._compute_current_demand()
        product_price = {prod: self.prods_dict[prod]['cost'] for prod in self.products}

        # Extract product inventories
        prod_inventory = new_inventory[product_indices_list]

        # Minimum inventory bounds for products
        min_inventory = np.array([self.lower_bounds[idx] for idx in product_indices_list])

        # Available inventory to fulfill demand (without dropping below min bounds)
        available_to_fulfill = np.clip(prod_inventory - min_inventory, a_min = 0.0, a_max = None)

        # Calculate revenue from fulfilled demand
        sales = np.zeros(len(self.products), dtype=np.float32)
        for k, prod in enumerate(self.products):
            units_sold = min(available_to_fulfill[k], -current_demand[k])
            sales[k] = units_sold
            revenue += units_sold * product_price.get(prod)

        for k, inv_idx in enumerate(product_indices):
            new_inventory[inv_idx] -= sales[k]

        # Utility cost of executing the action
        utility_cost = self._compute_utility_cost(action)

        # Unmet demand = total demand - fulfilled amount
        unmet_demand = -current_demand - np.minimum(-current_demand, available_to_fulfill)
        self._step_unmet_demand = float(np.maximum(unmet_demand, 0.0).sum())
        penalized_unmet_demand = threshold_violation(
            unmet_demand, self.penalty_threshold
        )
        unmet_penalty = sum(
            1.5 * penalized_unmet_demand[i] * product_price.get(prod)
            for i, prod in enumerate(self.products)
        )
        
        reactant_penalty = 0.0
        for r in self.reactants:
            inv_idx = self.resources.index(r)
            deficit = -min(new_inventory[inv_idx], 0.0)  # Only if below zero
            if deficit > 0:
                price = self.raws_dict[r]['cost']  # Cost of buying that reactant
                reactant_penalty += deficit * price
                new_inventory[inv_idx] = 0.0


        reward = revenue - utility_cost - unmet_penalty + reactant_penalty
    
        self.logger.debug(f"---- Revenue : {revenue:.3f}, Util Cost : {utility_cost:.3f}, Unmet Penalty : {unmet_penalty:.3f}, Reactant order: {reactant_penalty:.3f} ----")
        self.env_spec_log['Rewards/revenue'] += revenue
        self.env_spec_log['Rewards/utility_cost'] += utility_cost
        self.env_spec_log['Rewards/unmet_penalty'] += unmet_penalty
        self.env_spec_log['Rewards/reactant_penalty'] += reactant_penalty

        return reward

    def _compute_sanitization_cost(self, raw_action: np.ndarray, sanitized_action: np.ndarray) -> float:
        """
        If action is getting sanitized then there should be a small cost associated with it
        The raw action is scaled as it a part of the model rather than env.

        Inputs:
            - raw : ndarray (raw action)
            - final : ndarray (sanitized action)

        Outputs:
            - cost : scalar (how much sanitized action is different from raw action) Higher values mean more sanitization was necessary.

        """
        scaled_action = 0.5 * (raw_action + 1.0) * (self.max_batch - self.min_batch) + self.min_batch
        scaled_action[scaled_action <= 1e-3] = 0.0
        
        if not isinstance(sanitized_action, torch.Tensor):
            sanitized_action = torch.from_numpy(sanitized_action)
        if not isinstance(scaled_action, torch.Tensor):
            scaled_action = torch.from_numpy(scaled_action)

        magnitude = torch.abs(scaled_action - sanitized_action).detach().cpu().numpy()
        penalized_magnitude = threshold_violation(
            magnitude, self.penalty_threshold
        )
        return float(np.count_nonzero((magnitude > 1e-4) & (penalized_magnitude > 0.0)))
    
    def _update_delivery_products(
        self, inventory=None, charged_violations=None
    ) -> float:
        """
        Deliver arrivals due now and return the cost of newly violated bounds.

        Inputs:
            - inventory (optional mutable inventory receiving arrivals)
            - charged_violations (bounds already charged during this transition)
        Outputs : 
            - arrival_cost (one per newly violated resource bound)
        
        """
        if inventory is None:
            inventory = self.inventory

        snap_network_inventory_roundoff(
            inventory,
            self.lower_bounds,
            self.upper_bounds,
            self._reactant_resource_indices,
        )
        arrivals = self.delayed_production_queue.pop(self.t, [])
        if not arrivals:
            return 0.0

        inventory_before_arrivals = inventory.copy()
        for res, amount in arrivals:
            res_idx = self.resources.index(res)
            inventory[res_idx] += amount
        snap_network_inventory_roundoff(
            inventory,
            self.lower_bounds,
            self.upper_bounds,
            self._reactant_resource_indices,
        )

        if charged_violations is None:
            charged_violations = np.zeros(len(self.resources), dtype=bool)

        arrival_cost = 0.0
        for i, res in enumerate(self.resources):
            if res in self.reactants:
                continue
            violated_before = (
                inventory_before_arrivals[i] < self.lower_bounds[i]
                or inventory_before_arrivals[i] > self.upper_bounds[i]
            )
            violated_after = (
                inventory[i] < self.lower_bounds[i]
                or inventory[i] > self.upper_bounds[i]
            )
            if violated_after and not violated_before and not charged_violations[i]:
                charged_violations[i] = True
                distance = max(
                    self.lower_bounds[i] - inventory[i],
                    inventory[i] - self.upper_bounds[i],
                    0.0,
                )
                if threshold_violation(distance, self.penalty_threshold) > 0.0:
                    arrival_cost += 1.0
                    self.env_spec_log['Penalties/inv_ub'] += 1
                self.logger.debug(
                    f'---- {res} violates inventory bounds after arrival: '
                    f'{inventory[i]:.3f} not in '
                    f'[{self.lower_bounds[i]:.3f}, {self.upper_bounds[i]:.3f}] ----'
                )

        # Preserve physical arrivals, including any amount above capacity. The
        # Gymnasium adapter exposes unbounded inventory observations so callers
        # can see this violation instead of losing stock through implicit repair.
        return arrival_cost


    def _update_scheduled_products(self, new_inventory, action):
        """
        Compute the inventory change of products and intermediates due to completion of ongoing tasks.

        Inputs:
            - new_inventory (ndarray) : Current inventory
            - action (ndarray) : sanitized action

        Outputs : 
            - new_inventory : updated inventory after computing product deliveries
        
        """
        # Schedule production of products in a buffer
        for i in range(self.num_tasks):
            for e, equip in enumerate(self.equipments):
                tau = self.task_taus[i]
                batch = action[i, e]
                task_stoich = self.task_stoichs[i]
                
                for res, coeff in task_stoich.items():
                    # Products get added to production queue
                    if coeff > 0:  
                        delivery_time = self.t + tau[res]
                        # Check if other tasks ending at that time
                        self.delayed_production_queue.setdefault(delivery_time, [])
                        self.delayed_production_queue[delivery_time].append((res, coeff * batch))

        return new_inventory

    def _charge_terminal_disposal_cost(self) -> float:
        """Deduct configured disposal costs for finished goods left at horizon."""

        if (
            self._terminal_disposal_charged
            or 'Rewards/disposal_cost' not in self.env_spec_log
        ):
            return 0.0

        disposal_cost = terminal_product_disposal_cost(
            self.inventory,
            self.resources,
            self.product_disposal_costs,
            self.delayed_production_queue,
            self.T,
        )
        self.reward -= disposal_cost
        self.env_spec_log['Rewards/disposal_cost'] += disposal_cost
        self._terminal_disposal_charged = True
        return disposal_cost
    
    def sanitize_action(self, raw_action: np.ndarray) -> np.ndarray:
        """
        Sanitize and scale raw actions from the RL policy output.
            - raw_action is assumed to be in [-1, 1]^num_tasks x max_equipments.
            - Scaled to [min_batch, max_batch]^num_tasks.
            - If |raw_action| <= 1e-4, the task is assumed to be not initiated.
            - Sets batch size to 0 or min batch based on the current resource inv and specified lower limits
            - Block tasks if there is insufficient equipment units for that task.

        Inputs:
            - raw action (torch.tensor)
        Outputs:
            - sanitized action (torch.tensor)
    
        """
        self.logger.debug('---- Sanitising action ----')
        duplicate_inventory = self.inventory.copy()

        scaled_action = 0.5 * (raw_action + 1.0) * (self.max_batch - self.min_batch) + self.min_batch
        inactive = scaled_action <= 1e-3
        scaled_action[inactive] = 0.0
        self.logger.debug(f'---- Scaled action: {scaled_action} ----')
        
        candi_action = np.zeros_like(scaled_action)
        final_action = np.zeros_like(scaled_action)

        # Second pass: inventory bound feasibility (including effects of this action)
        for i in range(self.num_tasks):
            for e, equip in enumerate(self.equipments):
                scaled_batch = scaled_action[i, e]
                raw_batch = raw_action[i, e]

                # raw action is nearly 0.
                if np.abs(scaled_batch) <= 1e-3:
                    continue

                stoich = self.task_stoichs[i]
                max_feasible_batch = np.inf  # Initialize with no upper limit (start with the whole batch).

                # Check consumption side for each resource
                for j, r in enumerate(self.materials):
                    if r in self.reactants:
                        continue
                    coeff = stoich.get(r, 0.0)
                    if coeff < 0:  # Only consider consumption terms
                        # How much we can afford to consume without violating the lower bound
                        available = np.clip(self.inventory[j] - self.lower_bounds[j], a_min = 0.0, a_max = None)
                        feasible_batch_r = available / abs(coeff)  # Maximum batch that does not violate the lower bound
                        max_feasible_batch = min(max_feasible_batch, feasible_batch_r)  # Get the limiting factor

                # If the action would deplete the resource below its lower bound, clamp it to the feasible batch size
                if max_feasible_batch < scaled_batch:
                    # Try clamping to min_batch (if min_batch itself violates the lower bound, reject action)
                    if max_feasible_batch < self.min_batch[i, e]:
                        candi_action[i, e] = 0.0  # Infeasible action, set to 0
                    else:
                        candi_action[i, e] = max_feasible_batch  # Clamp batch to feasible amount

                    self.logger.debug(f"---- Task {i+1} on equipment {e+1} clamped to {candi_action[i, e]:.3f} ----")
                    if threshold_violation(
                        scaled_batch - candi_action[i, e], self.penalty_threshold
                    ) > 0.0:
                        self.env_spec_log["Penalties/inv_lb"] += 1
                else:
                    # Action is feasible, keep the scaled batch as predicted by the agent
                    candi_action[i, e] = scaled_batch

        self.logger.debug(f'---- Action after inv based sanitization : {candi_action} ----')

        # First pass: equipment feasibility using current inventory
        for i in range(self.num_tasks):
            for e, equip in enumerate(self.equipments):
                if candi_action[i, e] <= 1e-8:
                    continue
                
                if duplicate_inventory[self.resources.index(equip)] <= 0:
                    if threshold_violation(
                        candi_action[i, e], self.penalty_threshold
                    ) > 0.0:
                        self.env_spec_log["Penalties/equip_lb"] += 1
                    continue
                else:
                    # Reduce equipments to track combinationally infeasible tasks
                    final_action[i, e] = candi_action[i, e]
                    # reduce no of units of that equipment
                    duplicate_inventory[self.resources.index(equip)] -= 1

        self.logger.debug(f'---- Action after equipment-based sanitization : {final_action} ----')

        return final_action
    
    def step(self, action) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """
        Step function that updates the state based on the action 
            - Sanitization the action based on bounds
            - Computes inventory change for all resources (materials : _compute_resource_change)
            - Computes equipment unit change for all equipments ()

        Inputs:
            - action (ndarray)
        Outputs:
            - new state, reward - cost (feasibility checks), truncated (bool), terminated (bool) (ndarray)
    
        """
        if torch.is_tensor(action):
            action = action.detach().cpu().numpy()

        # Clip action between -1.0 and 1.0
        action = unflatten_action_vector(action, self.num_tasks, len(self.equipments))
        action = np.clip(action, a_min = -1.0, a_max = 1.0)

        self.logger.debug(f'---- Raw action: {action} ----')
        sanitized_action = self.sanitize_action(action)
        self.logger.debug(f'---- Final sanitized action: {sanitized_action} ----')
        sanit_cost = self._compute_sanitization_cost(action, sanitized_action)

        #_, reward, cost, terminated, truncated = self._transition(sanitized_action)

        
        # Start with the current inventory
        new_inventory = self.inventory.copy()

        new_inventory = self._update_scheduled_products(new_inventory, sanitized_action)

        # Calculate change of each resource
        resource_change = self._compute_resource_change(sanitized_action)
        # Update inventory
        new_inventory += resource_change
        snap_network_inventory_roundoff(
            new_inventory,
            self.lower_bounds,
            self.upper_bounds,
            self._reactant_resource_indices,
        )

        # Feasibility checks.
        # Important as production from buffer might cause inv surplus
        inv_ok = self._compute_inventory_bounds(new_inventory)
        feasible = inv_ok 

        charged_violations = np.zeros(len(self.resources), dtype=bool)
        if not feasible:
            charged_violations = (
                (new_inventory < self.lower_bounds)
                | (new_inventory > self.upper_bounds)
            )
            for reactant in self.reactants:
                charged_violations[self.resources.index(reactant)] = False
            self.cost = self._compute_cost(new_inventory)
            # Zero-time outputs belong to this period and must be available to
            # its reward calculation. Keep the existing repair after reward.
            self.cost += self._update_delivery_products(new_inventory, charged_violations)
            self.reward = self._compute_reward(new_inventory, sanitized_action)  # Heavy penalty.
            truncated = False
            new_inventory = self._update_fix_inventory(new_inventory) # Bound the inventories between lower and upper bounds.
        else:
            # For each executed task, update equipment consumption.
            for i in range(self.num_tasks):
                for e, equip in enumerate(self.equipments):
                    tau = self.task_taus[i]
                    last_tau = max([t for _, t in tau.items()])
                    
                    if not sanitized_action[i, e]:
                        continue
                    # For every equipment required, consume one unit immediately.
                
                    new_inventory[self.resources.index(equip)] -= 1
                    ret_time = self.t + last_tau

                    self.delayed_production_queue.setdefault(ret_time, [])
                    self.delayed_production_queue[ret_time].append((equip, 1.0))

                    # Schedule the return at t + tau.
                    # if 'equipment_returns' not in self.delayed_production_queue:
                    #     self.delayed_production_queue['equipment_returns'] = {}
                    
                    # if self.t + last_tau not in self.delayed_production_queue['equipment_returns']:
                    #     self.delayed_production_queue['equipment_returns'][self.t + last_tau] = []
                    # self.delayed_production_queue['equipment_returns'][self.t + last_tau].append((equip, 1.0))
        
            # State most likely to be feasible
            self.cost = 0.0
            self.cost += self._update_delivery_products(new_inventory, charged_violations)
            # Calculate the reward for this action
            self.reward = self._compute_reward(new_inventory, sanitized_action)
            truncated = False

        # Update inventory for next time step
        self.inventory = new_inventory
        self.t += 1
        self.cost += self._update_delivery_products(self.inventory, charged_violations)
        state = self._update_state()
        terminated = self.t >= self.T
        disposal_cost = self._charge_terminal_disposal_cost() if terminated else 0.0
        
        self.cost += self.sanitization_cost_weight * sanit_cost
        self.cost = self.cost_coefficient * self.cost

        return (
            torch.from_numpy(state).float().to(self.device),
            torch.tensor(self.reward - self.cost, dtype=torch.float32, device=self.device),
            torch.tensor(terminated, dtype=torch.bool, device=self.device),
            torch.tensor(truncated, dtype=torch.bool, device=self.device),
            {"unmet_demand": self._step_unmet_demand, "surplus_charge": disposal_cost}
        )

    def render(self) -> Any:
        # For debugging: display the current time and inventory.
        self.logger.debug(f"Time: {self.t}, Inventory: {self.inventory}")
        return self.inventory

    def greedy_action(self, observation=None):
        """Return feasible task/equipment batches for the visible demand."""

        from algorithms.greedy_agents.stn_agent import stn_greedy_action
        return stn_greedy_action(self, observation)

    def make_greedy_agent(self):
        """Return the shared Agent-compatible STN baseline."""

        from algorithms.greedy_agents.stn_agent import make_stn_greedy_agent
        return make_stn_greedy_agent(self)

    def close(self) -> None:
        return None

    def set_seed(self, seed: int) -> None:
        self.np_random, self.np_random_seed = gym.utils.seeding.np_random(seed)

    def spec_log(self, logger : Logger) -> None:
        for key, val in self.env_spec_log.items():
            logger.store({key : val})
            self.env_spec_log[key] = 0.0

    @property
    def max_episode_steps(self) -> int:
        return self.T  # or self.num_periods
