'''
Sai Madhukiran Kompalli

Grid Integrated Energy Storage Environment

'''
# export PATH="$CONDA_PREFIX/bin:$PATH"

import numpy as np
import gymnasium as gym
from gymnasium.spaces.utils import flatten_space
import torch as th
import json
import json, os
from pathlib import Path
from environments.penalties import (
    ENERGY_ROUNDOFF_ATOL,
    penalty_threshold_from_config,
    surplus_charge_from_config,
    threshold_violation,
    validate_penalty_threshold,
)
from utils import assign_env_config, flatten_and_track_mappings

try:
    from environments.forecasting import (
        EpisodeExogenousData,
        ForecastConfig,
        ForecastModel,
        episode_rng,
    )
except ImportError:  # pragma: no cover - used only by legacy direct imports
    EpisodeExogenousData = None
    ForecastConfig = None
    ForecastModel = None
    episode_rng = None

class BatteryOperationEnv(gym.Env):
    _CONFIG_SCHEMA = {
        "time_periods": int,                             # T: total time steps
        "Buses": list,                                   # N buses
        "Generators": list,                              # G generators
        "TransmissionLines": list,                       # L lines
        "DeEnergizedLines": list,                  # static set of lines always de-energized
        "BusGeneratorLink": dict,                        # mapping g -> bus n
        "LineSusceptance": dict,                         # Bij for each line
        "LinePowerFlowLimit": dict,                      # f_max for each line
        "LineUpperVoltageAngle": dict,                   # θ_upper for each line
        "LineLowerVoltageAngle": dict,                   # θ_lower for each line
        "PowerDemandAtBus": dict,                        # mapping n -> {t: demand}
        "BatteryLowLimit": dict,                         # Emin_n
        "BatteryUpLimit": dict,                          # Emax_n
        "BatteryInitialCharge": dict,                    # E_n,0
        "LowerBatteryChargeRate": dict,                  # pc_min_n
        "UpperBatteryChargeRate": dict,                  # pc_max_n
        "LowerBatteryDischargeRate": dict,               # pd_min_n
        "UpperBatteryDischargeRate": dict,               # pd_max_n
        "ChargeEfficiency": float,                       # η
        "CarryOverRate": float,                          # γ
        "PolynomialDegree": int,                         # number of cost coefficients
        "GeneratorCost": dict,                           # mapping g -> [C0, C1, ..., C_{d-1}]
        "Kslack": float,                                 # penalty per unit slack
        "Kls": float,                                    # penalty per unit load-shedding
        "ThetaMax": float,                               # absolute angle bound
        "PhiBalance": float,                             # ϕ_bal
        "PhiThetaAction": float,                         # ϕ_θ,act (action clipping)
        "PhiPower": float,                               # ϕ_power
        "PhiCharge": float,                              # ϕ_charge
        "PhiDischarge": float,                           # ϕ_discharge
        "PhiSlack": float,                               # ϕ_slack (obs bound)
        "PhiShed": float,                                # ϕ_shed (obs bound)
        "PhiSOC": float,                                 # ϕ_soc
        "PhiTheta": float,                               # ϕ_θ (obs bound)
        "PhiFlowRatio": float,                           # ϕ_flow_ratio
        "smax": float,                                   # max slack per bus
        "dmax_global": float,                            # global max shed
        "DemandForecastHorizon": int,                     # k-hour forecast window
        "GeneratorLowerLimit": dict,    # pᵍ_min for each generator  
        "GeneratorUpperLimit": dict,   # pᵍ_max for each generator
        "forecast_mode": str,
        "forecast_known_steps": int,
        "forecast_noise_std": float,
        "forecast_bias": float,
        "surplus_charge": float,

    }

    def __init__(self, env_id: str = 'Battery-v0', **kwargs):
        super().__init__()
        if 'config_path' in kwargs:
            raise TypeError("Use 'config_file' to provide the Grid Storage configuration.")
        self.env_id = env_id
        self._device = kwargs.pop('device', 'cuda' if th.cuda.is_available() else 'cpu')
        self._seed = kwargs.pop('seed', None)
        has_penalty_threshold_override = 'penalty_threshold' in kwargs
        penalty_threshold_override = kwargs.pop('penalty_threshold', None)
        self.penalty_threshold = 0.0
        self.DemandForecastHorizon = 3

        # --- 1) Load and validate configuration ---
        config_path = kwargs.pop('config_file', None)
        if config_path is None:
            raise ValueError("`config_file` must be provided in kwargs")
        forecast_overrides = {
            key: kwargs.pop(key)
            for key in (
                'forecast_mode', 'forecast_known_steps',
                'forecast_noise_std', 'forecast_bias'
            )
            if key in kwargs
        }
        raw_cfg = self.load_config(config_path)
        self.config_file = str(config_path)
        assign_env_config(self, raw_cfg)
        if has_penalty_threshold_override:
            configured_threshold = penalty_threshold_from_config(
                self._config_document, explicit=penalty_threshold_override
            )
        else:
            configured_threshold = penalty_threshold_from_config(
                self._config_document
            )
        self.penalty_threshold = validate_penalty_threshold(configured_threshold)
        charge_config = (
            self._config_document
            if "surplus_charge" in self._config_document
            else raw_cfg
        )
        self.surplus_charge = surplus_charge_from_config(charge_config)
        self.last_surplus_charge = 0.0
        self.unmet_demand = 0.0
        self.backup_generation = 0.0
        for key, value in forecast_overrides.items():
            setattr(self, key, value)

        # --- Forecast horizon k ---
        self.k = int(self.DemandForecastHorizon)
        self.forecast_mode = getattr(self, 'forecast_mode', 'deterministic')
        self.forecast_known_steps = int(getattr(self, 'forecast_known_steps', 1))
        if self.forecast_mode in ('unbiased', 'biased'):
            self.forecast_known_steps = 1
        self.forecast_noise_std = float(getattr(self, 'forecast_noise_std', 0.0))
        self.forecast_bias = float(getattr(self, 'forecast_bias', 0.0))
        if ForecastModel is None:
            raise ImportError('environments.forecasting is required for GridStorage environments')

        # --- 2) Dimensions and indices ---
        self.Buses = list(self.Buses)
        self.Generators = list(self.Generators)
        self.TransmissionLines = list(self.TransmissionLines)
        self.T = int(self.time_periods)
        self.N = len(self.Buses)
        self.G = len(self.Generators)
        self.L = len(self.TransmissionLines)
        self.bus_idx = {b: i for i, b in enumerate(self.Buses)}
        self.gen_idx = {g: i for i, g in enumerate(self.Generators)}
        self.line_idx = {l: i for i, l in enumerate(self.TransmissionLines)}

        # Precompute generator-to-bus incidence
        self.gen_to_bus = np.zeros((self.N, self.G), dtype=np.float32)
        for g in self.Generators:
            b = self.BusGeneratorLink[g]
            self.gen_to_bus[self.bus_idx[b], self.gen_idx[g]] = 1.0

        self.GeneratorsAtBus = {
            n: [g for g, b in self.BusGeneratorLink.items() if b == n]
            for n in self.Buses
        }

        self.LinesToN = {
            n: [l for l in self.TransmissionLines if l[1] == n]
            for n in self.Buses
        }
        self.LinesFromN = {
            n: [l for l in self.TransmissionLines if l[0] == n]
            for n in self.Buses
        }


        # --- 3) Precompute static matrices ---
        self._prepare_power_flow_matrices()
        self.E_cap_min = np.array([self.BatteryLowLimit[n] for n in self.Buses], dtype=np.float32)
        self.E_cap_max = np.array([self.BatteryUpLimit[n] for n in self.Buses], dtype=np.float32)
        self.p_lim_vec = np.array([self.LinePowerFlowLimit[l] for l in self.TransmissionLines], dtype=np.float32)

        # --- 4) Penalty factors from config ---
        self.phi = {
            'balance':     self.PhiBalance,
            'theta_act':   self.PhiThetaAction,
            'power':       self.PhiPower,
            'charge':      self.PhiCharge,
            'discharge':   self.PhiDischarge,
            'slack':   self.PhiSlack,
            'shed':    self.PhiShed,
            'soc':         self.PhiSOC,
            'theta_obs':   self.PhiTheta,
            'flow_ratio':  self.PhiFlowRatio,
        }

        # --- 5) Action and observation spaces ---
        self.forecast_model = ForecastModel(
            ForecastConfig(
                mode=self.forecast_mode,
                known_steps=self.forecast_known_steps,
                bias=self.forecast_bias,
                noise_std=self.forecast_noise_std,
                clip_min=0.0,
            ),
            seed=self._seed,
        )
        self.reset(seed=self._seed)
        self._build_action_space()
        if self.forecast_mode != 'deterministic':
            self.max_demand += abs(self.forecast_bias) + 4.0 * self.forecast_noise_std
        self._build_observation_space()

        # --- 6) Loggers ---
        self.env_spec_log = {
        # action‐clip penalties
        'Total penalty: power below lower':   0.0,
        'Num power below lower':              0,
        'Total penalty: power above upper':   0.0,
        'Num power above upper':              0,
        'Total penalty: charge below lower':  0.0,
        'Num charge below lower':             0,
        'Total penalty: charge above upper':  0.0,
        'Num charge above upper':             0,
        'Total penalty: discharge below lower': 0.0,
        'Num discharge below lower':         0,
        'Total penalty: discharge above upper': 0.0,
        'Num discharge above upper':         0,
        'Total penalty: shed below lower':    0.0,
        'Num shed below lower':              0,
        'Total penalty: shed above upper':    0.0,
        'Num shed above upper':              0,
        'Total penalty: theta below lower':   0.0,
        'Num theta below lower':             0,
        'Total penalty: theta above upper':   0.0,
        'Num theta above upper':             0,
        # obs‐bounds penalties
        'Total penalty: SOC below lower':     0.0,
        'Num SOC below lower':               0,
        'Total penalty: SOC above upper':     0.0,
        'Num SOC above upper':               0,
        'Total penalty: theta below lower':   0.0,
        'Num theta below lower':             0,
        'Total penalty: theta above upper':   0.0,
        'Num theta above upper':             0,
        'Total penalty: flow_ratio below lower': 0.0,
        'Num flow_ratio below lower':       0,
        'Total penalty: flow_ratio above upper': 0.0,
        'Num flow_ratio above upper':       0,
        'Total penalty: slack below lower':  0.0,
        'Num slack below lower':            0,
        'Total penalty: slack above upper':  0.0,
        'Num slack above upper':            0,
        # summary stats
        'num_steps':         0,
        'num_episodes':      0,
        'sum reward':        0.0,
        'sum reward square': 0.0,
        'sum cost':          0.0,
        'sum cost square':   0.0,
        }

    def _get_state(self, mode='arr'):
        """
        Return the current state as a flattened array or nested dict.

        Parameters
        ----------
        mode : {'arr', 'dict'}
            If 'dict', return nested state dict; else return flattened array.
        """
        if mode == 'dict':
            return self.state
        flat_obs, mapping = flatten_and_track_mappings(self.state)
        self.mapping_obs = mapping
        return flat_obs

    def _initialize_state(self):
        """
        Initialize time-series data for SOC, line flows, bus angles, slacks, and demand history.
        """
        # 1) Battery SOC at t=1
        self.E = np.array(
            [self.BatteryInitialCharge[n] for n in self.Buses],
            dtype=np.float32
        )
        # 2) No prior flows or angles
        self.last_flow = np.zeros(self.L, dtype=np.float32)
        # Store most recent bus angles (θn,t), initialize to zero
        self.theta = np.zeros(self.N, dtype=np.float32)
        # 3) Slack generation per bus
        self.slack = np.zeros(self.N, dtype=np.float32)
        # 4) Demand lookup {(n, t) → dn,t}
        self.demand = dict(self.PowerDemandAtBus)
        self.max_demand = max(self.demand.values())
        demand_truth = np.asarray(
            [
                [self.demand.get((bus, period), 0.0) for bus in self.Buses]
                for period in range(1, self.T + 1)
            ],
            dtype=np.float64,
        )
        self.exogenous = EpisodeExogenousData(
            {"demand": demand_truth}, seed=self._episode_seed
        )
        self.actual_truth = self.exogenous.series["demand"]

    def _forecast_bus(self, bus):
        """Return the seeded forecast window beginning at the current period."""

        realized = self.actual_truth[:, self.bus_idx[bus]]
        return self.forecast_model.forecast(
            realized,
            start=max(0, int(self.t) - 1),
            horizon=int(self.DemandForecastHorizon),
        )


    def _build_state_dict(self):
        """
        Construct the nested state dict at the current timestep self.t,
        matching st = (SOC, Θ, Φ, f, s, D… , τ) as per §1.7.3.
        """
        t = self.t

        # — demand look-ahead window Dn,t:t+k−1 (forecasted beyond the exact
        # next-period value according to the shared information pattern)
        demand_window = {}
        for i, n in enumerate(self.Buses):
            demand_window[n] = self._forecast_bus(n).tolist()

        # — normalized SOCn,t = En,t / Emax_n
        soc = {
            n: float(self.E[i] / self.E_cap_max[i])
            for i, n in enumerate(self.Buses)
        }

        # — normalized voltage-angle differences Θℓ,t
        theta_norm = {}
        for ℓ in self.TransmissionLines:
            i, j = ℓ
            raw = self.theta[self.bus_idx[i]] - self.theta[self.bus_idx[j]]
            θ_plus  = self.LineUpperVoltageAngle[ℓ]
            θ_minus = self.LineLowerVoltageAngle[ℓ]
            theta_norm[ℓ] = float(
                (2 * raw - (θ_plus + θ_minus)) / (θ_plus - θ_minus)
            )

        # — line-loading ratios Φℓ,t = fℓ,t / f_max, and raw flows fℓ,t
        flow_ratio = {}
        flow       = {}
        for idx, ℓ in enumerate(self.TransmissionLines):
            fℓ = self.p_lim_vec[idx]
            fl = self.last_flow[idx]
            flow_ratio[ℓ] = float(fl / (fℓ or 1.0))
            flow[ℓ]       = float(fl)

        # — slack sn,t per bus
        slack = {
            n: float(self.slack[self.bus_idx[n]])
            for n in self.Buses
        }

        # — normalized time τt = (t−1)/(T−1)
        tau = float((t - 1) / max(self.T - 1, 1))

        self.demand_forecast = np.asarray(
            [demand_window[n] for n in self.Buses], dtype=np.float32
        )

        self.state = {
            'soc':           soc,
            'theta':         theta_norm,
            'flow_ratio':    flow_ratio,
            'flow':          flow,
            'slack':         slack,
            'demand_window': demand_window,
            'tau':           tau
        }

    def _prepare_power_flow_matrices(self):
        """
        Precompute matrices for DC power-flow per §1.7.2:
          1) Reduced susceptance Laplacian (for solving θ).
          2) Line susceptance-incidence matrix (for f = B_lines · θ).
        """
        # full N×N susceptance Laplacian B
        B = np.zeros((self.N, self.N), dtype=np.float32)
        for (i, j), Bij in self.LineSusceptance.items():
            ii, jj = self.bus_idx[i], self.bus_idx[j]
            B[ii, ii] += Bij
            B[jj, jj] += Bij
            B[ii, jj] -= Bij
            B[jj, ii] -= Bij
        # reduced by removing reference bus (index 0)
        self.B_reduced = B[1:, 1:]  # :contentReference[oaicite:0]{index=0}:contentReference[oaicite:1]{index=1}

        # build L×N incidence C and form B_lines = diag(Bij) · C
        C = np.zeros((self.L, self.N), dtype=np.float32)
        for idx, (frm, to) in enumerate(self.TransmissionLines):
            i, j = self.bus_idx[frm], self.bus_idx[to]
            C[idx, i] =  1.0
            C[idx, j] = -1.0
        b_vec = np.array([self.LineSusceptance[line] for line in self.TransmissionLines],
                         dtype=np.float32)
        self.B_lines = np.diag(b_vec) @ C

    def _build_action_space(self):
        """
        Normalized input a_norm ∈ [−1,1]^(G+3N+(N−1)) is affinely mapped to:
          amin = (pmin, pc_min, pd_min, 0_N, -Θmax_{N-1})
          amax = (pmax, pc_max, pd_max, dmax_global·1_N, Θmax·1_{N−1})
        then clipped to bounds (§1.7.4) :contentReference[oaicite:2]{index=2}:contentReference[oaicite:3]{index=3}.
        """
        # physical bounds
        pmin = np.array([self.GeneratorLowerLimit[g] for g in self.Generators], dtype=np.float32)
        pmax = np.array([self.GeneratorUpperLimit[g] for g in self.Generators], dtype=np.float32)
        pc_min = np.array([self.LowerBatteryChargeRate[n] for n in self.Buses], dtype=np.float32)
        pc_max = np.array([self.UpperBatteryChargeRate[n] for n in self.Buses], dtype=np.float32)
        pd_min = np.array([self.LowerBatteryDischargeRate[n] for n in self.Buses], dtype=np.float32)
        pd_max = np.array([self.UpperBatteryDischargeRate[n] for n in self.Buses], dtype=np.float32)
        zeros_N = np.zeros(self.N, dtype=np.float32)
        theta_max = np.full(self.N - 1, self.ThetaMax, dtype=np.float32)
        shed_max  = np.full(self.N, self.dmax_global, dtype=np.float32)

        self.amin = np.concatenate([pmin, pc_min, pd_min, zeros_N, -theta_max])
        self.amax = np.concatenate([pmax, pc_max, pd_max, shed_max,  theta_max])

        # policy sees normalized cube
        dim = self.G + 3*self.N + (self.N - 1)
        self.action_space = gym.spaces.Box(
            low  = -np.ones(dim, dtype=np.float32),
            high =  np.ones(dim, dtype=np.float32),
            dtype = np.float32
        )

    def _build_observation_space(self):
        """
        Build the observation space and safety limits in flattened mapping order.

        Native observations remain truthful when physical values exceed safety
        limits, so the Gymnasium space is unbounded and the original finite
        limits are stored in immutable safety_observation_low/high arrays.
        """
        _, mapping = flatten_and_track_mappings(self.state)
        self.mapping_obs = mapping

        line_limits = {str(line): float(self.LinePowerFlowLimit[line])
                       for line in self.TransmissionLines}
        lows = []
        highs = []
        for _index, path in mapping:
            category = path[0] if path else None

            # Empty dictionaries flatten to a numeric zero placeholder.
            # Give that placeholder neutral limits while preserving its slot.
            if len(path) == 1 and category in {
                'theta', 'flow_ratio', 'flow', 'soc', 'slack', 'demand_window'
            }:
                low, high = 0.0, 0.0
            elif category == 'soc':
                low, high = 0.0, 1.0
            elif category in ('theta', 'flow_ratio'):
                low, high = -1.0, 1.0
            elif category == 'flow':
                limit = line_limits[path[1]]
                low, high = -limit, limit
            elif category == 'slack':
                low, high = 0.0, float(self.smax)
            elif category == 'demand_window':
                low, high = 0.0, float(self.max_demand)
            elif category == 'tau':
                low, high = 0.0, 1.0
            else:
                # Unknown flattened fields should not inherit another
                # category's physical limits.
                low, high = -np.inf, np.inf

            lows.append(low)
            highs.append(high)

        lows = np.asarray(lows, dtype=np.float32)
        highs = np.asarray(highs, dtype=np.float32)
        self.safety_observation_low = lows.copy()
        self.safety_observation_high = highs.copy()
        self.safety_observation_low.setflags(write=False)
        self.safety_observation_high.setflags(write=False)

        # Observations expose the physical state, including bound violations.
        # The former finite limits remain available to the safety checker.
        self.observation_space = gym.spaces.Box(
            low=np.full_like(lows, -np.inf),
            high=np.full_like(highs, np.inf),
            dtype=np.float32,
        )

    def reset(self, seed=None, options=None):
        """
        Reset the environment at t=1, reinitialize SOC, flows, angles, slacks, and state.

        Returns:
            obs (torch.Tensor): flattened initial observation.
            info (dict): {'dict_state', 'terminated', 'truncated'}.
        """
        super().reset(seed=seed)
        if seed is not None:
            self._seed = int(seed)
        self._episode_seed = int(self.np_random.integers(0, 2**32 - 1))
        self.t = 1
        self.terminated = False
        self.truncated  = False
        self.reward = 0.0
        self.cost = 0.0
        self.reward_ep = 0.0
        self.cost_ep = 0.0
        self.unmet_demand = 0.0
        self.backup_generation = 0.0
        self.last_surplus_charge = 0.0

        # reinitialize dynamic variables
        self._initialize_state()
        self.forecast_model.reset(self.exogenous.rng("forecast:demand"))
        self._build_state_dict()

        # get flattened obs and wrap as tensor
        obs = self._get_state()
        obs_tensor = th.tensor(obs, dtype=th.float32, device=self._device)

        return obs_tensor, {
            'dict_state': self.state,
            'terminated': self.terminated,
            'truncated': self.truncated
        }

    def sanitize_action(self, a_norm):
        """
        Decode normalized action a_norm ∈ [−1,1]^d to physical,
        clip to [amin,amax], and log action‐clip penalties into self.pens_step.

        Returns:
            a_phys (np.ndarray): clipped physical action.
            total_penalty (float): sum of clipping penalties this step.
        """
        if hasattr(a_norm, 'detach'):
            a_norm = a_norm.detach().cpu().numpy()
        a_norm = np.asarray(a_norm, dtype=np.float32).reshape(-1)
        # affine map back to physical range
        a_pre = 0.5 * (a_norm + 1.0) * (self.amax - self.amin) + self.amin
        a_phys = a_pre.copy()
        total_penalty = 0.0

        # define segments and their φ penalties from config
        segments = [
            ('power',     0,            self.G,                 self.phi['power']),
            ('charge',    self.G,       self.G + self.N,         self.phi['charge']),
            ('discharge', self.G + self.N, self.G + 2*self.N,    self.phi['discharge']),
            ('shed',      self.G + 2*self.N, self.G + 3*self.N,  self.phi['shed']),
            ('theta',     self.G + 3*self.N, self.G + 3*self.N + (self.N-1), self.phi['theta_act']),
        ]

        for name, start, end, phi in segments:
            low_key  = f"Total penalty: {name} below lower"
            low_cnt  = f"Num {name} below lower"
            high_key = f"Total penalty: {name} above upper"
            high_cnt = f"Num {name} above upper"

            for i in range(start, end):
                if a_pre[i] < self.amin[i]:
                    diff = self.amin[i] - a_pre[i]
                    a_phys[i] = self.amin[i]
                    gated_diff = threshold_violation(diff, self.penalty_threshold)
                    if gated_diff > 0.0:
                        p = gated_diff * phi
                        total_penalty += p
                        self.pens_step[low_key] += p
                        self.pens_step[low_cnt] += 1

                elif a_pre[i] > self.amax[i]:
                    diff = a_pre[i] - self.amax[i]
                    a_phys[i] = self.amax[i]
                    gated_diff = threshold_violation(diff, self.penalty_threshold)
                    if gated_diff > 0.0:
                        p = gated_diff * phi
                        total_penalty += p
                        self.pens_step[high_key] += p
                        self.pens_step[high_cnt] += 1

        return a_phys, total_penalty

    def check_obs_bounds_cost(self, obs):
        """
        Build a clipped safety preview and log bound penalties into self.pens_step.

        The preview is diagnostic only; the environment returns the raw
        observation so its physical state remains visible and consistent.

        Returns:
            clipped (np.ndarray): clipped observation preview.
            total_penalty (float): sum of bound penalties this step.
        """
        low = getattr(self, "safety_observation_low", None)
        high = getattr(self, "safety_observation_high", None)
        if low is None:
            low = self.observation_space.low
        if high is None:
            high = self.observation_space.high
        clipped = obs.copy()
        total_penalty = 0.0

        # only these state categories incur φ‐penalties
        penalized = {
            'soc':      self.phi['soc'],
            'theta':    self.phi['theta_obs'],
            'flow_ratio': self.phi['flow_ratio'],
            'slack':    self.phi['slack']
        }

        for idx, x in enumerate(obs):
            _, path = self.mapping_obs[idx]
            cat = path[0] if path else None
            if cat not in penalized:
                continue

            log_category = "SOC" if cat == "soc" else cat

            lo, hi = low[idx], high[idx]
            phi = penalized[cat]

            low_key  = f"Total penalty: {log_category} below lower"
            low_cnt  = f"Num {log_category} below lower"
            high_key = f"Total penalty: {log_category} above upper"
            high_cnt = f"Num {log_category} above upper"

            if x < lo:
                diff = lo - x
                clipped[idx] = lo
                gated_diff = threshold_violation(diff, self.penalty_threshold)
                if gated_diff > 0.0:
                    p = gated_diff * phi
                    total_penalty += p
                    self.pens_step[low_key] += p
                    self.pens_step[low_cnt] += 1

            elif x > hi:
                diff = x - hi
                clipped[idx] = hi
                gated_diff = threshold_violation(diff, self.penalty_threshold)
                if gated_diff > 0.0:
                    p = gated_diff * phi
                    total_penalty += p
                    self.pens_step[high_key] += p
                    self.pens_step[high_cnt] += 1

        return clipped, total_penalty
    
    def step(self, a_norm):
        """
        Receive normalized action a_norm ∈ [−1,1]^(G+3N+(N−1)), decode, apply
        transition (seven steps), compute reward Πₜ and penalties Cₜ per §1.7.5–1.7.8.
        """

        # per‐step log
        self.pens_step = {k:0 for k in self.env_spec_log.keys()}

        # 1. Action decoding, clipping, penalty logging
        a_phys, C_action = self.sanitize_action(a_norm)  

        G, N = self.G, self.N
        # unpack: pg ∈ ℝᵍ, cn, pdn, ℓn, θ_{2..N} from a_phys
        pg    = a_phys[               :G]
        cn    = a_phys[         G     :G+N]
        pdn   = a_phys[     G+N         :G+2*N]
        ln    = a_phys[ G+2*N           :G+3*N]
        θ_vars = a_phys[G+3*N           :G+3*N+(N-1)]
        # reconstruct full bus‐angle vector θ with θ₁=0
        θ = np.zeros(N, dtype=np.float32)
        θ[1:] = θ_vars
        self.theta     = θ.copy()


        # 2. Battery SOC update: Eₙ,t₊₁ = γ Eₙ,t + η cₙ,t − (1/η) pdₙ,t :contentReference[oaicite:2]{index=2}:contentReference[oaicite:3]{index=3}
        self.E = (self.CarryOverRate * self.E
                  + self.ChargeEfficiency * cn
                  - (1.0 / self.ChargeEfficiency) * pdn)
        storage_boundary = np.clip(self.E, self.E_cap_min, self.E_cap_max)
        self.E = np.where(np.abs(self.E - storage_boundary) <= ENERGY_ROUNDOFF_ATOL, storage_boundary, self.E)

        # 3. Enforce ℓₙ,t ≤ demand (and ≤ dmax_global via sanitize_action)
        dem = np.asarray(
            self.exogenous.at(self.t - 1)["demand"], dtype=np.float32
        )
        ln  = np.minimum(ln, dem)

        # 4. Power-flow: fₗ = Bij (θᵢ−θⱼ) or 0 if ℓ∈Dₜ :contentReference[oaicite:4]{index=4}:contentReference[oaicite:5]{index=5}
        f = np.zeros(self.L, dtype=np.float32)
        for idx, (i, j) in enumerate(self.TransmissionLines):
            if (i, j) in self.DeEnergizedLines:
                f[idx] = 0.0
            else:
                Bij = self.LineSusceptance[(i, j)]
                f[idx] = Bij * (θ[self.bus_idx[i]] - θ[self.bus_idx[j]])
        
        self.last_flow = f.copy()

        # 5. Slack generation: sₙ,t = max{0, dₙ,t − ℓₙ,t − ∑_{g→n} p_g + cₙ − pdₙ
        #                                + inflows − outflows} :contentReference[oaicite:6]{index=6}:contentReference[oaicite:7]{index=7}
        net_flow = np.zeros(N, dtype=np.float32)
        for idx, (i, j) in enumerate(self.TransmissionLines):
            net_flow[self.bus_idx[i]] -= f[idx]
            net_flow[self.bus_idx[j]] += f[idx]
        gen_inj = self.gen_to_bus @ pg
        sn = np.maximum(
            0.0,
            dem - ln - gen_inj + cn - pdn + net_flow
        )
        self.slack = sn.copy()
        surplus = np.maximum(
            gen_inj + pdn + ln - dem - cn - net_flow,
            0.0,
        )
        self.unmet_demand = float(np.sum(ln))
        self.backup_generation = float(np.sum(sn))
        self.last_surplus_charge = float(self.surplus_charge * np.sum(surplus))

        # 6. Net injection & power‐balance penalty:
        #    Pₙ,t = ∑_{g→n} p_g + sₙ − dₙ + ℓₙ − cₙ + pdₙ
        P = gen_inj + sn - dem + ln - cn + pdn
        Δ = P - net_flow
        balance_violation = threshold_violation(
            np.abs(Δ), max(self.penalty_threshold, ENERGY_ROUNDOFF_ATOL)
        )
        C_balance = self.PhiBalance * np.sum(balance_violation)

        # Operating‐cost components (for reward Πₜ)
        gen_cost   = 0.0
        for j in range(self.PolynomialDegree):
            coeffs = np.array([self.GeneratorCost.get((g, j), 0.0)
                               for g in self.Generators], dtype=np.float32)
            gen_cost += np.sum(coeffs * pg**j)
        slack_cost = self.Kslack * np.sum(sn)
        shed_cost  = self.Kls    * np.sum(ln)

        # Reward Πₜ = −(gen_cost + slack_cost + shed_cost) :contentReference[oaicite:10]{index=10}:contentReference[oaicite:11]{index=11}
        reward = - (gen_cost + slack_cost + shed_cost + self.last_surplus_charge)

        # Update env-level reward now; the observation contribution to cost is
        # added after the next-period state has been built below.
        self.reward = reward
        self.reward_ep += self.reward

        if self.t >= self.T:
            self.pens_step['num_episodes']  += 1
            self.terminated = True
        else:
            self.t += 1

        # The returned observation is the next decision period.  Keeping the
        # forecast rebuild after this increment also makes the exact first
        # forecast entry line up with the next action's physical demand.
        self._build_state_dict()

        # Observation-bound clipping & penalty C_obs
        obs_arr = self._get_state()
        clipped_preview, C_obs = self.check_obs_bounds_cost(obs_arr)
        self.raw_observation = obs_arr.copy()
        self.clipped_observation_preview = clipped_preview.copy()
        # Bound violations remain visible to the policy and match the raw
        # physical state retained in self.state and the dynamic variables.
        obs = obs_arr

        self.cost = C_action + C_obs + C_balance
        self.cost_ep += self.cost

        self.pens_step['num_steps']         += 1
        self.pens_step['sum reward']        += self.reward
        self.pens_step['sum reward square'] += self.reward**2
        self.pens_step['sum cost']          += self.cost
        self.pens_step['sum cost square']   += self.cost**2

        # 11) aggregate into master log
        for k in self.env_spec_log.keys():
            self.env_spec_log[k] += self.pens_step[k]

        obs_tensor    = th.tensor(obs,    dtype=th.float32, device=self._device)
        reward_tensor = th.tensor(self.reward - self.cost, dtype=th.float32, device=self._device)
        done_tensor   = th.tensor(self.terminated,   dtype=th.bool,   device=self._device)
        trunc_tensor  = th.tensor(False,  dtype=th.bool,   device=self._device)

        info = {
            "raw_observation": self.raw_observation.copy(),
            "clipped_observation_preview": self.clipped_observation_preview.copy(),
            "unmet_demand": self.unmet_demand,
            "backup_generation": self.backup_generation,
            "surplus_charge": self.last_surplus_charge,
        }
        return obs_tensor, reward_tensor, done_tensor, trunc_tensor, info

    def render(self, mode='human'):
        """
        Print current step, normalized SOC, last flows, slack, and cumulative reward.
        """
        soc_pct = np.round(self.E / self.E_cap_max, 3)
        flows   = np.round(self.last_flow / self.p_lim_vec, 3)
        print(f"[t={self.t-1}/{self.T}] SOC={soc_pct.tolist()}, "
              f"flow_ratio={flows.tolist()}, reward={self.reward:.2f}") 

    def close(self):
        """
        No resources to clean up.
        """
        pass

    def set_seed(self, seed: int):
        """
        Set this environment's seed without changing process-wide RNG state.
        """
        if seed is None:
            return
        self._seed = int(seed)
        if hasattr(self, 'forecast_model'):
            self.forecast_model.reset(episode_rng(seed, "forecast:demand"))
        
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


    def load_config(self, path):
        cfg_full = json.load(open(path))
        self._config_document = cfg_full
        cfg = dict(cfg_full["env_init_cfgs"])
        # These are metadata resolved by the shared threshold helper, not
        # environment attributes passed to assign_env_config.
        cfg.pop("penalty_threshold", None)
        cfg.pop("benchmark", None)

        # parse lines as tuples
        cfg["TransmissionLines"] = [tuple(x) for x in cfg.get("TransmissionLines", [])]
        cfg["DeEnergizedLines"]  = [tuple(x) for x in cfg.get("DeEnergizedLines", [])]

        # 2) integer-keyed simple dicts
        for name in [
            "BusGeneratorLink",
            "GeneratorLowerLimit", "GeneratorUpperLimit", 
            "BatteryLowLimit", "BatteryUpLimit",
            "BatteryInitialCharge",
            "LowerBatteryChargeRate", "UpperBatteryChargeRate",
            "LowerBatteryDischargeRate", "UpperBatteryDischargeRate"
        ]:
            raw = cfg.get(name, {})
            cfg[name] = {int(k): v for k, v in raw.items()}

        # 3) tuple-keyed dicts
        def parse_tuple_dict(raw_d):
            out = {}
            for k, v in raw_d.items():
                i, j = k.strip("()").split(",")
                out[(int(i), int(j))] = v
            return out

        for name in [
            "LineSusceptance", "LinePowerFlowLimit",
            "LineUpperVoltageAngle", "LineLowerVoltageAngle",
            "GeneratorCost"
        ]:
            cfg[name] = parse_tuple_dict(cfg.get(name, {}))

        # 4) flatten PowerDemandAtBus
        raw_pd = cfg.get("PowerDemandAtBus", {})
        demand = {}
        for kb, inner in raw_pd.items():
            b = int(kb)
            for kt, val in inner.items():
                demand[(b, int(kt))] = float(val)
        cfg["PowerDemandAtBus"] = demand

        return cfg

def main():
    # 1) locate config.json
    base_dir  = Path(__file__).resolve().parent
    config_fp = base_dir / "config.json"
    if not config_fp.is_file():
        raise FileNotFoundError(f"Couldn’t find config.json at {config_fp}")

    # 2) instantiate environment
    env = BatteryOperationEnv(env_id='Battery-v0', config_file=config_fp, seed=42)

    # 3) reset returns (obs, info)
    obs, info = env.reset()
    print("Manual rollout start...")

    # 4) run for a few steps
    for i in range(24):
        # sample an action (NumPy array)
        raw_action = env.action_space.sample()
        # step returns obs, reward, done, truncated, info
        obs, reward, done, truncated, info = env.step(raw_action)

        print(
            f"Step {i+1} | obs.shape={obs.shape} | "
            f"reward={reward:.3f} | done={done} | truncated={truncated}"
        )

        if done:
            obs, info = env.reset()
            print("Episode reset")

if __name__ == "__main__":
    main()

