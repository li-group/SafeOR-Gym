"""Pure-Torch batched transitions for the grid-integrated storage environment."""

from __future__ import annotations

from typing import Any

import torch

from environments.batched_native import BatchedNativeEnv
from environments.penalties import ENERGY_ROUNDOFF_ATOL


class BatchedEnv(BatchedNativeEnv):
    """Vectorized battery, DC-flow, slack, and operating-cost dynamics."""

    family = "grid_storage"

    def _compile(self, native: Any) -> None:
        self.T = int(native.T)
        self._surplus_charge_rate = float(native.surplus_charge)
        self.time_periods = int(native.time_periods)
        self.DemandForecastHorizon = int(native.DemandForecastHorizon)
        self.k = self.DemandForecastHorizon
        self.Buses = tuple(native.Buses)
        self.Generators = tuple(native.Generators)
        self.TransmissionLines = tuple(native.TransmissionLines)
        self.DeEnergizedLines = tuple(native.DeEnergizedLines)
        self.N, self.G, self.L = (
            len(self.Buses),
            len(self.Generators),
            len(self.TransmissionLines),
        )
        self._bus_index = {bus: index for index, bus in enumerate(self.Buses)}
        self._demand_columns = [
            self.channel_names.index(f"demand.bus.{bus}") for bus in self.Buses
        ]
        self._demand_index = torch.as_tensor(
            self._demand_columns, device=self.device, dtype=torch.long
        )
        self._action_low = self.tensor(native.amin)
        self._action_high = self.tensor(native.amax)
        self._action_phi = self.tensor(
            [native.phi[name] for name in (
                ["power"] * self.G
                + ["charge"] * self.N
                + ["discharge"] * self.N
                + ["shed"] * self.N
                + ["theta_act"] * (self.N - 1)
            )]
        )
        self._gen_to_bus = self.tensor(native.gen_to_bus)
        self._gen_cost = self.tensor(
            [
                [
                    native.GeneratorCost.get((generator, degree), 0.0)
                    for generator in self.Generators
                ]
                for degree in range(int(native.PolynomialDegree))
            ]
        )
        self._energy_min = self.tensor(native.E_cap_min)
        self._energy_max = self.tensor(native.E_cap_max)
        self._charge_min = self.tensor(
            [native.LowerBatteryChargeRate[bus] for bus in self.Buses]
        )
        self._charge_max = self.tensor(
            [native.UpperBatteryChargeRate[bus] for bus in self.Buses]
        )
        self._discharge_min = self.tensor(
            [native.LowerBatteryDischargeRate[bus] for bus in self.Buses]
        )
        self._discharge_max = self.tensor(
            [native.UpperBatteryDischargeRate[bus] for bus in self.Buses]
        )
        self._power_min = self.tensor(
            [native.GeneratorLowerLimit[generator] for generator in self.Generators]
        )
        self._power_max = self.tensor(
            [native.GeneratorUpperLimit[generator] for generator in self.Generators]
        )
        self._line_limit = self.tensor(native.p_lim_vec)
        self._line_susceptance = self.tensor(
            [native.LineSusceptance[line] for line in self.TransmissionLines]
        )
        self._line_from = torch.as_tensor(
            [self._bus_index[line[0]] for line in self.TransmissionLines],
            device=self.device,
            dtype=torch.long,
        )
        self._line_to = torch.as_tensor(
            [self._bus_index[line[1]] for line in self.TransmissionLines],
            device=self.device,
            dtype=torch.long,
        )
        self._energized = self.tensor(
            [line not in self.DeEnergizedLines for line in self.TransmissionLines],
            dtype=torch.bool,
        )
        flow_to_bus = torch.zeros(
            (self.L, self.N), device=self.device, dtype=self.dtype
        )
        if self.L:
            line_rows = torch.arange(self.L, device=self.device)
            flow_to_bus[line_rows, self._line_from] = -1.0
            flow_to_bus[line_rows, self._line_to] = 1.0
        self._flow_to_bus = flow_to_bus
        self._theta_low = self.tensor(
            [native.LineLowerVoltageAngle[line] for line in self.TransmissionLines]
        )
        self._theta_high = self.tensor(
            [native.LineUpperVoltageAngle[line] for line in self.TransmissionLines]
        )
        self._generator_cost_degree = int(native.PolynomialDegree)
        self._charge_efficiency = float(native.ChargeEfficiency)
        self._carry_over_rate = float(native.CarryOverRate)
        self._phi_balance = float(native.PhiBalance)
        self._phi_soc = float(native.PhiSOC)
        self._phi_theta_obs = float(native.PhiTheta)
        self._phi_flow_ratio = float(native.PhiFlowRatio)
        self._phi_slack = float(native.PhiSlack)
        self._k_slack = float(native.Kslack)
        self._k_shed = float(native.Kls)
        self._smax = float(native.smax)

        self.register_state(
            energy=self.expand(native.E),
            theta=self.expand(native.theta),
            last_flow=self.expand(native.last_flow),
            slack=self.expand(native.slack),
        )

    @staticmethod
    def _native_flow_ratio(flow: torch.Tensor) -> torch.Tensor:
        # Preserve exact native parity until the native bug is approved for a
        # coordinated fix: Python NFKC-normalizes native locals `fℓ` and `fl`
        # to the same identifier, so the actual-flow assignment overwrites
        # the line limit. Native therefore reports flow/flow (1 if nonzero,
        # otherwise 0), not physical flow/limit.
        return torch.where(flow != 0.0, torch.ones_like(flow), torch.zeros_like(flow))

    def _transition(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        physical_pre = (
            0.5 * (action + 1.0) * (self._action_high - self._action_low)
            + self._action_low
        )
        physical = torch.minimum(
            torch.maximum(physical_pre, self._action_low), self._action_high
        )
        action_violation = torch.maximum(
            self._action_low - physical_pre, physical_pre - self._action_high
        ).clamp_min(0)
        action_cost = (
            self.threshold(action_violation) * self._action_phi
        ).sum(dim=1)

        pg = physical[:, : self.G]
        charge = physical[:, self.G : self.G + self.N]
        discharge = physical[:, self.G + self.N : self.G + 2 * self.N]
        shed = physical[:, self.G + 2 * self.N : self.G + 3 * self.N]
        theta_tail = physical[:, self.G + 3 * self.N :]
        angles = torch.cat(
            (
                torch.zeros((self.num_envs, 1), device=self.device, dtype=self.dtype),
                theta_tail,
            ),
            dim=1,
        )
        next_energy = (
            self._carry_over_rate * self.energy
            + self._charge_efficiency * charge
            - (1.0 / self._charge_efficiency) * discharge
        )
        storage_boundary = next_energy.clamp(min=self._energy_min, max=self._energy_max)
        next_energy = torch.where(
            (next_energy - storage_boundary).abs() <= ENERGY_ROUNDOFF_ATOL, storage_boundary, next_energy
        )

        demand = self.current_external().index_select(
            1, self._demand_index
        )
        served_shed = torch.minimum(shed, demand)
        line_angle = angles[:, self._line_from] - angles[:, self._line_to]
        flow = line_angle * self._line_susceptance
        flow = torch.where(self._energized, flow, torch.zeros_like(flow))
        net_flow = torch.matmul(flow, self._flow_to_bus)
        gen_injection = torch.matmul(pg, self._gen_to_bus.T)
        next_slack = (
            demand - served_shed - gen_injection + charge - discharge + net_flow
        ).clamp_min(0)
        surplus = (
            gen_injection + discharge + served_shed - demand - charge - net_flow
        ).clamp_min(0)
        surplus_charge = self._surplus_charge_rate * surplus.sum(dim=1)
        injection = (
            gen_injection + next_slack - demand + served_shed - charge + discharge
        )
        imbalance = (injection - net_flow).abs()
        balance_violation = self.threshold(torch.where(imbalance > ENERGY_ROUNDOFF_ATOL, imbalance, 0.0))
        balance_cost = self._phi_balance * balance_violation.sum(dim=1)

        gen_cost = torch.zeros(self.num_envs, device=self.device, dtype=self.dtype)
        for degree in range(self._generator_cost_degree):
            gen_cost += (
                self._gen_cost[degree] * pg.pow(degree)
            ).sum(dim=1)
        reward = -(
            gen_cost
            + self._k_slack * next_slack.sum(dim=1)
            + self._k_shed * served_shed.sum(dim=1)
            + surplus_charge
        )

        soc = next_energy / self._energy_max
        theta_norm = (
            2.0 * (angles[:, self._line_from] - angles[:, self._line_to])
            - (self._theta_high + self._theta_low)
        ) / (self._theta_high - self._theta_low)
        flow_ratio = self._native_flow_ratio(flow)
        observation_cost = (
            self.threshold((-soc).clamp_min(0))
            + self.threshold((soc - 1.0).clamp_min(0))
        ).mul(self._phi_soc).sum(dim=1)
        observation_cost += (
            self.threshold((-1.0 - theta_norm).clamp_min(0))
            + self.threshold((theta_norm - 1.0).clamp_min(0))
        ).mul(self._phi_theta_obs).sum(dim=1)
        observation_cost += (
            self.threshold((-1.0 - flow_ratio).clamp_min(0))
            + self.threshold((flow_ratio - 1.0).clamp_min(0))
        ).mul(self._phi_flow_ratio).sum(dim=1)
        observation_cost += (
            self.threshold((next_slack - self._smax).clamp_min(0))
            * self._phi_slack
        ).sum(dim=1)

        self.energy = next_energy
        self.theta = angles
        self.last_flow = flow
        self.slack = next_slack
        self._record_operating_metrics(
            unmet_demand=served_shed.sum(dim=1),
            surplus_charge=surplus_charge,
            backup_generation=next_slack.sum(dim=1),
        )
        return reward, action_cost + balance_cost + observation_cost

    def observe(self) -> torch.Tensor:
        windows = self.window().index_select(
            2, self._demand_index
        )
        soc = self.energy / self._energy_max
        theta_norm = (
            2.0 * (self.theta[:, self._line_from] - self.theta[:, self._line_to])
            - (self._theta_high + self._theta_low)
        ) / (self._theta_high - self._theta_low)
        flow_ratio = self._native_flow_ratio(self.last_flow)
        # The native environment keeps its normalized time at one after the
        # terminal transition; the base clock is instead the zero-based value
        # T.  Clamp only this public feature, not the batch clock itself.
        tau = self.time.clamp(max=self.T - 1).to(self.dtype) / max(self.T - 1, 1)
        if self.L:
            theta_feature = theta_norm
            flow_ratio_feature = flow_ratio
            flow_feature = self.last_flow
        else:
            # The native flattening helper retains one placeholder for each
            # empty line-valued dictionary (theta, ratio, and flow).
            empty_line = torch.zeros(
                (self.num_envs, 1), device=self.device, dtype=self.dtype
            )
            theta_feature = empty_line
            flow_ratio_feature = empty_line
            flow_feature = empty_line
        return torch.cat(
            (
                soc,
                theta_feature,
                flow_ratio_feature,
                flow_feature,
                self.slack,
                windows.transpose(1, 2).reshape(self.num_envs, self.N * self.k),
                tau[:, None],
            ),
            dim=1,
        )

    def policy_view(self, index: int = 0):
        """Return a CPU-only optimizer view of one lane's current native state."""
        view = self._base_policy_view(index)
        # Keep public forecasts and static network data, but do not expose the
        # prototype's complete realized demand series or its source config.
        for name in (
            "actual_truth",
            "PowerDemandAtBus",
            "demand",
            "exogenous",
            "forecast_model",
            "config_file",
            "env_config",
            "config_data",
            "_config_document",
            "max_demand",
        ):
            vars(view).pop(name, None)
        time_index = int(self.time[index].item())
        native_time = min(time_index + 1, self.T)
        windows = self.window()[index].detach().cpu().numpy()
        demand_windows = windows[:, self._demand_columns]
        energy = self.energy[index].detach().cpu().numpy()
        theta = self.theta[index].detach().cpu().numpy()
        last_flow = self.last_flow[index].detach().cpu().numpy()
        slack = self.slack[index].detach().cpu().numpy()
        line_from = self._line_from.detach().cpu().numpy()
        line_to = self._line_to.detach().cpu().numpy()
        theta_low = self._theta_low.detach().cpu().numpy()
        theta_high = self._theta_high.detach().cpu().numpy()
        theta_norm = (
            2.0 * (theta[line_from] - theta[line_to]) - (theta_high + theta_low)
        ) / (theta_high - theta_low)
        flow_ratio = (
            self._native_flow_ratio(self.last_flow[index]).detach().cpu().numpy()
        )
        energy_max = self._energy_max.detach().cpu().numpy()
        view.t = native_time
        view.E = energy.copy()
        view.theta = theta.copy()
        view.last_flow = last_flow.copy()
        view.slack = slack.copy()
        view.demand_forecast = demand_windows.T.copy()
        view.state = {
            "soc": {
                bus: float(energy[bus_index] / energy_max[bus_index])
                for bus_index, bus in enumerate(self.Buses)
            },
            "theta": {
                line: float(theta_norm[line_index])
                for line_index, line in enumerate(self.TransmissionLines)
            },
            "flow_ratio": {
                line: float(flow_ratio[line_index])
                for line_index, line in enumerate(self.TransmissionLines)
            },
            "flow": {
                line: float(last_flow[line_index])
                for line_index, line in enumerate(self.TransmissionLines)
            },
            "slack": {
                bus: float(slack[bus_index])
                for bus_index, bus in enumerate(self.Buses)
            },
            "demand_window": {
                bus: demand_windows[:, bus_index].astype(float).tolist()
                for bus_index, bus in enumerate(self.Buses)
            },
            "tau": float((native_time - 1) / max(self.T - 1, 1)),
        }
        view.raw_observation = self.observe()[index].detach().cpu().numpy().copy()
        view.reward = float(self._last_reward[index].item())
        view.cost = float(self._last_cost[index].item())
        view.terminated = time_index >= self.T
        view.truncated = False
        return view
