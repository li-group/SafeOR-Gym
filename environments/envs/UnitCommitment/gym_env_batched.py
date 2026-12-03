"""Pure-Torch batched transitions for UC-v0 and UC-v1."""

from __future__ import annotations

from typing import Any

import torch

from environments.batched_native import BatchedNativeEnv


class BatchedEnv(BatchedNativeEnv):
    """Batched unit commitment with per-generator Torch repair kernels."""

    family = "unit_commitment"

    def _compile(self, native: Any) -> None:
        self.T = int(native.T)
        self._surplus_charge_rate = float(native.surplus_charge)
        self.env_id = str(native.env_id)
        self.G = int(native.num_gen)
        self.N = int(native.num_bus)
        self.L = int(native.num_line)
        self.forecast_length = int(native.forecast_length)
        self.scale_action = bool(native.scale_action)
        self._has_price_profile = bool(native._has_production_price_profile)
        self._generator_ids = tuple(native.generators)
        self._bus_ids = tuple(native.buses)
        self._line_ids = tuple(native.lines)

        self._ut_values = tuple(int(value) for value in native.UT)
        self._dt_values = tuple(int(value) for value in native.DT)
        if any(value < 0 for value in self._ut_values + self._dt_values):
            raise ValueError("UC minimum up/down times must be non-negative")
        self._u_lengths = tuple(
            max(self._ut_values[g], self._dt_values[g]) + 1
            for g in range(self.G)
        )
        self._max_u_length = max(self._u_lengths)
        # Native UC accepts zero-duration generators. Retain one padded state
        # slot so registered history shapes remain fixed across transitions;
        # the per-generator slices below still expose/use zero history terms.
        self._max_ut = max(1, max(self._ut_values))
        self._max_dt = max(1, max(self._dt_values))

        self._p_min = self.tensor(native.P_min)
        self._p_max = self.tensor(native.P_max)
        self._cost_a = self.tensor(native.a)
        self._cost_b = self.tensor(native.b)
        self._cost_c = self.tensor(native.c)
        self._ru = self.tensor(native.RU)
        self._rd = self.tensor(native.RD)
        self._su = self.tensor(native.SU)
        self._sd = self.tensor(native.SD)
        self._ut = self.tensor(native.UT)
        self._dt = self.tensor(native.DT)
        self._hot_cost = self.tensor(native.hot_cost)
        self._shutdown_cost = self.tensor(native.C_SD)
        self._reserve_requirement = float(native.R)
        self._load_shed_cost = float(native.C_LS)
        self._reserve_cost = float(native.C_RP)
        self._factor_ut = float(native.penalty_factor_UT)
        self._factor_dt = float(native.penalty_factor_DT)
        self._factor_ramp_up = float(native.penalty_factor_RampUp)
        self._factor_ramp_down = float(native.penalty_factor_RampDown)
        self._factor_flow_min = float(native.penalty_factor_fmin)
        self._factor_flow_max = float(native.penalty_factor_fmax)

        initial_u_history = torch.zeros(
            (self.G, self._max_u_length), device=self.device, dtype=self.dtype
        )
        initial_v_history = torch.zeros(
            (self.G, self._max_ut), device=self.device, dtype=self.dtype
        )
        initial_w_history = torch.zeros(
            (self.G, self._max_dt), device=self.device, dtype=self.dtype
        )
        for generator in self._generator_ids:
            initial_u_history[generator, : self._u_lengths[generator]] = self.tensor(
                native.u_seq[generator]
            )
            initial_v_history[generator, : self._ut_values[generator]] = self.tensor(
                native.v_seq[generator]
            )
            initial_w_history[generator, : self._dt_values[generator]] = self.tensor(
                native.w_seq[generator]
            )

        gen_by_bus = torch.zeros(
            (self.N, self.G), device=self.device, dtype=self.dtype
        )
        for bus in self._bus_ids:
            for generator in native.bus_gen[bus]:
                gen_by_bus[bus, generator] = 1.0
        self._gen_by_bus = gen_by_bus

        self._line_from = torch.as_tensor(
            [native.line_bus[line][0] for line in self._line_ids],
            device=self.device,
            dtype=torch.long,
        )
        self._line_to = torch.as_tensor(
            [native.line_bus[line][1] for line in self._line_ids],
            device=self.device,
            dtype=torch.long,
        )
        self._line_susceptance = self.tensor(native.B)
        self._flow_min = self.tensor(native.F_min)
        self._flow_max = self.tensor(native.F_max)
        flow_to_bus = torch.zeros(
            (self.N, self.L), device=self.device, dtype=self.dtype
        )
        if self.L:
            line_rows = torch.arange(self.L, device=self.device)
            flow_to_bus[self._line_from, line_rows] = -1.0
            flow_to_bus[self._line_to, line_rows] = 1.0
        self._flow_to_bus = flow_to_bus

        self._angle_min = self.tensor(native.Pi_min)
        self._angle_max = self.tensor(native.Pi_max)
        # UC-v1 actions omit the fixed reference bus (bus zero).
        self._action_angle_min = self._angle_min[1:]
        self._action_angle_max = self._angle_max[1:]

        self._demand_columns = tuple(
            self.channel_names.index(
                "demand" if self.N == 1 else f"demand[{bus}]"
            )
            for bus in range(self.N)
        )
        self._demand_index = torch.as_tensor(
            self._demand_columns, device=self.device, dtype=torch.long
        )
        self._price_column = (
            self.channel_names.index("production_price")
            if self._has_price_profile
            else None
        )

        initial_u = self.tensor(native.u)
        initial_u_prev = self.tensor(native.u_prev)
        initial_v = self.tensor(native.v)
        initial_w = self.tensor(native.w)
        initial_p = self.tensor(native.p)
        initial_p_prev = self.tensor(native.p_prev)
        initial_pi = self.tensor(native.pi)
        self.register_state(
            commitment=self.expand(initial_u),
            previous_commitment=self.expand(initial_u_prev),
            startup=self.expand(initial_v),
            shutdown=self.expand(initial_w),
            dispatch=self.expand(initial_p),
            previous_dispatch=self.expand(initial_p_prev),
            angle=self.expand(initial_pi),
            u_history=self.expand(initial_u_history),
            startup_history=self.expand(initial_v_history),
            shutdown_history=self.expand(initial_w_history),
        )

    def _decode_action(self, action: torch.Tensor):
        raw_commitment = action[:, : self.G]
        power_action = action[:, self.G : 2 * self.G]
        if self.env_id == "UC-v1":
            angle_action = action[:, 2 * self.G :]
        else:
            angle_action = action[:, :0]

        if self.scale_action:
            normalized_commitment = raw_commitment.clamp(-1.0, 1.0)
            requested_commitment = (normalized_commitment >= 0.0).to(self.dtype)
            normalized_power = power_action.clamp(-1.0, 1.0)
            requested_power = (
                (normalized_power + 1.0) * 0.5 * (self._p_max - self._p_min)
                + self._p_min
            )
            if self.env_id == "UC-v1":
                normalized_angle = angle_action.clamp(-1.0, 1.0)
                angle_tail = (
                    (normalized_angle + 1.0)
                    * 0.5
                    * (self._action_angle_max - self._action_angle_min)
                    + self._action_angle_min
                )
                angle = torch.cat(
                    (
                        torch.zeros(
                            (self.num_envs, 1), device=self.device, dtype=self.dtype
                        ),
                        angle_tail,
                    ),
                    dim=1,
                )
            else:
                angle = torch.zeros(
                    (self.num_envs, 1), device=self.device, dtype=self.dtype
                )
        else:
            requested_commitment = (
                raw_commitment.clamp(0.0, 1.0) >= 0.5
            ).to(self.dtype)
            requested_power = power_action
            if self.env_id == "UC-v1":
                angle = torch.cat(
                    (
                        torch.zeros(
                            (self.num_envs, 1), device=self.device, dtype=self.dtype
                        ),
                        angle_action,
                    ),
                    dim=1,
                )
            else:
                angle = torch.zeros(
                    (self.num_envs, 1), device=self.device, dtype=self.dtype
                )
        return requested_commitment, requested_power, angle

    def _transition(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        requested_u, requested_power, requested_angle = self._decode_action(action)
        current_u = self.commitment
        current_p = self.dispatch
        active = (self.time < self.T)[:, None]
        requested_u = torch.where(active, requested_u, current_u)
        requested_power = torch.where(active, requested_power, current_p)
        requested_angle = torch.where(active, requested_angle, self.angle)
        clipped_raw_power = torch.minimum(
            torch.maximum(requested_power, self._p_min), self._p_max
        )
        raw_p = requested_u * clipped_raw_power
        raw_v = (requested_u - current_u).clamp_min(0.0)
        raw_w = (current_u - requested_u).clamp_min(0.0)

        recent_startups = []
        recent_shutdowns = []
        for generator in self._generator_ids:
            recent_startups.append(
                self.startup_history[:, generator, : max(0, self._ut_values[generator] - 1)]
                .sum(dim=1)
            )
            recent_shutdowns.append(
                self.shutdown_history[:, generator, : max(0, self._dt_values[generator] - 1)]
                .sum(dim=1)
            )
        recent_startups = torch.stack(recent_startups, dim=1)
        recent_shutdowns = torch.stack(recent_shutdowns, dim=1)

        ut_magnitude = (
            raw_v + recent_startups - requested_u
        ).clamp_min(0.0)
        dt_magnitude = (
            raw_w + recent_shutdowns - (1.0 - requested_u)
        ).clamp_min(0.0)
        ramp_up_magnitude = (
            raw_p
            - current_p
            - (self._ru * current_u + self._su * raw_v)
        ).clamp_min(0.0)
        ramp_down_magnitude = (
            current_p
            - raw_p
            - (self._rd * requested_u + self._sd * raw_w)
        ).clamp_min(0.0)
        flow = self._line_susceptance * (
            requested_angle[:, self._line_from]
            - requested_angle[:, self._line_to]
        )
        flow_min_magnitude = (self._flow_min - flow).clamp_min(0.0)
        flow_max_magnitude = (flow - self._flow_max).clamp_min(0.0)
        cost = self._factor_ut * self.threshold(ut_magnitude).sum(dim=1)
        cost += self._factor_dt * self.threshold(dt_magnitude).sum(dim=1)
        cost += self._factor_ramp_up * self.threshold(ramp_up_magnitude).sum(dim=1)
        cost += self._factor_ramp_down * self.threshold(ramp_down_magnitude).sum(dim=1)
        cost += self._factor_flow_min * self.threshold(flow_min_magnitude).sum(dim=1)
        cost += self._factor_flow_max * self.threshold(flow_max_magnitude).sum(dim=1)

        repaired_u_columns = []
        repaired_v_columns = []
        repaired_w_columns = []
        repaired_p_columns = []
        for generator in self._generator_ids:
            requested = requested_u[:, generator]
            alternate = 1.0 - requested
            current = current_u[:, generator]
            p_current = current_p[:, generator]
            p_request = requested_power[:, generator]
            v_recent = recent_startups[:, generator]
            w_recent = recent_shutdowns[:, generator]
            p_min = self._p_min[generator]
            p_max = self._p_max[generator]
            v_requested = (requested - current).clamp_min(0.0)
            w_requested = (current - requested).clamp_min(0.0)
            v_alternate = (alternate - current).clamp_min(0.0)
            w_alternate = (current - alternate).clamp_min(0.0)

            requested_min_time_ok = (v_requested + v_recent <= requested) & (
                w_requested + w_recent <= 1.0 - requested
            )
            alternate_min_time_ok = (v_alternate + v_recent <= alternate) & (
                w_alternate + w_recent <= 1.0 - alternate
            )

            requested_lower = torch.maximum(
                p_min, p_current - self._rd[generator] * requested - self._sd[generator] * w_requested
            )
            requested_upper = torch.minimum(
                p_max, p_current + self._ru[generator] * current + self._su[generator] * v_requested
            )
            requested_on_ok = requested_lower <= requested_upper + 1e-9
            requested_on_dispatch = torch.minimum(
                torch.maximum(p_request, requested_lower), requested_upper
            )
            requested_on_dispatch = torch.where(
                requested_lower > requested_upper,
                0.5 * (requested_lower + requested_upper),
                requested_on_dispatch,
            )
            requested_off_ok = (
                (-p_current <= self._ru[generator] * current + self._su[generator] * v_requested + 1e-9)
                & (p_current <= self._rd[generator] * requested + self._sd[generator] * w_requested + 1e-9)
            )
            requested_ok = requested_min_time_ok & torch.where(
                requested == 1.0, requested_on_ok, requested_off_ok
            )

            alternate_lower = torch.maximum(
                p_min, p_current - self._rd[generator] * alternate - self._sd[generator] * w_alternate
            )
            alternate_upper = torch.minimum(
                p_max, p_current + self._ru[generator] * current + self._su[generator] * v_alternate
            )
            alternate_on_ok = alternate_lower <= alternate_upper + 1e-9
            alternate_on_dispatch = torch.minimum(
                torch.maximum(p_request, alternate_lower), alternate_upper
            )
            alternate_on_dispatch = torch.where(
                alternate_lower > alternate_upper,
                0.5 * (alternate_lower + alternate_upper),
                alternate_on_dispatch,
            )
            alternate_off_ok = (
                (-p_current <= self._ru[generator] * current + self._su[generator] * v_alternate + 1e-9)
                & (p_current <= self._rd[generator] * alternate + self._sd[generator] * w_alternate + 1e-9)
            )
            alternate_ok = alternate_min_time_ok & torch.where(
                alternate == 1.0, alternate_on_ok, alternate_off_ok
            )
            torch._assert_async(
                ((requested_ok | alternate_ok) | ~self._active_mask).all(),
                f"UC action repair is infeasible for generator {generator}",
            )
            keep_requested = requested_ok
            repaired_u = torch.where(keep_requested, requested, alternate)
            repaired_v = torch.where(keep_requested, v_requested, v_alternate)
            repaired_w = torch.where(keep_requested, w_requested, w_alternate)
            requested_dispatch = torch.where(
                requested == 1.0, requested_on_dispatch, torch.zeros_like(p_request)
            )
            alternate_dispatch = torch.where(
                alternate == 1.0, alternate_on_dispatch, torch.zeros_like(p_request)
            )
            repaired_p = torch.where(
                keep_requested, requested_dispatch, alternate_dispatch
            )
            repaired_u_columns.append(repaired_u)
            repaired_v_columns.append(repaired_v)
            repaired_w_columns.append(repaired_w)
            repaired_p_columns.append(repaired_p)

        repaired_u = torch.stack(repaired_u_columns, dim=1)
        repaired_v = torch.stack(repaired_v_columns, dim=1)
        repaired_w = torch.stack(repaired_w_columns, dim=1)
        repaired_p = torch.stack(repaired_p_columns, dim=1)
        repaired_flow = torch.minimum(
            torch.maximum(flow, self._flow_min), self._flow_max
        )

        demand = self.current_external().index_select(
            1, self._demand_index
        )
        injection = repaired_p @ self._gen_by_bus.T
        net_flow = repaired_flow @ self._flow_to_bus.T
        underflow = (demand - injection - net_flow).clamp_min(0.0)
        overflow = (injection + net_flow - demand).clamp_min(0.0)
        surplus_charge = self._surplus_charge_rate * overflow.sum(dim=1)
        reserve = torch.minimum(
            self._p_max * repaired_u - repaired_p,
            self._ru * current_u + self._su * repaired_v + current_p - repaired_p,
        ).clamp_min(0.0)
        reserve_shortfall = (
            self._reserve_requirement - reserve.sum(dim=1)
        ).clamp_min(0.0)
        production_cost = (
            self._cost_a * repaired_p.square()
            + self._cost_b * repaired_p
            + self._cost_c
        ).sum(dim=1)
        if self._has_price_profile:
            price = self.current_external()[:, self._price_column]
            production_cost = production_cost * price
        reward = -production_cost
        reward -= (self._hot_cost * repaired_v).sum(dim=1)
        reward -= (self._shutdown_cost * repaired_w).sum(dim=1)
        reward -= self._load_shed_cost * self.threshold(underflow).sum(dim=1)
        reward -= self._reserve_cost * self.threshold(reserve_shortfall)
        reward -= surplus_charge

        old_u = current_u
        old_p = current_p
        next_u_history = torch.cat(
            (repaired_u[:, :, None], self.u_history[:, :, :-1]), dim=2
        )
        next_v_history = torch.cat(
            (repaired_v[:, :, None], self.startup_history[:, :, :-1]), dim=2
        )
        next_w_history = torch.cat(
            (repaired_w[:, :, None], self.shutdown_history[:, :, :-1]), dim=2
        )
        self.previous_commitment = old_u
        self.commitment = repaired_u
        self.startup = repaired_v
        self.shutdown = repaired_w
        self.previous_dispatch = old_p
        self.dispatch = repaired_p
        self.angle = requested_angle
        self.u_history = next_u_history
        self.startup_history = next_v_history
        self.shutdown_history = next_w_history
        self._record_operating_metrics(
            unmet_demand=underflow.sum(dim=1),
            surplus_charge=surplus_charge,
        )
        return reward, cost

    def observe(self) -> torch.Tensor:
        history = torch.cat(
            [self.u_history[:, generator, : self._u_lengths[generator]] for generator in self._generator_ids],
            dim=1,
        )
        windows = self.window()
        demand = windows.index_select(
            2, self._demand_index
        )
        pieces = [history, demand.reshape(self.num_envs, -1)]
        if self._has_price_profile:
            pieces.append(
                windows[:, :, self._price_column].reshape(self.num_envs, -1)
            )
        pieces.append(self.dispatch)
        if self.env_id == "UC-v1":
            pieces.append(self.angle)
        return torch.cat(pieces, dim=1)

    def policy_view(self, index: int = 0):
        """Export one native-shaped optimizer view; host copies are explicit."""
        view = self._base_policy_view(index)
        # Only the current public demand/price windows are policy-visible.
        # Strip full episode series, forecast-model copies, and raw config
        # containers before populating the live state below.
        for name in (
            "actual_truth",
            "deterministic_demand",
            "production_price_profile",
            "_configured_production_price_profile",
            "exogenous",
            "forecast_model",
            "price_forecast_model",
            "env_config",
            "config_file",
            "config_data",
            "_config_document",
        ):
            vars(view).pop(name, None)
        time_index = int(self.time[index].item())
        windows = self.window()[index].detach().cpu().numpy().copy()
        demand_forecast = windows[:, self._demand_columns].copy()
        u_history = self.u_history[index].detach().cpu().numpy().copy()
        v_history = self.startup_history[index].detach().cpu().numpy().copy()
        w_history = self.shutdown_history[index].detach().cpu().numpy().copy()
        view.t = time_index
        view.u = self.commitment[index].detach().cpu().numpy().copy()
        view.u_prev = self.previous_commitment[index].detach().cpu().numpy().copy()
        view.v = self.startup[index].detach().cpu().numpy().copy()
        view.w = self.shutdown[index].detach().cpu().numpy().copy()
        view.p = self.dispatch[index].detach().cpu().numpy().copy()
        view.p_prev = self.previous_dispatch[index].detach().cpu().numpy().copy()
        view.pi = self.angle[index].detach().cpu().numpy().copy()
        view.u_seq = {
            generator: u_history[generator, : self._u_lengths[generator]].copy()
            for generator in self._generator_ids
        }
        view.v_seq = {
            generator: v_history[generator, : self._ut_values[generator]].copy()
            for generator in self._generator_ids
        }
        view.w_seq = {
            generator: w_history[generator, : self._dt_values[generator]].copy()
            for generator in self._generator_ids
        }
        view.D_forecast = demand_forecast
        if self._has_price_profile:
            view.production_price_forecast = windows[:, self._price_column].copy()
        view.state = {
            "u_seq": view.u_seq,
            "D_forecast": view.D_forecast,
            "p": view.p,
        }
        if self._has_price_profile:
            view.state["production_price_forecast"] = view.production_price_forecast
        if self.env_id == "UC-v1":
            view.state["pi"] = view.pi
        view.raw_observation = self.observe()[index].detach().cpu().numpy().copy()
        view.reward = float(self._last_reward[index].item())
        view.cost = float(self._last_cost[index].item())
        view.terminated = time_index >= self.T
        view.truncated = False
        return view
