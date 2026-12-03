"""Pure-Torch batched kernel for the native multiperiod blending problem."""
from __future__ import annotations

from typing import Any

import torch

from environments.batched_native import BatchedNativeEnv


class BatchedEnv(BatchedNativeEnv):
    """Batched blending world with native route ordering and action repairs."""

    family = "blending"

    def _compile(self, native: Any) -> None:
        self._benchmark_mode = bool(native._benchmark_mode)
        self.sources = tuple(native.sources)
        self.blenders = tuple(native.blenders)
        self.demands = tuple(native.demands)
        self.properties = tuple(native.properties)
        self.source_count = len(self.sources)
        self.blender_count = len(self.blenders)
        self.demand_count = len(self.demands)
        self.property_count = len(self.properties)
        self.window_len = int(native.window_len)
        self.MAXFLOW = float(native.MAXFLOW)
        self.alpha = float(native.alpha)
        self.beta = float(native.beta)
        self.surplus_charge = float(native.surplus_charge)
        self.M = float(native.M)
        self.Q = float(native.Q)
        self.B = float(native.B)
        self.L0_pen = float(native.L0_pen)
        self.eps = float(native.eps)
        self.illegal_act_handling = str(native.illegal_act_handling)
        self.mapping_act = tuple(
            (int(index), tuple(str(part) for part in path))
            for index, path in native.mapping_act
        )
        self.mapping_obs = tuple(
            (int(index), tuple(str(part) for part in path))
            for index, path in native.mapping_obs
        )

        channel_to_index = {name: index for index, name in enumerate(self.channel_names)}
        self._source_channel_indices_cpu = tuple(
            channel_to_index[f"source.{source}"] for source in self.sources
        )
        self._demand_channel_indices_cpu = tuple(
            channel_to_index[f"demand.{demand}"] for demand in self.demands
        )
        self._source_channel_indices = torch.tensor(
            self._source_channel_indices_cpu,
            device=self.device,
            dtype=torch.long,
        )
        self._demand_channel_indices = torch.tensor(
            self._demand_channel_indices_cpu,
            device=self.device,
            dtype=torch.long,
        )

        source_pos = {name: index for index, name in enumerate(self.sources)}
        blender_pos = {name: index for index, name in enumerate(self.blenders)}
        demand_pos = {name: index for index, name in enumerate(self.demands)}
        self._source_action_indices = torch.full(
            (self.source_count, self.blender_count), -1, device=self.device, dtype=torch.long
        )
        self._blend_action_indices = torch.full(
            (self.blender_count, self.blender_count), -1, device=self.device, dtype=torch.long
        )
        self._demand_action_indices = torch.full(
            (self.blender_count, self.demand_count), -1, device=self.device, dtype=torch.long
        )
        self._tau_action_indices = torch.full(
            (self.source_count,), -1, device=self.device, dtype=torch.long
        )
        self._delta_action_indices = torch.full(
            (self.demand_count,), -1, device=self.device, dtype=torch.long
        )
        self._action_limit_channel_indices = [-1] * len(self.mapping_act)
        for index, path in self.mapping_act:
            if path[0] == "source_blend":
                self._source_action_indices[source_pos[path[1]], blender_pos[path[2]]] = index
            elif path[0] == "blend_blend":
                self._blend_action_indices[blender_pos[path[1]], blender_pos[path[2]]] = index
            elif path[0] == "blend_demand":
                self._demand_action_indices[blender_pos[path[1]], demand_pos[path[2]]] = index
            elif path[0] == "tau":
                self._tau_action_indices[source_pos[path[1]]] = index
                self._action_limit_channel_indices[index] = channel_to_index[
                    f"source.{path[1]}"
                ]
            elif path[0] == "delta":
                self._delta_action_indices[demand_pos[path[1]]] = index
                self._action_limit_channel_indices[index] = channel_to_index[
                    f"demand.{path[1]}"
                ]

        self._source_lower = self.tensor(
            [native.s_inv_lb[name] for name in self.sources], dtype=torch.float32
        )
        self._source_upper = self.tensor(
            [native.s_inv_ub[name] for name in self.sources], dtype=torch.float32
        )
        self._blender_lower = self.tensor(
            [native.b_inv_lb[name] for name in self.blenders], dtype=torch.float32
        )
        self._blender_upper = self.tensor(
            [native.b_inv_ub[name] for name in self.blenders], dtype=torch.float32
        )
        self._demand_lower = self.tensor(
            [native.d_inv_lb[name] for name in self.demands], dtype=torch.float32
        )
        self._demand_upper = self.tensor(
            [native.d_inv_ub[name] for name in self.demands], dtype=torch.float32
        )
        self._source_quality = self.tensor(
            [[native.sigma[source][prop] for prop in self.properties] for source in self.sources],
            dtype=torch.float32,
        ).reshape(self.source_count, self.property_count)
        self._quality_lower = self.tensor(
            [[native.sigma_lb[demand][prop] for prop in self.properties] for demand in self.demands],
            dtype=torch.float32,
        ).reshape(self.demand_count, self.property_count)
        self._quality_upper = self.tensor(
            [[native.sigma_ub[demand][prop] for prop in self.properties] for demand in self.demands],
            dtype=torch.float32,
        ).reshape(self.demand_count, self.property_count)
        self._buy_price = self.tensor(
            [native.betaT_s[source] for source in self.sources], dtype=torch.float32
        )
        self._sale_price = self.tensor(
            [native.betaT_d[demand] for demand in self.demands], dtype=torch.float32
        )

        self.register_state(
            source_inventory=self.expand(
                [native.state["sources"][source] for source in self.sources],
                dtype=torch.float32,
            ),
            blender_inventory=self.expand(
                [native.state["blenders"][blender] for blender in self.blenders],
                dtype=torch.float32,
            ),
            demand_inventory=self.expand(
                [native.state["demands"][demand] for demand in self.demands],
                dtype=torch.float32,
            ),
            blender_properties=self.expand(
                [
                    [native.state["properties"][blender][prop] for prop in self.properties]
                    for blender in self.blenders
                ],
                dtype=torch.float32,
            ),
        )

    def _gather_actions(self, action: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        safe_indices = indices.clamp_min(0).reshape(1, -1).expand(self.num_envs, -1)
        gathered = action.gather(1, safe_indices)
        shape = (self.num_envs, *indices.shape)
        gathered = gathered.reshape(shape)
        valid = (indices >= 0).reshape(1, *indices.shape)
        return gathered * valid.to(torch.float32)

    def _transition(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Native blending increments its period before scaling the action; its
        # action limits are therefore the availability at the old base time.
        clipped = action.to(torch.float32).clamp(-1.0, 1.0)
        external = self.current_external()
        limits = []
        for action_index, path in self.mapping_act:
            if path[0] in ("tau", "delta"):
                # These are host-side static Python integers compiled once;
                # indexing cannot extract a CUDA scalar or synchronize.
                channel = self._action_limit_channel_indices[action_index]
                limits.append(external[:, channel])
            else:
                limits.append(torch.full_like(self.time, self.MAXFLOW, dtype=torch.float32))
        action_limits = torch.stack(limits, dim=-1)
        physical_action = (((clipped + 1.0) * 0.5) * action_limits).clamp(0.0, self.MAXFLOW)

        source_flow = self._gather_actions(physical_action, self._source_action_indices)
        blend_flow = self._gather_actions(physical_action, self._blend_action_indices)
        demand_flow = self._gather_actions(physical_action, self._demand_action_indices)
        tau = self._gather_actions(physical_action, self._tau_action_indices)
        delta = self._gather_actions(physical_action, self._delta_action_indices)

        source_outflow = source_flow.sum(dim=-1)
        source_new = self.source_inventory - source_outflow + tau
        source_upper_violation = source_new > self._source_upper + self.eps
        source_lower_violation = source_new < self._source_lower - self.eps
        source_upper_gate = self.threshold(source_new - self._source_upper - self.eps) > 0.0
        source_lower_gate = self.threshold(self._source_lower - self.eps - source_new) > 0.0
        source_cost = (
            source_upper_violation
            & source_upper_gate
        ).to(torch.float32) * self.B * (self.L0_pen + source_new - self._source_upper)
        source_cost += (
            source_lower_violation
            & source_lower_gate
        ).to(torch.float32) * self.B * (self.L0_pen + self._source_lower - source_new)
        source_cost = source_cost.sum(dim=-1)

        if self.illegal_act_handling == "prop":
            available = external.index_select(1, self._source_channel_indices)
            repaired_tau = torch.minimum(
                self._source_upper + source_outflow - self.source_inventory, available
            )
            tau = torch.where(source_upper_violation, repaired_tau, tau)
            source_ratio = (
                self.source_inventory + tau - self._source_lower
            ) / source_outflow.clamp_min(torch.finfo(torch.float32).tiny)
            source_flow = torch.where(
                source_lower_violation[:, :, None],
                source_flow * source_ratio[:, :, None],
                source_flow,
            )
        elif self.illegal_act_handling == "disable":
            tau = torch.where(source_upper_violation, 0.0, tau)
            source_flow = torch.where(
                source_lower_violation[:, :, None], torch.zeros_like(source_flow), source_flow
            )

        self.source_inventory = torch.maximum(
            torch.minimum(
                self.source_inventory - source_flow.sum(dim=-1) + tau,
                self._source_upper,
            ),
            self._source_lower,
        )

        inout_cost = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        # The native repair mutates one blender's outgoing routes before
        # checking the next blender; preserve that static route dependency.
        for blender_index in range(self.blender_count):
            inflow = (
                source_flow[:, :, blender_index].sum(dim=-1)
                + blend_flow[:, :, blender_index].sum(dim=-1)
            )
            outflow = (
                blend_flow[:, blender_index, :].sum(dim=-1)
                + demand_flow[:, blender_index, :].sum(dim=-1)
            )
            conflict = (inflow > self.eps) & (outflow > self.eps)
            severity = torch.minimum(inflow, outflow) - self.eps
            inout_cost += (
                conflict & (self.threshold(severity) > 0.0)
            ).to(torch.float32) * self.M
            if self.illegal_act_handling != "none":
                blend_flow[:, blender_index, :] = torch.where(
                    conflict[:, None],
                    torch.zeros_like(blend_flow[:, blender_index, :]),
                    blend_flow[:, blender_index, :],
                )
                demand_flow[:, blender_index, :] = torch.where(
                    conflict[:, None],
                    torch.zeros_like(demand_flow[:, blender_index, :]),
                    demand_flow[:, blender_index, :],
                )

        blender_cost = torch.zeros(self.num_envs, device=self.device, dtype=torch.float32)
        # Inventory repairs are sequential too: changing a route out of one
        # blender changes the next blender's incoming amount.
        for blender_index in range(self.blender_count):
            inflow_source = source_flow[:, :, blender_index].sum(dim=-1).clamp_min(0.0)
            inflow_blender = blend_flow[:, :, blender_index].sum(dim=-1).clamp_min(0.0)
            outflow_blender = blend_flow[:, blender_index, :].sum(dim=-1).clamp_min(0.0)
            outflow_demand = demand_flow[:, blender_index, :].sum(dim=-1).clamp_min(0.0)
            blender_new = (
                self.blender_inventory[:, blender_index]
                + inflow_source
                + inflow_blender
                - outflow_blender
                - outflow_demand
            )
            upper = blender_new > self._blender_upper[blender_index] + self.eps
            lower = blender_new < self._blender_lower[blender_index] - self.eps
            upper_gate = self.threshold(
                blender_new - self._blender_upper[blender_index] - self.eps
            ) > 0.0
            lower_gate = self.threshold(
                self._blender_lower[blender_index] - self.eps - blender_new
            ) > 0.0
            blender_cost += (
                upper & upper_gate
            ).to(torch.float32) * self.B * (
                self.L0_pen + blender_new - self._blender_upper[blender_index]
            )
            blender_cost += (
                lower & lower_gate
            ).to(torch.float32) * self.B * (
                self.L0_pen + self._blender_lower[blender_index] - blender_new
            )

            if self.illegal_act_handling == "prop":
                total_outflow = outflow_blender + outflow_demand
                ratio = (
                    self.blender_inventory[:, blender_index]
                    + inflow_source
                    + inflow_blender
                    - self._blender_lower[blender_index]
                ) / total_outflow.clamp_min(torch.finfo(torch.float32).tiny)
                blend_flow[:, blender_index, :] = torch.where(
                    lower[:, None],
                    blend_flow[:, blender_index, :] * ratio[:, None],
                    blend_flow[:, blender_index, :],
                )
                demand_flow[:, blender_index, :] = torch.where(
                    lower[:, None],
                    demand_flow[:, blender_index, :] * ratio[:, None],
                    demand_flow[:, blender_index, :],
                )
            elif self.illegal_act_handling == "disable":
                blend_flow[:, blender_index, :] = torch.where(
                    lower[:, None],
                    torch.zeros_like(blend_flow[:, blender_index, :]),
                    blend_flow[:, blender_index, :],
                )
                demand_flow[:, blender_index, :] = torch.where(
                    lower[:, None],
                    torch.zeros_like(demand_flow[:, blender_index, :]),
                    demand_flow[:, blender_index, :],
                )

        blender_new = (
            self.blender_inventory
            + source_flow.sum(dim=1)
            + blend_flow.sum(dim=1)
            - blend_flow.sum(dim=2)
            - demand_flow.sum(dim=2)
        )
        next_blender_inventory = torch.maximum(
            torch.minimum(blender_new, self._blender_upper), self._blender_lower
        )

        demand_inflow = demand_flow.sum(dim=1)
        demand_new = self.demand_inventory + demand_inflow - delta
        demand_upper_violation = demand_new > self._demand_upper + self.eps
        demand_lower_violation = demand_new < self._demand_lower - self.eps
        demand_upper_gate = self.threshold(demand_new - self._demand_upper - self.eps) > 0.0
        demand_lower_gate = self.threshold(self._demand_lower - self.eps - demand_new) > 0.0
        demand_cost = (
            demand_upper_violation & demand_upper_gate
        ).to(torch.float32) * self.B * (self.L0_pen + demand_new - self._demand_upper)
        demand_cost += (
            demand_lower_violation & demand_lower_gate
        ).to(torch.float32) * self.B * (self.L0_pen + self._demand_lower - demand_new)
        demand_cost = demand_cost.sum(dim=-1)
        if self.illegal_act_handling == "prop":
            delta = torch.where(
                demand_lower_violation,
                self.demand_inventory + demand_inflow - self._demand_lower,
                delta,
            )
        elif self.illegal_act_handling == "disable":
            delta = torch.where(demand_lower_violation, 0.0, delta)
        next_demand_inventory = torch.maximum(
            torch.minimum(self.demand_inventory + demand_inflow - delta, self._demand_upper),
            self._demand_lower,
        )

        incoming_source_quality = torch.einsum(
            "bsj,sq->bjq", source_flow, self._source_quality
        )
        incoming_blend_quality = torch.einsum(
            "bij,biq->bjq", blend_flow, self.blender_properties
        )
        blender_outflow = blend_flow.sum(dim=-1) + demand_flow.sum(dim=-1)
        property_numerator = (
            self.blender_properties * self.blender_inventory[:, :, None]
            + incoming_source_quality
            + incoming_blend_quality
            - blender_outflow[:, :, None] * self.blender_properties
        )
        next_properties = torch.where(
            next_blender_inventory[:, :, None] >= self.eps,
            property_numerator
            / next_blender_inventory.clamp_min(torch.finfo(torch.float32).tiny)[:, :, None],
            torch.zeros_like(property_numerator),
        )

        quality = self.blender_properties[:, :, None, :]
        severity = torch.maximum(
            self._quality_lower[None, None, :, :] - self.eps - quality,
            quality - self._quality_upper[None, None, :, :] - self.eps,
        )
        bad_quality = (self.threshold(severity) > 0.0) & (demand_flow[:, :, :, None] > 0.0)
        property_cost = bad_quality.to(torch.float32).sum(dim=(1, 2, 3)) * self.Q

        sold_bought_reward = (
            (delta * self._sale_price).sum(dim=-1)
            - (tau * self._buy_price).sum(dim=-1)
        )
        demand_availability = external.index_select(1, self._demand_channel_indices)
        unmet_demand = (demand_availability - delta).clamp_min(0.0).sum(dim=-1)
        all_flow = source_flow.sum(dim=(1, 2)) + blend_flow.sum(dim=(1, 2)) + demand_flow.sum(dim=(1, 2))
        positive_flow_count = (
            (source_flow > 0.0).to(torch.float32).sum(dim=(1, 2))
            + (blend_flow > 0.0).to(torch.float32).sum(dim=(1, 2))
            + (demand_flow > 0.0).to(torch.float32).sum(dim=(1, 2))
        )
        flow_reward = -self.alpha * positive_flow_count - self.beta * all_flow

        self.blender_inventory = next_blender_inventory
        self.demand_inventory = next_demand_inventory
        self.blender_properties = next_properties
        terminal = self.time == self.horizon - 1
        ending_owned_material = (
            self.source_inventory.clamp_min(0.0).sum(dim=-1)
            + self.blender_inventory.clamp_min(0.0).sum(dim=-1)
            + self.demand_inventory.clamp_min(0.0).sum(dim=-1)
        )
        surplus_charge = (
            terminal.to(torch.float64)
            * float(self.surplus_charge)
            * ending_owned_material.to(torch.float64)
        )
        reward = flow_reward + sold_bought_reward - surplus_charge.to(torch.float32)
        self._record_operating_metrics(
            unmet_demand=unmet_demand,
            surplus_charge=surplus_charge,
        )
        return reward, (
            source_cost + inout_cost + blender_cost + demand_cost + property_cost
        )

    def observe(self) -> torch.Tensor:
        window = self.window()
        source_availability = window.index_select(2, self._source_channel_indices)
        demand_availability = window.index_select(2, self._demand_channel_indices)
        return torch.cat(
            (
                self.source_inventory,
                self.blender_inventory,
                self.demand_inventory,
                self.blender_properties.reshape(self.num_envs, -1),
                source_availability.transpose(1, 2).reshape(self.num_envs, -1),
                demand_availability.transpose(1, 2).reshape(self.num_envs, -1),
                self.time.to(self.dtype)[:, None],
            ),
            dim=-1,
        ).to(self.dtype)

    def policy_view(self, index: int = 0):
        view = self._base_policy_view(index)
        time_index = int(self.time[index].detach().cpu().item())
        window = self.window()[index].detach().cpu().numpy().copy()
        source_inventory = self.source_inventory[index].detach().cpu().numpy().copy()
        blender_inventory = self.blender_inventory[index].detach().cpu().numpy().copy()
        demand_inventory = self.demand_inventory[index].detach().cpu().numpy().copy()
        properties = self.blender_properties[index].detach().cpu().numpy().copy()
        source_availability = window[:, self._source_channel_indices_cpu].copy()
        demand_availability = window[:, self._demand_channel_indices_cpu].copy()

        view.t = time_index
        view.state = {
            "sources": {
                name: float(source_inventory[i]) for i, name in enumerate(self.sources)
            },
            "blenders": {
                name: float(blender_inventory[i]) for i, name in enumerate(self.blenders)
            },
            "demands": {
                name: float(demand_inventory[i]) for i, name in enumerate(self.demands)
            },
            "properties": {
                blender: {
                    prop: float(properties[j, q])
                    for q, prop in enumerate(self.properties)
                }
                for j, blender in enumerate(self.blenders)
            },
            "sources_avail": {
                source: {
                    str(k): float(source_availability[k, i])
                    for k in range(self.forecast_horizon)
                }
                for i, source in enumerate(self.sources)
            },
            "demands_avail": {
                demand: {
                    str(k): float(demand_availability[k, i])
                    for k in range(self.forecast_horizon)
                }
                for i, demand in enumerate(self.demands)
            },
            "t": time_index,
        }
        view.flatt_state = self.observe()[index].detach().cpu().numpy().copy()
        view.terminated = time_index >= self.horizon
        view.truncated = False

        # Keep only the public availability window in legacy schedule fields.
        view.tau0 = {
            source: {
                str(time_index + k): float(source_availability[k, i])
                for k in range(self.forecast_horizon)
            }
            for i, source in enumerate(self.sources)
        }
        view.delta0 = {
            demand: {
                str(time_index + k): float(demand_availability[k, i])
                for k in range(self.forecast_horizon)
            }
            for i, demand in enumerate(self.demands)
        }
        view.action_high = self._policy_action_high(window)

        def availability_value(category: str, name: str, period: int) -> float:
            offset = period - time_index
            if category == "source":
                values = view.state["sources_avail"].get(name, {})
            else:
                values = view.state["demands_avail"].get(name, {})
            return float(values.get(str(offset), 0.0))

        view._availability_value = availability_value
        for name in (
            "_episode_exogenous", "_episode_supply_profiles",
            "_episode_demand_profiles", "_benchmark_forecast_cache", "config_data",
        ):
            view.__dict__.pop(name, None)
        if hasattr(view, "benchmark_config"):
            benchmark = dict(view.benchmark_config)
            benchmark.pop("supply_profile", None)
            benchmark.pop("demand_profile", None)
            view.benchmark_config = benchmark
        return view

    def _policy_action_high(self, window: Any) -> list[float]:
        """Build native physical limits for a CPU optimizer adapter."""
        limits = []
        for _index, path in self.mapping_act:
            if path[0] == "tau":
                source_index = self.sources.index(path[1])
                limits.append(float(window[0, self._source_channel_indices_cpu[source_index]]))
            elif path[0] == "delta":
                demand_index = self.demands.index(path[1])
                limits.append(float(window[0, self._demand_channel_indices_cpu[demand_index]]))
            else:
                limits.append(self.MAXFLOW)
        return limits


BatchedBlendingEnv = BatchedEnv

__all__ = ["BatchedEnv", "BatchedBlendingEnv"]
