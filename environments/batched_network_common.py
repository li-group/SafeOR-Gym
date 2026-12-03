"""Pure-Torch kernels shared by the RTN and STN batched environments."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch

from .batched_native import BatchedNativeEnv
from .penalties import NETWORK_INVENTORY_ATOL


class ProcessNetworkBatchedEnv(BatchedNativeEnv):
    """Shared dynamics for resource-task and state-task networks.

    Static loops follow native task/equipment/resource order; batch lanes are
    always advanced together with Torch operations.
    """

    family = ""

    def _compile(self, native: Any) -> None:
        if int(native.t) != 0:
            raise ValueError("process-network prototype must be reset before compilation")
        if any(native.delayed_production_queue.values()):
            raise ValueError(
                "process-network prototype cannot contain pending deliveries at compilation"
            )
        self.resources = tuple(native.resources)
        self.materials = tuple(native.materials)
        self.reactants = tuple(native.reactants)
        self.intermediates = tuple(native.intermediates)
        self.products = tuple(native.products)
        self.equipments = tuple(native.equipments)
        self.pending_resources = tuple(native.pending_resources)
        self.task_names = tuple(native.task_names)
        self.num_tasks = len(self.task_names)
        self.num_resources = len(self.resources)
        self.num_equipments = len(self.equipments)
        self.max_tau = int(native.max_tau)
        self.pending_resource_indices = {
            resource: index for index, resource in enumerate(self.pending_resources)
        }
        self._resource_indices = {
            resource: index for index, resource in enumerate(self.resources)
        }
        self._reactant_mask = torch.tensor(
            [resource in self.reactants for resource in self.resources],
            device=self.device,
            dtype=torch.bool,
        )
        self._nonreactant_mask = ~self._reactant_mask
        self._lower = self.tensor(native.lower_bounds)
        self._upper = self.tensor(native.upper_bounds)
        initial_inventory = self.tensor(native.inventory)
        self._product_indices = torch.tensor(
            [self._resource_indices[name] for name in self.products],
            device=self.device,
            dtype=torch.long,
        )
        self._reactant_indices = torch.tensor(
            [self._resource_indices[name] for name in self.reactants],
            device=self.device,
            dtype=torch.long,
        )
        self._pending_indices = torch.tensor(
            [self._resource_indices[name] for name in self.pending_resources],
            device=self.device,
            dtype=torch.long,
        )
        self._product_cost = self.tensor(
            [native.prods_dict[name]["cost"] for name in self.products]
        )
        native_disposal_costs = getattr(native, "product_disposal_costs", {}) or {}
        self.product_disposal_costs = {
            product: float(native_disposal_costs.get(product, 0.0))
            for product in self.products
        }
        self._has_disposal_cost = any(self.product_disposal_costs.values())
        self._product_disposal_cost = self.tensor(
            [self.product_disposal_costs[product] for product in self.products]
        )
        self._reactant_cost = self.tensor(
            [native.raws_dict[name]["cost"] for name in self.reactants]
        )
        self.sanitization_cost_weight = float(
            getattr(native, "sanitization_cost_weight", 1.0)
        )
        self.cost_coefficient = float(getattr(native, "cost_coefficient", 1.0))

        task_stoich = self.tensor(
            [
                [native.task_stoichs[task].get(resource, 0.0) for resource in self.resources]
                for task in range(self.num_tasks)
            ]
        )
        material_count = len(self.materials)
        immediate = torch.zeros_like(task_stoich)
        immediate[:, :material_count] = task_stoich[:, :material_count].clamp_max(0)

        if self.family == "rtn":
            decision_task = list(range(self.num_tasks))
            minimum = torch.as_tensor(
                native.min_batch, device=self.device, dtype=self.dtype
            ).reshape(-1)
            maximum = torch.as_tensor(
                native.max_batch, device=self.device, dtype=self.dtype
            ).reshape(-1)
            equipment_mask = torch.zeros(
                (self.num_tasks, self.num_equipments),
                device=self.device,
                dtype=torch.bool,
            )
            for task, names in enumerate(native.task_equipments):
                for name in names:
                    equipment_mask[task, native.equipments.index(name)] = True
            decision_count = self.num_tasks
        elif self.family == "stn":
            decision_task = [
                task for task in range(self.num_tasks) for _equipment in self.equipments
            ]
            minimum = torch.as_tensor(
                native.min_batch, device=self.device, dtype=self.dtype
            ).reshape(-1)
            maximum = torch.as_tensor(
                native.max_batch, device=self.device, dtype=self.dtype
            ).reshape(-1)
            decision_count = self.num_tasks * self.num_equipments
            equipment_mask = torch.zeros(
                (decision_count, self.num_equipments),
                device=self.device,
                dtype=torch.bool,
            )
            for task in range(self.num_tasks):
                for equipment in range(self.num_equipments):
                    equipment_mask[task * self.num_equipments + equipment, equipment] = True
        else:
            raise ValueError(f"unsupported process-network family {self.family!r}")

        self.max_tau = int(native.max_tau)
        output_delay = torch.zeros(
            (self.max_tau + 1, decision_count, self.num_resources),
            device=self.device,
            dtype=self.dtype,
        )
        return_delays: list[int] = [0] * decision_count
        for task in range(self.num_tasks):
            task_decisions = (
                [task]
                if self.family == "rtn"
                else [task * self.num_equipments + equipment for equipment in range(self.num_equipments)]
            )
            if self.family == "rtn":
                task_return = int(native.task_taus[task])
                delays = {
                    resource: task_return
                    for resource in self.resources
                    if float(native.task_stoichs[task].get(resource, 0.0)) > 0
                }
            else:
                tau_map = native.task_taus[task]
                task_return = max((int(value) for value in tau_map.values()), default=0)
                delays = {
                    resource: int(tau_map[resource])
                    for resource in self.resources
                    if float(native.task_stoichs[task].get(resource, 0.0)) > 0
                }
            for decision in task_decisions:
                return_delays[decision] = task_return
                for resource, delay in delays.items():
                    output_delay[
                        delay, decision, self._resource_indices[resource]
                    ] = float(native.task_stoichs[task].get(resource, 0.0))

        self._decision_task = torch.tensor(
            decision_task, device=self.device, dtype=torch.long
        )
        self._minimum = minimum
        self._maximum = maximum
        self._equipment_mask = equipment_mask
        self._output_delay = output_delay
        self._return_delays = tuple(return_delays)
        self._consumption = immediate[self._decision_task].clone()
        feasibility_consumption = self._consumption[:, :material_count].clone()
        feasibility_consumption[:, : len(self.reactants)] = 0
        self._minimum_consumption = feasibility_consumption
        self._task_utilities = self.tensor(
            [
                [
                    float(native.task_utilities[task].get(utility, 0.0))
                    for utility in native.utility_costs
                ]
                for task in range(self.num_tasks)
            ]
        )
        self.utility_names = tuple(native.utility_costs)
        self._utility_channel_indices = torch.tensor(
            [
                self.channel_names.index(f"utility_price.{utility}")
                for utility in self.utility_names
            ],
            device=self.device,
            dtype=torch.long,
        )
        self._demand_channel_indices = torch.tensor(
            [
                self.channel_names.index(f"demand.{product}")
                for product in self.products
            ],
            device=self.device,
            dtype=torch.long,
        )
        self.register_state(
            inventory=self.expand(initial_inventory),
            pending_all=torch.zeros(
                (self.num_envs, self.max_tau, self.num_resources),
                device=self.device,
                dtype=self.dtype,
            ),
        )

    def _inventory_distance(self, inventory: torch.Tensor) -> torch.Tensor:
        return torch.maximum(
            (self._lower - inventory).clamp_min(0),
            (inventory - self._upper).clamp_min(0),
        )

    def _violations(self, inventory: torch.Tensor) -> torch.Tensor:
        return (
            ((inventory < self._lower) | (inventory > self._upper))
            & self._nonreactant_mask[None, :]
        )

    def _snap_inventory_roundoff(self, inventory: torch.Tensor) -> torch.Tensor:
        """Snap only tiny out-of-bound residues on nonreactant resources."""
        below = self._nonreactant_mask[None, :] & (inventory < self._lower)
        snap_below = below & (
            (self._lower - inventory) <= NETWORK_INVENTORY_ATOL
        )
        above = self._nonreactant_mask[None, :] & (inventory > self._upper)
        snap_above = above & (
            (inventory - self._upper) <= NETWORK_INVENTORY_ATOL
        )
        return torch.where(
            snap_below,
            self._lower,
            torch.where(snap_above, self._upper, inventory),
        )

    def _arrival_cost(
        self,
        before: torch.Tensor,
        after: torch.Tensor,
        charged: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        before_violation = self._violations(before)
        after_violation = self._violations(after)
        crossed = after_violation & ~before_violation & ~charged
        charged = charged | (after_violation & ~before_violation)
        distance = self.threshold(self._inventory_distance(after))
        cost = (crossed & (distance > 0)).to(self.dtype).sum(dim=1)
        return cost, charged

    def _transition(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw = actions.reshape(self.num_envs, -1).clamp(-1, 1)
        scaled = 0.5 * (raw + 1) * (self._maximum - self._minimum) + self._minimum
        scaled = torch.where(scaled <= 1e-3, torch.zeros_like(scaled), scaled)

        # Material feasibility is checked independently per action. Equipment
        # feasibility is then allocated cumulatively in native action order.
        material_count = len(self.materials)
        available = (
            self.inventory[:, :material_count] - self._lower[:material_count]
        ).clamp_min(0)
        coefficients = self._minimum_consumption
        limits = torch.where(
            coefficients[None, :, :] < 0,
            available[:, None, :]
            / (-coefficients).clamp_min(1e-30)[None, :, :],
            torch.full(
                (self.num_envs, coefficients.shape[0], coefficients.shape[1]),
                torch.inf,
                device=self.device,
                dtype=self.dtype,
            ),
        ).amin(dim=2)
        candidate_limit = torch.minimum(scaled, limits)
        candidates = torch.where(
            limits < scaled,
            torch.where(limits < self._minimum, torch.zeros_like(scaled), candidate_limit),
            scaled,
        )

        equipment_inventory = self.inventory[:, material_count:]
        accepted = torch.zeros_like(candidates)
        for decision in range(candidates.shape[1]):
            active = candidates[:, decision] > 1e-8
            needed = self._equipment_mask[decision]
            enough = ((equipment_inventory > 0) | ~needed[None, :]).all(dim=1)
            use = active & enough
            accepted[:, decision] = torch.where(use, candidates[:, decision], 0)
            equipment_inventory = equipment_inventory - (
                use[:, None] & needed[None, :]
            ).to(self.dtype)

        magnitude = (scaled - accepted).abs()
        sanitization = (
            (magnitude > 1e-4) & (self.threshold(magnitude) > 0)
        ).to(self.dtype).sum(dim=1)

        consumed = torch.einsum("bd,dr->br", accepted, self._consumption)
        before_arrival = self._snap_inventory_roundoff(self.inventory + consumed)
        initial_violations = self._violations(before_arrival)
        infeasible = initial_violations.any(dim=1)
        initial_cost = (
            (self.threshold(self._inventory_distance(before_arrival)) > 0)
            & self._nonreactant_mask[None, :]
        ).to(self.dtype).sum(dim=1)
        cost = torch.where(infeasible, initial_cost, torch.zeros_like(initial_cost))
        charged = initial_violations & infeasible[:, None]
        equipment_use = (
            (accepted > 0) & ~infeasible[:, None]
        ).to(self.dtype) @ self._equipment_mask.to(self.dtype)
        before_arrival[:, material_count:] -= equipment_use

        per_delay = torch.einsum("bd,kdr->bkr", accepted, self._output_delay)
        # Equipment returns are scheduled only for lanes whose pre-arrival
        # inventory is feasible; an infeasible native branch skips equipment
        # consumption and return entirely.
        for decision in range(accepted.shape[1]):
            for equipment_index in range(self.num_equipments):
                resource_index = material_count + equipment_index
                is_used = self._equipment_mask[decision, equipment_index]
                returned = (
                    (accepted[:, decision] > 0)
                    & ~infeasible
                    & is_used
                ).to(self.dtype)
                per_delay[:, self._return_delays[decision], resource_index] += returned

        due_now = per_delay[:, 0]
        inventory_for_reward = self._snap_inventory_roundoff(
            before_arrival + due_now
        )
        due_now_cost, charged = self._arrival_cost(
            before_arrival, inventory_for_reward, charged
        )
        cost = cost + due_now_cost

        external = self.current_external()
        demand = external.index_select(1, self._demand_channel_indices)
        prices = external.index_select(1, self._utility_channel_indices)
        utilities = self._task_utilities.index_select(0, self._decision_task)
        utility_cost = torch.einsum("bd,du,bu->b", accepted, utilities, prices)

        product_inventory = inventory_for_reward.index_select(1, self._product_indices)
        product_lower = self._lower.index_select(0, self._product_indices)
        available_product = (product_inventory - product_lower).clamp_min(0)
        sales = torch.minimum(available_product, -demand)
        revenue = (sales * self._product_cost[None, :]).sum(dim=1)
        inventory_for_reward = inventory_for_reward.clone()
        inventory_for_reward[:, self._product_indices] -= sales
        unmet = -demand - torch.minimum(-demand, available_product)
        unmet_penalty = (
            1.5 * self.threshold(unmet) * self._product_cost[None, :]
        ).sum(dim=1)
        reactant_inventory = inventory_for_reward.index_select(1, self._reactant_indices)
        reactant_deficit = (-reactant_inventory).clamp_min(0)
        reactant_replenishment = (
            reactant_deficit * self._reactant_cost[None, :]
        ).sum(dim=1)
        inventory_for_reward[:, self._reactant_indices] = reactant_inventory.clamp_min(0)
        reward = revenue - utility_cost - unmet_penalty + reactant_replenishment

        repaired = torch.maximum(
            torch.minimum(inventory_for_reward, self._upper), self._lower
        )
        inventory_after_reward = torch.where(
            infeasible[:, None], repaired, inventory_for_reward
        )
        if self.max_tau > 0:
            due_next = self.pending_all[:, 0] + per_delay[:, 1]
        else:
            due_next = torch.zeros_like(inventory_after_reward)
        inventory_before_next_arrival = self._snap_inventory_roundoff(
            inventory_after_reward
        )
        after_next = self._snap_inventory_roundoff(
            inventory_before_next_arrival + due_next
        )
        next_cost, charged = self._arrival_cost(
            inventory_before_next_arrival, after_next, charged
        )
        cost = cost + next_cost

        if self.max_tau > 1:
            scheduled_future = torch.cat(
                (
                    per_delay[:, 2:],
                    torch.zeros(
                        (self.num_envs, 1, self.num_resources),
                        device=self.device,
                        dtype=self.dtype,
                    ),
                ),
                dim=1,
            )
            pending_after = torch.cat(
                (
                    self.pending_all[:, 1:],
                    torch.zeros(
                        (self.num_envs, 1, self.num_resources),
                        device=self.device,
                        dtype=self.dtype,
                    ),
                ),
                dim=1,
            ) + scheduled_future
        elif self.max_tau == 1:
            pending_after = torch.zeros_like(self.pending_all)
        else:
            pending_after = self.pending_all
        self.pending_all = pending_after
        self.inventory = after_next

        disposal_cost = torch.zeros_like(reward)
        if self._has_disposal_cost:
            terminal = self.time == self.horizon - 1
            on_hand = after_next.index_select(1, self._product_indices).clamp_min(0)
            pending = pending_after.index_select(2, self._product_indices).clamp_min(0).sum(dim=1)
            disposal_cost = ((on_hand + pending) * self._product_disposal_cost).sum(dim=1)
            disposal_cost = torch.where(terminal, disposal_cost, 0.0)
            reward = reward - disposal_cost
        self._record_operating_metrics(unmet_demand=unmet.clamp_min(0).sum(dim=1), surplus_charge=disposal_cost)
        cost = self.cost_coefficient * (
            cost + self.sanitization_cost_weight * sanitization
        )
        return reward, cost

    def observe(self) -> torch.Tensor:
        pending = self.pending_all.index_select(2, self._pending_indices)
        public = self.window()
        demand_window = public.index_select(2, self._demand_channel_indices)
        demand = torch.zeros(
            (self.num_envs, self.horizon, len(self.products)),
            device=self.device,
            dtype=self.dtype,
        )
        visible = min(self.forecast_horizon, self.horizon)
        demand[:, :visible] = demand_window[:, :visible]
        utility_window = public.index_select(2, self._utility_channel_indices)
        return torch.cat(
            (
                self.inventory,
                pending.reshape(self.num_envs, -1),
                demand.reshape(self.num_envs, -1),
                utility_window.reshape(self.num_envs, -1),
            ),
            dim=1,
        ).to(torch.float32)

    def policy_view(self, index: int = 0) -> SimpleNamespace:
        view = self._base_policy_view(index)
        view.product_disposal_costs = dict(self.product_disposal_costs)
        time_index = int(self.time[index].detach().cpu().item())
        view.t = time_index
        view.inventory = self.inventory[index].detach().cpu().numpy().copy()
        queue: dict[int, list[tuple[Any, float]]] = {}
        pending = self.pending_all[index].detach().cpu().numpy()
        for offset, row in enumerate(pending, start=1):
            arrivals = [
                (resource, float(row[resource_index]))
                for resource_index, resource in enumerate(self.resources)
                if abs(float(row[resource_index])) > 1e-12
            ]
            if arrivals:
                queue[time_index + offset] = arrivals
        view.delayed_production_queue = queue

        public = self.window()[index].detach().cpu().numpy()
        view.demand = {
            product: [
                0.0
                if period < time_index
                else (
                    float(public[period - time_index, self.channel_names.index(f"demand.{product}")])
                    if period - time_index < self.forecast_horizon
                    else 0.0
                )
                for period in range(self.horizon)
            ]
            for product in self.products
        }
        view.utility_costs = {
            utility: {
                str(period + 1): (
                    float(public[period - time_index, self.channel_names.index(f"utility_price.{utility}")])
                    if time_index <= period < min(
                        self.horizon, time_index + self.forecast_horizon
                    )
                    else 0.0
                )
                for period in range(self.horizon)
            }
            for utility in self.utility_names
        }
        view.exogenous_data = None
        for name in (
            "_forecast_models",
            "_forecast_cache",
            "_utility_forecast_models",
            "_utility_forecast_cache",
        ):
            if hasattr(view, name):
                setattr(view, name, {})
        view.T = self.horizon
        return view
