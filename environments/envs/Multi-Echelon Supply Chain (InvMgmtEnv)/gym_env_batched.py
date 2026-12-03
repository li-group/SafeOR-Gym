"""Native-equivalent pure-Torch batched supply-chain environment."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from environments.batched_native import BatchedNativeEnv
from environments.penalties import NETWORK_INVENTORY_ATOL


class BatchedEnv(BatchedNativeEnv):
    """Batched inventory-flow kernel with native zero-lead route ordering."""

    family = "supply_chain"

    def _compile(self, native: Any) -> None:
        if int(native.t) != 0:
            raise ValueError("supply-chain prototype must be reset before compilation")
        self.main_nodes = tuple(native.main_nodes)
        self.reordering_routes = tuple(native.reordering_routes)
        self.retailer_routes = tuple(native.retailer_routes)
        self.raw_distributors = frozenset(native.raw_distributors)
        self.num_nodes = len(self.main_nodes)
        self.num_routes = len(self.reordering_routes)
        self.num_retailer_routes = len(self.retailer_routes)
        self.lookahead_horizon = int(native.lookahead_horizon)
        self._node_indices = {
            node: index for index, node in enumerate(self.main_nodes)
        }
        self._route_indices = {
            route: index for index, route in enumerate(self.reordering_routes)
        }
        self._retail_indices = {
            route: index for index, route in enumerate(self.retailer_routes)
        }
        self._lead_times = tuple(
            int(native.lead_times[route]) for route in self.reordering_routes
        )
        self.max_lead_time = max(self._lead_times, default=0)
        self._flow_node_order = tuple(native._flow_node_order)
        self._incoming_zero = {
            node: tuple(
                index
                for index, route in enumerate(self.reordering_routes)
                if route[1] == node and self._lead_times[index] == 0
            )
            for node in self._flow_node_order
        }
        self._outgoing = {
            node: tuple(
                index
                for index, route in enumerate(self.reordering_routes)
                if route[0] == node
            )
            for node in self.main_nodes
        }
        self._retail_by_node = {
            node: tuple(
                index
                for index, route in enumerate(self.retailer_routes)
                if route[0] == node
            )
            for node in self.main_nodes
        }
        self._destination_indices = tuple(
            self._node_indices.get(route[1], -1)
            for route in self.reordering_routes
        )
        self._source_indices = tuple(
            self._node_indices.get(route[0], -1)
            for route in self.reordering_routes
        )
        self._demand_channel_indices = torch.tensor(
            [
                self.channel_names.index(f"demand.{route}")
                for route in self.retailer_routes
            ],
            device=self.device,
            dtype=torch.long,
        )

        self._capacity = self.tensor(
            [native.reordering_route_capacity[route] for route in self.reordering_routes]
        )
        self._inventory_capacity = self.tensor(
            [native.inv_capacity.get(node, float("inf")) for node in self.main_nodes]
        )
        self._inventory_holding = self.tensor(
            [native.inventory_holding_cost.get(node, 0.0) for node in self.main_nodes]
        )
        self._pipeline_holding = self.tensor(
            [native.material_holding_cost.get(route, 0.0) for route in self.reordering_routes]
        )
        self._route_price = self.tensor(
            [native.unit_price.get(route, 0.0) for route in self.reordering_routes]
        )
        self._retail_price = self.tensor(
            [native.unit_price.get(route, 0.0) for route in self.retailer_routes]
        )
        self._backlog_penalty = self.tensor(
            [
                native.unfulfilled_utility_penalty.get(route, 0.0)
                for route in self.retailer_routes
            ]
        )
        self._producer_nodes = tuple(native.operating_cost)
        self._producer_indices = tuple(
            self._node_indices[node] for node in self._producer_nodes
        )
        self._producer_operating_cost = self.tensor(
            [native.operating_cost[node] for node in self._producer_nodes]
        )
        self._producer_yield = self.tensor(
            [native.production_yield[node] for node in self._producer_nodes]
        )
        self.penalty_factors = dict(native.penalty_factors)
        self.action_epsilon = float(native.eps)
        self.surplus_charge = float(native.surplus_charge)

        initial_inventory = self.tensor(
            [native.I[0, index] for index in range(self.num_nodes)]
        )
        self.register_state(
            inventory=self.expand(initial_inventory),
            pipeline=torch.zeros(
                (self.num_envs, self.num_routes, self.max_lead_time),
                device=self.device,
                dtype=self.dtype,
            ),
            sales=torch.zeros(
                (self.num_envs, self.num_retailer_routes),
                device=self.device,
                dtype=self.dtype,
            ),
            backlog=torch.zeros(
                (self.num_envs, self.num_retailer_routes),
                device=self.device,
                dtype=self.dtype,
            ),
            orders=torch.zeros(
                (self.num_envs, self.horizon + 1, self.num_routes),
                device=self.device,
                dtype=self.dtype,
            ),
            inventory_history=torch.zeros(
                (self.num_envs, self.horizon + 1, self.num_nodes),
                device=self.device,
                dtype=self.dtype,
            ),
            pipeline_history=torch.zeros(
                (self.num_envs, self.horizon + 1, self.num_routes),
                device=self.device,
                dtype=self.dtype,
            ),
            sales_history=torch.zeros(
                (self.num_envs, self.horizon + 1, self.num_retailer_routes),
                device=self.device,
                dtype=self.dtype,
            ),
            backlog_history=torch.zeros(
                (self.num_envs, self.horizon + 2, self.num_retailer_routes),
                device=self.device,
                dtype=self.dtype,
            ),
            operating_end_inventory=torch.zeros(
                (self.num_envs, self.horizon + 1, self.num_nodes),
                device=self.device,
                dtype=self.dtype,
            ),
            operating_end_pipeline=torch.zeros(
                (self.num_envs, self.horizon + 1, self.num_routes),
                device=self.device,
                dtype=self.dtype,
            ),
        )
        self.inventory_history[:, 0] = self.inventory
        self.operating_end_inventory[:, 0] = self.inventory

    def _public_demand_window(self, forecast: torch.Tensor) -> torch.Tensor:
        demand = forecast.index_select(2, self._demand_channel_indices)
        if self.forecast_mode != "deterministic":
            demand = torch.cat(
                (demand[:, :1], demand[:, 1:].clamp_min(0)), dim=1
            )
        return demand.transpose(1, 2)

    def _observation_parts(
        self,
        inventory: torch.Tensor,
        pipeline: torch.Tensor,
        sales: torch.Tensor,
        backlog: torch.Tensor,
        demand_window: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return flattened observation and the raw constrained categories."""
        batch = self.num_envs
        pipe_parts = [
            pipeline[:, index, :lead]
            for index, lead in enumerate(self._lead_times)
        ]
        if self.num_routes == 0:
            pipe_parts = [torch.zeros((batch, 1), device=self.device, dtype=self.dtype)]
        pipe = torch.cat(pipe_parts, dim=1)
        sale_values = sales
        backlog_values = backlog
        demand_values = demand_window
        if self.num_retailer_routes == 0:
            sale_values = torch.zeros((batch, 1), device=self.device, dtype=self.dtype)
            backlog_values = torch.zeros_like(sale_values)
            demand_values = torch.zeros(
                (batch, 1), device=self.device, dtype=self.dtype
            )
        else:
            demand_values = demand_values.reshape(batch, -1)
        if self.num_nodes == 0:
            inventory_values = torch.zeros((batch, 1), device=self.device, dtype=self.dtype)
        else:
            inventory_values = inventory
        time_value = self.time.to(self.dtype)[:, None]
        flat = torch.cat(
            (
                inventory_values,
                pipe.clamp_min(0),
                sale_values.clamp_min(0),
                backlog_values.clamp_min(0),
                demand_values.clamp_min(0),
                time_value,
            ),
            dim=1,
        )
        return flat.to(torch.float32), pipe, sales, demand_window

    def _observation_cost(
        self,
        inventory: torch.Tensor,
        pipeline: torch.Tensor,
        sales: torch.Tensor,
        backlog: torch.Tensor,
        demand_window: torch.Tensor,
        operating_end: torch.Tensor,
    ) -> torch.Tensor:
        lower_diff = torch.maximum(
            (-inventory).clamp_min(0), (-operating_end).clamp_min(0)
        )
        upper_diff = torch.maximum(
            (inventory - self._inventory_capacity).clamp_min(0),
            (operating_end - self._inventory_capacity).clamp_min(0),
        )
        cost = (
            self.penalty_factors["on_hand_inventory"]
            * (self.threshold(lower_diff) + self.threshold(upper_diff)).sum(dim=1)
        )
        for route_index, lead in enumerate(self._lead_times):
            if lead > 0:
                cost = cost + self.penalty_factors["pipeline_inventory"] * self.threshold(
                    (-pipeline[:, route_index, :lead]).clamp_min(0)
                ).sum(dim=1)
        cost = cost + self.penalty_factors["sales"] * self.threshold(
            (-sales).clamp_min(0)
        ).sum(dim=1)
        cost = cost + self.penalty_factors["backlog"] * self.threshold(
            (-backlog).clamp_min(0)
        ).sum(dim=1)
        cost = cost + self.penalty_factors["demand_window"] * self.threshold(
            (-demand_window).clamp_min(0)
        ).sum(dim=(1, 2))
        return cost

    def _transition(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw_quantity = 0.5 * (actions + 1) * self._capacity
        requested = torch.where(
            raw_quantity.abs() < self.action_epsilon,
            torch.zeros_like(raw_quantity),
            raw_quantity,
        )
        below = (-requested).clamp_min(0)
        above = (requested - self._capacity).clamp_min(0)
        action_cost = 100.0 * (
            self.threshold(below) + self.threshold(above)
        ).sum(dim=1)
        orders = torch.minimum(requested.clamp_min(0), self._capacity)

        issue = self.time
        period = issue + 1
        current_external = self.current_external()
        demand = current_external.index_select(1, self._demand_channel_indices)
        available_end = torch.zeros_like(self.inventory)
        sales = torch.zeros_like(self.sales)

        # Native topological order makes accepted zero-lead shipments usable
        # by downstream nodes during this same operating period.
        for node in self._flow_node_order:
            node_index = self._node_indices[node]
            available = self.inventory[:, node_index]
            for route_index in self._incoming_zero[node]:
                available = available + orders[:, route_index]
            for retail_index in self._retail_by_node[node]:
                needed = demand[:, retail_index] + self.backlog[:, retail_index]
                made = torch.minimum(needed, available).clamp_min(0)
                sales[:, retail_index] = made
                available = available - made
            for route_index in self._outgoing.get(node, ()):
                available = available - orders[:, route_index]
            available_end[:, node_index] = available

        numerical_shortage = (available_end < 0.0) & (
            available_end >= -NETWORK_INVENTORY_ATOL
        )
        available_end = torch.where(
            numerical_shortage, torch.zeros_like(available_end), available_end
        )

        operating_pipeline = torch.zeros(
            (self.num_envs, self.num_routes), device=self.device, dtype=self.dtype
        )
        for route_index, lead in enumerate(self._lead_times):
            old_total = self.pipeline[:, route_index, :lead].sum(dim=1)
            operating_pipeline[:, route_index] = old_total + (
                orders[:, route_index] if lead > 0 else 0
            )

        next_backlog = (
            self.backlog + demand - sales
        ).clamp_min(0)
        arrivals = torch.zeros_like(self.inventory)
        for route_index, lead in enumerate(self._lead_times):
            destination_index = self._destination_indices[route_index]
            if lead > 0 and destination_index >= 0:
                quantity = (
                    orders[:, route_index]
                    if lead == 1
                    else self.pipeline[:, route_index, 0]
                )
                arrivals[:, destination_index] += quantity
        next_inventory = available_end + arrivals
        numerical_shortage = (next_inventory < 0.0) & (
            next_inventory >= -NETWORK_INVENTORY_ATOL
        )
        next_inventory = torch.where(
            numerical_shortage, torch.zeros_like(next_inventory), next_inventory
        )

        new_pipeline = torch.zeros_like(self.pipeline)
        for route_index, lead in enumerate(self._lead_times):
            if lead >= 2:
                new_pipeline[:, route_index, : lead - 1] = self.pipeline[
                    :, route_index, 1:lead
                ]
                new_pipeline[:, route_index, lead - 2] += orders[:, route_index]

        shipment_revenue = torch.zeros(
            self.num_envs, device=self.device, dtype=self.dtype
        )
        procurement = torch.zeros_like(shipment_revenue)
        for route_index, route in enumerate(self.reordering_routes):
            order_revenue = orders[:, route_index] * self._route_price[route_index]
            procurement = procurement + order_revenue
            if route[0] not in self.raw_distributors:
                shipment_revenue = shipment_revenue + order_revenue
        sales_revenue = (sales * self._retail_price[None, :]).sum(dim=1)
        operating = torch.zeros_like(shipment_revenue)
        for producer_index, node in enumerate(self._producer_nodes):
            outbound = torch.zeros(
                self.num_envs, device=self.device, dtype=self.dtype
            )
            for route_index in self._outgoing.get(node, ()):
                outbound = outbound + orders[:, route_index]
            operating = operating + (
                outbound
                / self._producer_yield[producer_index]
                * self._producer_operating_cost[producer_index]
            )
        holding = (available_end * self._inventory_holding[None, :]).sum(dim=1)
        holding = holding + (
            operating_pipeline * self._pipeline_holding[None, :]
        ).sum(dim=1)
        backlog_charge = (
            self.threshold(self.backlog) * self._backlog_penalty[None, :]
        ).sum(dim=1)
        backlog_charge = torch.where(issue >= 1, backlog_charge, 0)
        newly_fulfilled = (sales - self.backlog).clamp_min(0)
        unmet_demand = (demand - newly_fulfilled).clamp_min(0).sum(dim=1)
        terminal = period >= self.horizon
        terminal_stock = next_inventory.sum(dim=1) + new_pipeline.sum(dim=(1, 2))
        surplus_charge = torch.where(
            terminal,
            terminal_stock * self.surplus_charge,
            torch.zeros_like(terminal_stock),
        )
        reward = (
            shipment_revenue
            + sales_revenue
            - procurement
            - operating
            - holding
            - backlog_charge
            - surplus_charge
        )

        next_forecast = self._public_demand_window(self._window_for_issue(period))
        observation_cost = self._observation_cost(
            next_inventory,
            new_pipeline,
            sales,
            next_backlog,
            next_forecast,
            available_end,
        )

        batch = torch.arange(self.num_envs, device=self.device)
        safe_period = period.clamp(max=self.horizon)
        self.orders = self.orders.scatter(
            1,
            safe_period[:, None, None].expand(-1, 1, self.num_routes),
            orders[:, None, :],
        )
        self.inventory_history = self.inventory_history.scatter(
            1,
            safe_period[:, None, None].expand(-1, 1, self.num_nodes),
            next_inventory[:, None, :],
        )
        self.pipeline_history = self.pipeline_history.scatter(
            1,
            safe_period[:, None, None].expand(-1, 1, self.num_routes),
            new_pipeline.sum(dim=2)[:, None, :],
        )
        self.sales_history = self.sales_history.scatter(
            1,
            safe_period[:, None, None].expand(-1, 1, self.num_retailer_routes),
            sales[:, None, :],
        )
        safe_backlog_period = (period + 1).clamp(max=self.horizon + 1)
        self.backlog_history = self.backlog_history.scatter(
            1,
            safe_backlog_period[:, None, None].expand(
                -1, 1, self.num_retailer_routes
            ),
            next_backlog[:, None, :],
        )
        self.operating_end_inventory = self.operating_end_inventory.scatter(
            1,
            safe_period[:, None, None].expand(-1, 1, self.num_nodes),
            available_end[:, None, :],
        )
        self.operating_end_pipeline = self.operating_end_pipeline.scatter(
            1,
            safe_period[:, None, None].expand(-1, 1, self.num_routes),
            operating_pipeline[:, None, :],
        )
        self.inventory = next_inventory
        self.pipeline = new_pipeline
        self.sales = sales
        self.backlog = next_backlog
        self._record_operating_metrics(
            unmet_demand=unmet_demand,
            surplus_charge=surplus_charge,
        )
        cost = action_cost + observation_cost
        return reward, cost

    def observe(self) -> torch.Tensor:
        public = self._public_demand_window(self.window())
        flat, _pipe, _sales, _demand = self._observation_parts(
            self.inventory,
            self.pipeline,
            self.sales,
            self.backlog,
            public,
        )
        return flat

    def policy_view(self, index: int = 0) -> SimpleNamespace:
        view = self._base_policy_view(index)
        time_index = int(self.time[index].detach().cpu().item())
        inventory = self.inventory[index].detach().cpu().numpy().copy()
        pipeline = self.pipeline[index].detach().cpu().numpy().copy()
        sales = self.sales[index].detach().cpu().numpy().copy()
        backlog = self.backlog[index].detach().cpu().numpy().copy()
        public = self._public_demand_window(self.window())[index].detach().cpu().numpy()
        orders = self.orders[index].detach().cpu().numpy().copy()
        inventory_history = self.inventory_history[index].detach().cpu().numpy().copy()
        pipeline_history = self.pipeline_history[index].detach().cpu().numpy().copy()
        sales_history = self.sales_history[index].detach().cpu().numpy().copy()
        backlog_history = self.backlog_history[index].detach().cpu().numpy().copy()
        operating_end_inventory = (
            self.operating_end_inventory[index].detach().cpu().numpy().copy()
        )
        operating_end_pipeline = (
            self.operating_end_pipeline[index].detach().cpu().numpy().copy()
        )

        state = {
            "on_hand_inventory": {
                node: float(inventory[node_index])
                for node_index, node in enumerate(self.main_nodes)
            },
            "pipeline_inventory": {
                route: [
                    float(pipeline[route_index, slot])
                    for slot in range(lead)
                ]
                for route_index, (route, lead) in enumerate(
                    zip(self.reordering_routes, self._lead_times)
                )
            },
            "sales": {
                route: float(sales[route_index])
                for route_index, route in enumerate(self.retailer_routes)
            },
            "backlog": {
                route: float(backlog[route_index])
                for route_index, route in enumerate(self.retailer_routes)
            },
            "demand_window": {
                route: [
                    float(public[route_index, offset])
                    for offset in range(self.lookahead_horizon)
                ]
                for route_index, route in enumerate(self.retailer_routes)
            },
            "t": time_index,
        }
        view.t = time_index
        view.state = state
        view.I = inventory_history
        view.Tt = {
            route: pipeline_history[:, route_index].copy()
            for route_index, route in enumerate(self.reordering_routes)
        }
        view.R = {
            route: orders[:, route_index].copy()
            for route_index, route in enumerate(self.reordering_routes)
        }
        receipts: dict[tuple[int, int], np.ndarray] = {}
        for route_index, (route, lead) in enumerate(
            zip(self.reordering_routes, self._lead_times)
        ):
            realized = np.zeros(self.horizon + 1, dtype=orders.dtype)
            if lead == 0:
                realized[: time_index + 1] = orders[: time_index + 1, route_index]
            elif time_index >= lead + 1:
                realized[lead + 1 : time_index + 1] = orders[
                    1 : time_index + 1 - lead, route_index
                ]
            receipts[route] = realized
        view.Rp = receipts
        view.Ss = {
            route: sales_history[:, route_index].copy()
            for route_index, route in enumerate(self.retailer_routes)
        }
        view.Bb = {
            route: backlog_history[:, route_index].copy()
            for route_index, route in enumerate(self.retailer_routes)
        }
        realized_demand = (
            self.truth[index, :time_index]
            .index_select(1, self._demand_channel_indices)
            .detach()
            .cpu()
            .numpy()
        )
        view.Dd = {
            route: np.pad(
                np.concatenate(
                    (
                        np.zeros(1, dtype=inventory.dtype),
                        realized_demand[:, route_index].astype(inventory.dtype),
                    )
                ),
                (0, self.horizon - time_index),
            )
            for route_index, route in enumerate(self.retailer_routes)
        }
        view._operating_end_inventory = operating_end_inventory
        view._operating_end_pipeline = {
            route: operating_end_pipeline[:, route_index].copy()
            for route_index, route in enumerate(self.reordering_routes)
        }
        view.demand = {
            route: [
                0.0
                if period < time_index
                else (
                    float(public[route_index, period - time_index])
                    if period - time_index < self.lookahead_horizon
                    else 0.0
                )
                for period in range(self.horizon)
            ]
            for route_index, route in enumerate(self.retailer_routes)
        }
        view.exogenous_data = None
        view.t = time_index
        view.state["t"] = time_index
        view.T = self.horizon
        return view
