"""Pure-Torch batched kernel for the native ASU scheduling environment."""
from __future__ import annotations

from typing import Any

import torch

from environments.batched_native import BatchedNativeEnv


class BatchedEnv(BatchedNativeEnv):
    """Batched ASU simulation with native action, shipment, and cost semantics."""

    family = "asu"

    def _compile(self, native: Any) -> None:
        self._benchmark_mode = bool(native._benchmark_mode)
        self.products = tuple(native.products)
        self.product_count = len(self.products)
        self._price_index = self.channel_names.index("price")
        names = {name: i for i, name in enumerate(self.channel_names)}
        demand_columns = []
        for product in self.products:
            key = f"demand.{product}"
            if key not in names:
                raise ValueError(f"ASU public forecast is missing channel {key!r}")
            demand_columns.append(names[key])
        self._demand_indices_cpu = tuple(demand_columns)
        self._demand_indices = torch.tensor(
            demand_columns, device=self.device, dtype=torch.long
        )
        self._extreme_points = self.tensor(
            native.extreme_points_liqp, dtype=torch.float32
        )
        self._inventory_limit = self.tensor(
            native.iv_high,
            dtype=torch.float32,
        )
        self._fixed_cost = float(native.fixed_cost)
        self._unit_prod_cost = float(native.unit_prod_cost)
        self.surplus_charge = float(native.surplus_charge)
        self._inventory_penalty = float(native.Penalty_inventory)
        self._demand_penalty = float(native.Penalty_demand)
        self._initial_inventory = self.tensor(native.IV, dtype=torch.float32)
        self.register_state(IV=self.expand(self._initial_inventory, dtype=torch.float32))

    def _transition(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Native ASU actions are convex-hull weights clipped to [0, 1], then
        # normalized only when their sum is positive.
        weights = action.to(torch.float32).clamp(0.0, 1.0)
        total_weight = weights.sum(dim=-1, keepdim=True)
        normalized = torch.where(
            total_weight > 0.0,
            weights / total_weight.clamp_min(torch.finfo(torch.float32).tiny),
            torch.zeros_like(weights),
        )
        production = normalized @ self._extreme_points
        external = self.current_external()
        price = external[:, self._price_index]
        production_cost = (
            production.sum(dim=-1) * self._unit_prod_cost
            + (total_weight[:, 0] > 0.0).to(torch.float32) * self._fixed_cost
        ) * price

        demand = external.index_select(1, self._demand_indices)
        ship_now = (
            torch.ones_like(self.time, dtype=torch.bool)
            if self._benchmark_mode
            else self.time.remainder(24) == 23
        )
        available_inventory = self.IV + production
        shipped = torch.minimum(demand, available_inventory)
        next_inventory_unclipped = torch.where(
            ship_now[:, None], available_inventory - shipped, available_inventory
        )
        demand_shortfall = self.threshold(demand - shipped).sum(dim=-1)
        unmet_demand = torch.where(
            ship_now, (demand - shipped).clamp_min(0.0).sum(dim=-1), 0.0
        )
        demand_cost = (
            ship_now.to(torch.float32) * self._demand_penalty * demand_shortfall
        )

        inventory_excess = self.threshold(next_inventory_unclipped - self._inventory_limit)
        large_excess = inventory_excess.sum(dim=-1) > 10000.0
        inventory_excess = torch.where(
            large_excess[:, None], inventory_excess / 5.0, inventory_excess
        )
        inventory_cost = self._inventory_penalty * inventory_excess.sum(dim=-1)

        # The legacy sanitizer clamps the physical inventory after computing
        # its penalty; the reported operating reward remains unpenalized.
        self.IV = torch.minimum(next_inventory_unclipped, self._inventory_limit)
        terminal = self.time == self.horizon - 1
        surplus_charge = (
            terminal.to(torch.float64)
            * float(self.surplus_charge)
            * self.IV.clamp_min(0.0).to(torch.float64).sum(dim=-1)
        )
        reward = -production_cost - surplus_charge.to(torch.float32)
        self._record_operating_metrics(
            unmet_demand=unmet_demand,
            surplus_charge=surplus_charge,
        )
        return reward, inventory_cost + demand_cost

    def observe(self) -> torch.Tensor:
        window = self.window()
        prices = window[:, :, self._price_index]
        demands = window.index_select(2, self._demand_indices)
        demand_flat = demands.transpose(1, 2).reshape(self.num_envs, -1)
        return torch.cat((prices, demand_flat, self.IV), dim=-1).to(self.dtype)

    def policy_view(self, index: int = 0):
        view = self._base_policy_view(index)
        time_index = int(self.time[index].detach().cpu().item())
        window = self.window()[index].detach().cpu().numpy().copy()
        inventory = self.IV[index].detach().cpu().numpy().copy()
        prices = window[:, self._price_index].copy()
        demand = window[:, self._demand_indices_cpu].T.copy()
        view.current_hour = time_index if self._benchmark_mode else time_index % 24
        view.current_day = time_index if self._benchmark_mode else time_index // 24
        view.t = time_index
        view.IV = inventory
        view.electricity_prices = prices
        view.demand = demand
        view.demand_today = demand[:, 0].copy()
        view.state = {
            "electricity_prices": prices.copy(),
            "demand": demand.copy(),
            "IV": inventory.copy(),
        }
        view.flatt_state = self.observe()[index].detach().cpu().numpy().copy()
        view.terminated = time_index >= self.horizon
        view.truncated = False

        def get_state(mode: str):
            if mode == "dict":
                return view.state
            if mode == "flatt":
                return view.flatt_state
            if mode == "tensor":
                return torch.as_tensor(view.flatt_state, dtype=torch.float32)
            raise ValueError("Invalid mode. Choose from 'dict', 'flatt', or 'tensor'.")

        view._get_state = get_state

        if self._benchmark_mode:
            benchmark = dict(getattr(view, "benchmark_config", {}))
            benchmark["price_profile"] = prices.copy()
            benchmark["demand_profile"] = {
                product: demand[i].copy() for i, product in enumerate(self.products)
            }
            view.benchmark_config = benchmark
        for name in (
            "_episode_exogenous", "_benchmark_forecast_cache",
            "_configured_benchmark_prices", "_configured_benchmark_demand",
            "_benchmark_prices", "_benchmark_demand", "dict_demand",
            "dict_prices", "config_data",
        ):
            view.__dict__.pop(name, None)
        return view


BatchedASUEnv = BatchedEnv

__all__ = ["BatchedEnv", "BatchedASUEnv"]
