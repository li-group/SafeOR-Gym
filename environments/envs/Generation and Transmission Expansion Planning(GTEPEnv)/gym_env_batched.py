"""Pure-Torch batched transitions for the GTEP native environment."""

from __future__ import annotations

from typing import Any

import torch

from environments.batched_native import BatchedNativeEnv
from environments.penalties import ENERGY_ROUNDOFF_ATOL


class BatchedEnv(BatchedNativeEnv):
    """Vectorized generator, transmission, and demand-shortfall dynamics."""

    family = "gtep"

    def _compile(self, native: Any) -> None:
        self.T = int(native.T)
        self._surplus_charge_rate = float(native.surplus_charge)
        self.window_len = int(native.window_len)
        self.generators = tuple(native.generators)
        self.regions = tuple(native.regions)
        self.transmission_lines = tuple(native.transmission_lines)
        self._num_generators = len(self.generators)
        self._num_regions = len(self.regions)
        self._num_lines = len(self.transmission_lines)
        self._gen_keys = tuple(
            (generator, region)
            for generator in self.generators
            for region in self.regions
        )
        self._action_low = self.tensor(native.action_low)
        self._action_high = self.tensor(native.action_high)
        self._max_generators = self.tensor(
            [native.maxgen[g][r] for g, r in self._gen_keys]
        ).reshape(self._num_generators, self._num_regions)
        self._generator_capacity = self.tensor(
            [native.gencap[g] for g in self.generators]
        )[:, None].expand(self._num_generators, self._num_regions)
        self._generator_install_cost = self.tensor(
            [native.installcost["generators"][g] for g, _r in self._gen_keys]
        ).reshape(self._num_generators, self._num_regions)
        self._line_install_cost = self.tensor(
            [native.installcost["transmission"][line] for line in self.transmission_lines]
        )
        self._quadratic_penalty = float(native.D)
        self._fixed_penalty = float(native.P)
        self._flow_zero_tolerance = float(native.eps)
        demand_names = tuple(f"demand.region.{region}" for region in self.regions)
        self._demand_columns = [self.channel_names.index(name) for name in demand_names]
        self._demand_index = torch.as_tensor(
            self._demand_columns, device=self.device, dtype=torch.long
        )

        # Match native powflow_tup construction, including ordered dict
        # overwrites when a configuration lists both orientations of a line.
        flow_terms: dict[tuple[str, ...], tuple[int, float]] = {}
        for line_index, line in enumerate(self.transmission_lines):
            flow_terms[tuple(str(line).split("_"))] = (line_index, 1.0)
        for line_index, line in enumerate(self.transmission_lines):
            key = tuple(str(line).split("_"))
            flow_terms[tuple(reversed(key))] = (line_index, -1.0)
        region_index = {region: index for index, region in enumerate(self.regions)}
        incoming = torch.zeros(
            (self._num_regions, self._num_lines),
            device=self.device,
            dtype=self.dtype,
        )
        for key, (line_index, sign) in flow_terms.items():
            if len(key) > 1 and key[1] in region_index:
                incoming[region_index[key[1]], line_index] += sign
        self._incoming_flow = incoming

        initial_gen = self.tensor(
            [native.state["num_gen"][key] for key in self._gen_keys]
        ).reshape(self._num_generators, self._num_regions)
        initial_lines = self.tensor(
            [native.state["num_tl"][line] for line in self.transmission_lines]
        )
        self.register_state(
            num_gen=self.expand(initial_gen),
            num_tl=self.expand(initial_lines),
        )

    def _transition(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scaled = action.clamp(-1.0, 1.0)
        physical = (
            0.5 * (scaled + 1.0) * (self._action_high - self._action_low)
            + self._action_low
        )
        split = self._num_generators * self._num_regions
        requested_gen = torch.round(physical[:, :split]).reshape(
            self.num_envs, self._num_generators, self._num_regions
        )
        requested_flow = physical[:, split:]
        requested_flow = torch.where(
            requested_flow.abs() <= self._flow_zero_tolerance,
            torch.zeros_like(requested_flow),
            requested_flow,
        )
        excess = (requested_gen + self.num_gen - self._max_generators).clamp_min(0)
        gated_excess = self.threshold(excess)
        bound_cost = (
            self._quadratic_penalty * gated_excess.square()
            + self._fixed_penalty * (gated_excess > 0).to(self.dtype)
        ).sum(dim=(1, 2))
        repaired_gen = torch.minimum(
            requested_gen, self._max_generators - self.num_gen
        )
        built_now = (requested_flow != 0) & (self.num_tl == 0)
        reward = -(
            repaired_gen * self._generator_install_cost
        ).sum(dim=(1, 2))
        reward -= (
            built_now.to(self.dtype) * self._line_install_cost
        ).sum(dim=1)

        next_num_gen = self.num_gen + repaired_gen
        availability = (next_num_gen * self._generator_capacity).sum(dim=1)
        availability += torch.matmul(requested_flow, self._incoming_flow.T)
        demand = self.current_external().index_select(
            1, self._demand_index
        )
        shortfall = (demand - availability).clamp_min(0)
        shortfall = torch.where(shortfall > ENERGY_ROUNDOFF_ATOL, shortfall, 0.0)
        surplus_capacity = (availability - demand).clamp_min(0)
        surplus_charge = self._surplus_charge_rate * surplus_capacity.sum(dim=1)
        gated_shortfall = self.threshold(shortfall)
        demand_cost = (
            self._quadratic_penalty * gated_shortfall.square()
            + self._fixed_penalty * (gated_shortfall > 0).to(self.dtype)
        ).sum(dim=1)

        self.num_gen = next_num_gen
        self.num_tl = torch.where(
            built_now, torch.ones_like(self.num_tl), self.num_tl
        )
        reward -= surplus_charge
        self._record_operating_metrics(
            unmet_demand=shortfall.sum(dim=1),
            surplus_charge=surplus_charge,
            unused_available_capacity=surplus_capacity.sum(dim=1),
        )
        return reward, bound_cost + demand_cost

    def observe(self) -> torch.Tensor:
        forecast = self.window().index_select(
            2, self._demand_index
        )
        forecast = forecast.transpose(1, 2).reshape(
            self.num_envs, self._num_regions * self.window_len
        )
        return torch.cat(
            (
                self.num_gen.reshape(self.num_envs, -1),
                self.num_tl,
                forecast,
                self.time.to(self.dtype).unsqueeze(1),
            ),
            dim=1,
        )

    def policy_view(self, index: int = 0):
        """Return a CPU-only optimizer view of one lane's current native state."""
        view = self._base_policy_view(index)
        # Optimizers receive the explicit public window and structural model
        # data, not the native prototype's full realized demand profile.
        for name in (
            "actual_truth",
            "demand",
            "exogenous",
            "forecast_model",
            "config_file",
            "env_config",
            "config_data",
            "_config_document",
            "max_demand_value",
        ):
            vars(view).pop(name, None)
        gen = self.num_gen[index].detach().cpu().numpy()
        lines = self.num_tl[index].detach().cpu().numpy()
        windows = self.window()[index].detach().cpu().numpy()
        time_index = int(self.time[index].item())
        view.t = time_index
        view.state = {
            "num_gen": {
                (generator, region): int(gen[g_index, r_index])
                for g_index, generator in enumerate(self.generators)
                for r_index, region in enumerate(self.regions)
            },
            "num_tl": {
                line: int(lines[line_index])
                for line_index, line in enumerate(self.transmission_lines)
            },
            "Dem": {
                (region, lead): float(windows[lead, self._demand_columns[r_index]])
                for r_index, region in enumerate(self.regions)
                for lead in range(self.window_len)
            },
            "t": time_index,
        }
        view.flatt_state = self.observe()[index].detach().cpu().numpy().copy()
        view.reward = float(self._last_reward[index].item())
        view.cost = float(self._last_cost[index].item())
        view.terminated = time_index >= self.T
        view.truncated = False
        return view
