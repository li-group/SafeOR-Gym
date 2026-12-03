"""Pure-Torch batched kernel for native GASU production and maintenance."""
from __future__ import annotations

from typing import Any

import torch

from environments.batched_native import BatchedNativeEnv


class BatchedEnv(BatchedNativeEnv):
    """Batched compressor scheduling with the native penalty/repair ordering."""

    family = "gasu"

    def _compile(self, native: Any) -> None:
        self._benchmark_mode = bool(native._benchmark_mode)
        self.compressor_ids = tuple(native.compressors)
        compressors = [native.compressors[name] for name in self.compressor_ids]
        self.compressor_count = len(compressors)
        self._demand_index = self.channel_names.index("demand")
        self._price_index = self.channel_names.index("price")

        self._capacity = self.tensor(
            [comp.capacity for comp in compressors], dtype=torch.float32
        )
        self._specific_energy = self.tensor(
            [comp.specific_energy for comp in compressors], dtype=torch.float32
        )
        self._mttf = self.tensor(
            [comp.mttf for comp in compressors], dtype=torch.float32
        )
        self._mttr = self.tensor(
            [comp.mttr for comp in compressors], dtype=torch.float32
        )
        self._mntr = self.tensor(
            [comp.mntr for comp in compressors], dtype=torch.float32
        )
        self._max_purchase_quantity = float(native.max_purchase_quantity)
        self._external_purchase_price = float(native.external_purchase_price)
        self.surplus_charge = float(native.surplus_charge)
        self._penalty_maint_duration = float(native.Penalty_maint_duration)
        self._penalty_maint_failure = float(native.Penalty_maint_failure_time)
        self._penalty_early_maintenance = float(native.Penalty_early_maint)
        self._penalty_ramp = float(native.Penalty_ramp)
        self._penalty_demand = float(native.Penalty_demand)

        self.register_state(
            TLCM=self.expand(native.state["TLCM"], dtype=torch.float32),
            TSLM=self.expand(native.state["TSLM"], dtype=torch.float32),
            CDM=self.expand(native.state["CDM"], dtype=torch.float32),
        )

    def _transition(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = self.compressor_count
        clipped = action.to(torch.float32).clamp(0.0, 1.0)
        maintenance = torch.round(clipped[:, :n])
        production_rate = clipped[:, n : 2 * n]
        purchase_fraction = clipped[:, -1]

        external = self.current_external()
        demand = external[:, self._demand_index]
        price = external[:, self._price_index]
        production_quantity = production_rate * self._capacity
        operating_cost = (
            (production_rate * self._capacity * self._specific_energy).sum(dim=-1)
            * price
            + purchase_fraction
            * self._max_purchase_quantity
            * self._external_purchase_price
        )

        # Native safety costs use the clipped, rounded raw action. The repaired
        # action below affects only next compressor health, never these costs.
        duration_case_1 = (maintenance != 1.0) & (self.TLCM > 0.0)
        duration_case_2 = (maintenance == 1.0) & (self.TLCM == 0.0) & (self.TSLM == 0.0)
        duration_case_3 = (maintenance == 1.0) & (self.TLCM < 0.0)
        duration_gate_1 = duration_case_1 & (self.threshold(self.TLCM) > 0.0)
        duration_gate_2 = duration_case_2 & (
            self.threshold(torch.ones_like(self.TLCM)) > 0.0
        )
        duration_gate_3 = duration_case_3 & (self.threshold(-self.TLCM) > 0.0)
        tlcm64 = self.TLCM.to(torch.float64)
        zero64 = torch.zeros_like(tlcm64)
        duration_violation = (
            duration_gate_1.to(torch.float64)
            * self._penalty_maint_duration
            * torch.exp(torch.where(duration_gate_1, tlcm64, zero64))
        )
        duration_violation += (
            duration_gate_2.to(torch.float64)
            * self._penalty_maint_duration
            * torch.exp(torch.where(duration_gate_2, tlcm64, zero64))
        )
        duration_violation += (
            duration_gate_3.to(torch.float64)
            * self._penalty_maint_duration
            * torch.exp(torch.where(duration_gate_3, -tlcm64, zero64))
        )
        duration_cost = duration_violation.sum(dim=-1)

        failure_severity = torch.where(
            self.TSLM == self._mttf,
            torch.ones_like(self.TSLM),
            torch.where(self.TSLM > self._mttf, self.TSLM - self._mttf, 0.0),
        )
        failure_cost = (
            (maintenance == 0.0).to(torch.float32)
            * (self.threshold(failure_severity) > 0.0).to(torch.float32)
            * self._penalty_maint_failure
            * failure_severity
        ).sum(dim=-1)

        early = (
            (maintenance == 1.0) & (self.CDM == 0.0) & (self.TLCM == 0.0)
        )
        early_cost = (
            early.to(torch.float32)
            * (self.threshold(self.TSLM) > 0.0).to(torch.float32)
            * self._penalty_early_maintenance
            * self.TSLM
        ).sum(dim=-1)

        ramp_severity = self.threshold(production_quantity)
        ramp_cost = (
            (maintenance == 1.0).to(torch.float32)
            * self._penalty_ramp
            * ramp_severity
            / 10.0
        ).sum(dim=-1)

        total_supply = production_quantity.sum(dim=-1) + purchase_fraction * self._max_purchase_quantity
        demand_cost = self._penalty_demand * self.threshold(
            (demand - total_supply).abs()
        )
        # Keep the native math.exp penalty in double precision internally; the
        # shared base applies its configured output dtype after this transition.
        cost = (
            duration_cost
            + failure_cost.to(torch.float64)
            + early_cost.to(torch.float64)
            + ramp_cost.to(torch.float64)
            + demand_cost.to(torch.float64)
        )

        # Mirror GASU.sanitize_action's ordered physical repair.
        mandatory_mttf = (self.TSLM >= self._mttf) & (maintenance != 1.0)
        maintenance = torch.where(mandatory_mttf, 1.0, maintenance)
        production_rate = torch.where(mandatory_mttf, 0.0, production_rate)
        producing_during_maintenance = (maintenance == 1.0) & (production_rate > 0.0)
        production_rate = torch.where(producing_during_maintenance, 0.0, production_rate)
        unavailable_for_maintenance = (self.CDM == 0.0) & (maintenance == 1.0)
        maintenance = torch.where(unavailable_for_maintenance, 0.0, maintenance)
        continue_maintenance = (self.TLCM > 0.0) & (maintenance != 1.0)
        maintenance = torch.where(continue_maintenance, 1.0, maintenance)
        production_rate = torch.where(continue_maintenance, 0.0, production_rate)

        # Delivery, operating cost, and the native demand penalty all use the
        # submitted rates before the sanitizer updates next-period health.
        unmet_demand = (demand - total_supply).clamp_min(0.0)
        surplus_charge = (
            (total_supply - demand).clamp_min(0.0).to(torch.float64)
            * float(self.surplus_charge)
        )

        starting_maintenance = (maintenance == 1.0) & (self.CDM > 0.0)
        continuing_maintenance = (maintenance == 1.0) & (self.CDM == 0.0)
        next_tlcm = torch.where(
            starting_maintenance,
            self._mttr - 1.0,
            torch.where(continuing_maintenance, self.TLCM - 1.0, self.TLCM),
        )
        next_tslm = torch.where(maintenance == 1.0, 0.0, self.TSLM + 1.0)
        next_cdm = (next_tslm >= self._mntr).to(torch.float32)
        self.TLCM, self.TSLM, self.CDM = next_tlcm, next_tslm, next_cdm
        reward = -operating_cost - surplus_charge.to(torch.float32)
        self._record_operating_metrics(
            unmet_demand=unmet_demand,
            surplus_charge=surplus_charge,
        )
        return reward, cost

    def observe(self) -> torch.Tensor:
        window = self.window()
        return torch.cat(
            (
                window[:, :, self._demand_index],
                window[:, :, self._price_index],
                self.TLCM,
                self.TSLM,
                self.CDM,
            ),
            dim=-1,
        ).to(self.dtype)

    def policy_view(self, index: int = 0):
        view = self._base_policy_view(index)
        time_index = int(self.time[index].detach().cpu().item())
        window = self.window()[index].detach().cpu().numpy().copy()
        tlcm = self.TLCM[index].detach().cpu().numpy().copy()
        tslm = self.TSLM[index].detach().cpu().numpy().copy()
        cdm = self.CDM[index].detach().cpu().numpy().astype("int32", copy=True)
        demand = window[:, self._demand_index].copy()
        prices = window[:, self._price_index].copy()
        view.current_day = time_index
        view.t = time_index
        view.TLCM, view.TSLM, view.CDM = tlcm, tslm, cdm
        view.state_demand, view.state_price = demand.copy(), prices.copy()
        view.state = {
            "demand": demand.copy(),
            "electricity_price": prices.copy(),
            "TLCM": tlcm.copy(),
            "TSLM": tslm.copy(),
            "CDM": cdm.copy(),
        }
        view.flatt_state = self.observe()[index].detach().cpu().numpy().copy()
        view.terminated = time_index >= self.horizon
        view.truncated = False

        for compressor_index, compressor_id in enumerate(self.compressor_ids):
            comp = view.compressors[compressor_id]
            comp.TLCM = int(tlcm[compressor_index])
            comp.TSLM = float(tslm[compressor_index])
            comp.CDM = int(cdm[compressor_index])
            comp.mttf = int(self._mttf[compressor_index].detach().cpu().item())

        def compressor_info():
            return {
                compressor_id: {
                    "comp_id": compressor_id,
                    "capacity": float(view.compressors[compressor_id].capacity),
                    "specific_energy": float(view.compressors[compressor_id].specific_energy),
                    "mttf": int(view.compressors[compressor_id].mttf),
                    "mttr": int(view.compressors[compressor_id].mttr),
                    "mntr": int(view.compressors[compressor_id].mntr),
                    "TLCM": int(view.compressors[compressor_id].TLCM),
                    "TSLM": float(view.compressors[compressor_id].TSLM),
                    "CDM": int(view.compressors[compressor_id].CDM),
                }
                for compressor_id in self.compressor_ids
            }

        view.compressor_info = compressor_info
        for name in (
            "_episode_exogenous", "_episode_demand_profile",
            "_episode_price_profile", "_configured_demand_profile",
            "_configured_price_profile", "_benchmark_forecast_cache",
            "demand_array", "price_array", "config_data",
        ):
            view.__dict__.pop(name, None)
        if hasattr(view, "benchmark_config"):
            benchmark = dict(view.benchmark_config)
            benchmark.pop("demand_profile", None)
            benchmark.pop("price_profile", None)
            view.benchmark_config = benchmark
        return view


BatchedGASUEnv = BatchedEnv

__all__ = ["BatchedEnv", "BatchedGASUEnv"]
