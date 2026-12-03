"""Physical MAXFLOW regressions for the native blending optimizer."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from algorithms.environment_assets import load_environment_module
from algorithms.optimization_agents.blending_agent import _extract_blending_action


_FLOW_CASES = (
    (
        "source_blend",
        "source_blend_flow",
        "source_blend_bin",
        "material_balance_rule0_1",
        "material_balance_rule4_1",
        ("s1", "b1"),
        ("s1", "b2"),
    ),
    (
        "blend_blend",
        "blend_blend_flow",
        "blend_blend_bin",
        "material_balance_rule0_3",
        "material_balance_rule4_2",
        ("b1", "b2"),
        ("b2", "b1"),
    ),
    (
        "blend_demand",
        "blend_demand_flow",
        "blend_demand_bin",
        "material_balance_rule0_2",
        "material_balance_rule4_3",
        ("b1", "p1"),
        ("b1", "p2"),
    ),
)


def _model_environment(max_flow: float) -> SimpleNamespace:
    return SimpleNamespace(
        MAXFLOW=max_flow,
        T=1,
        window_len=1,
        alpha=0.0,
        beta=0.0,
        tau0={"s1": {"0": 1.0}},
        delta0={"p1": {"0": 1.0}, "p2": {"0": 1.0}},
        sigma={"s1": {"q": 0.5}},
        sigma_ub={"p1": {"q": 1.0}, "p2": {"q": 1.0}},
        sigma_lb={"p1": {"q": 0.0}, "p2": {"q": 0.0}},
        s_inv_lb={"s1": 0.0},
        s_inv_ub={"s1": 2.0},
        d_inv_lb={"p1": 0.0, "p2": 0.0},
        d_inv_ub={"p1": 2.0, "p2": 2.0},
        betaT_d={"p1": 1.0, "p2": 1.0},
        betaT_s={"s1": 0.0},
        b_inv_ub={"b1": 2.0, "b2": 2.0},
        b_inv_lb={"b1": 0.0, "b2": 0.0},
        properties=["q"],
        action_sample={},
        connections={
            "source_blend": {"s1": ["b1"]},
            "blend_blend": {"b1": ["b2"], "b2": []},
            "blend_demand": {"b1": ["p1"], "b2": ["p2"]},
        },
    )


def _build_model(max_flow: float):
    pytest.importorskip("pyomo.environ")
    module = load_environment_module(
        "blending", "full_space_opt.py", "_safeor_blending_full_space_opt"
    )
    return module.build_optimization_model(_model_environment(max_flow))


def _linear_coefficient(constraint, variable, pyo) -> float:
    from pyomo.repn import generate_standard_repn

    representation = generate_standard_repn(constraint.body)
    return sum(
        pyo.value(coefficient)
        for candidate, coefficient in zip(
            representation.linear_vars, representation.linear_coefs
        )
        if candidate is variable
    )


@pytest.mark.parametrize("max_flow", [0.0, 2.5, 11.0])
def test_all_blending_flow_families_use_physical_maxflow_on_every_arc(max_flow):
    pyo = pytest.importorskip("pyomo.environ")
    model = _build_model(max_flow)

    assert pyo.value(model.max_flow) == pytest.approx(max_flow)

    for (
        _flow_type,
        flow_component_name,
        activation_component_name,
        disconnected_rule_name,
        activation_rule_name,
        connected_arc,
        disconnected_arc,
    ) in _FLOW_CASES:
        flows = getattr(model, flow_component_name)
        activations = getattr(model, activation_component_name)

        for flow in flows.values():
            assert pyo.value(flow.lb) == pytest.approx(0.0)
            assert pyo.value(flow.ub) == pytest.approx(max_flow)

        disconnected = getattr(model, disconnected_rule_name)[
            (*disconnected_arc, 1)
        ]
        assert pyo.value(disconnected.lower) == pytest.approx(0.0)
        assert pyo.value(disconnected.upper) == pytest.approx(0.0)

        connected_index = (*connected_arc, 1)
        flow = flows[connected_index]
        activation = activations[connected_index]
        activation_constraint = getattr(model, activation_rule_name)[
            connected_index
        ]
        assert _linear_coefficient(activation_constraint, flow, pyo) == pytest.approx(
            1.0
        )
        assert _linear_coefficient(
            activation_constraint, activation, pyo
        ) == pytest.approx(-max_flow)

    # MAXFLOW is physical; the separate quality big-M remains the existing 90.
    quality_constraint = model.material_balance_rule7_1["q", "p1", "b1", 1]
    quality_activation = model.blend_demand_bin["b1", "p1", 1]
    assert _linear_coefficient(
        quality_constraint, quality_activation, pyo
    ) == pytest.approx(90.0)


@pytest.mark.parametrize("max_flow", [-1.0, float("inf"), float("nan")])
def test_builder_rejects_negative_or_nonfinite_maxflow(max_flow):
    pytest.importorskip("pyomo.environ")

    with pytest.raises((TypeError, ValueError)):
        _build_model(max_flow)


class _IndexedValues:
    def __init__(self, values):
        self._values = {
            index: SimpleNamespace(value=value) for index, value in values.items()
        }

    def __getitem__(self, index):
        return self._values[index]


def _extractor_inputs(flow_type: str, flow_value: float):
    arcs = {
        "source_blend": ("s", "b"),
        "blend_blend": ("b", "b"),
        "blend_demand": ("b", "d"),
    }
    flow_components = {
        "source_blend": "source_blend_flow",
        "blend_blend": "blend_blend_flow",
        "blend_demand": "blend_demand_flow",
    }
    flow_values = {
        flow_components[name]: {(*arc, 1): 0.0} for name, arc in arcs.items()
    }
    flow_values[flow_components[flow_type]][(*arcs[flow_type], 1)] = flow_value
    model = SimpleNamespace(
        sources=["s"],
        blenders=["b"],
        demands=["d"],
        source_blend_flow=_IndexedValues(flow_values["source_blend_flow"]),
        blend_blend_flow=_IndexedValues(flow_values["blend_blend_flow"]),
        blend_demand_flow=_IndexedValues(flow_values["blend_demand_flow"]),
        offer_bought=_IndexedValues({("s", 1): 0.0}),
        demand_sold=_IndexedValues({("d", 1): 0.0}),
    )
    env = SimpleNamespace(
        MAXFLOW=4.0,
        connections={
            "source_blend": {"s": ["b"]},
            "blend_blend": {"b": ["b"]},
            "blend_demand": {"b": ["d"]},
        },
        state={
            "sources_avail": {"s": {"0": 5.0}},
            "demands_avail": {"d": {"0": 6.0}},
        },
        mapping_act=[(0, [flow_type, *arcs[flow_type]])],
    )
    return model, env


@pytest.mark.parametrize(
    "flow_type", ["source_blend", "blend_blend", "blend_demand"]
)
@pytest.mark.parametrize(
    ("flow_value", "should_reject"),
    [
        (-0.1, True),
        (4.1, True),
        (-1e-6, False),
        (4.0 + 1e-6, False),
    ],
)
def test_extractor_rejects_material_flow_violations_and_tolerates_small_noise(
    flow_type, flow_value, should_reject
):
    model, env = _extractor_inputs(flow_type, flow_value)

    if should_reject:
        with pytest.raises(ValueError) as error:
            _extract_blending_action(model, env)
        assert "physical bounds" in str(error.value).lower()
        return

    action = _extract_blending_action(model, env)
    assert action.shape == (1,)
    assert np.isfinite(action).all()
    assert action[0] == pytest.approx(-1.0 if flow_value < 0 else 1.0)
