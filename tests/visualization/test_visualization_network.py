"""Focused, headless tests for the solver-free network renderers."""

import matplotlib

matplotlib.use("Agg")

from types import SimpleNamespace

import numpy as np

from visualization.network import plot_rtn, plot_stn, plot_supply_chain


def _supply_environment():
    return SimpleNamespace(
        t=2,
        T=2,
        main_nodes=[1, 2],
        raw_distributors=[3],
        num_markets=1,
        num_retailers=1,
        num_distributors=0,
        num_producers=0,
        num_raw_distributors=1,
        I=np.array([[4.0, 3.0], [5.0, 2.0], [6.0, 1.0]]),
        Tt={(2, 1): np.array([0.0, 2.0, 1.0])},
        demand={(1, 0): np.array([3.0, 4.0])},
        Dd={(1, 0): np.array([0.0, 3.0, 4.0])},
        Bb={(1, 0): np.array([0.0, 0.0, 1.0, 1.0])},
        j_out={"1": [0], "2": [1], "3": [2]},
        reward_history=np.array([1.0, 2.0]),
        cost_history=np.array([0.1, 0.2]),
    )


def _process_environment():
    return SimpleNamespace(
        t=1,
        T=3,
        resources=["raw", "intermediate", "product", "equipment"],
        pending_resources=["intermediate", "product", "equipment"],
        products=["product"],
        inventory=np.array([8.0, 2.0, 1.0, 3.0]),
        delayed_production_queue={2: [("product", 4.0)], 3: [("equipment", 1.0)]},
        demand={"product": [-1.0, -2.0, -3.0]},
        task_names=["make_product"],
        task_stoichs=[{"raw": -1.0, "product": 2.0}],
        task_equipments=[["equipment"]],
        max_tau=2,
        reward=-2.5,
        cost=0.5,
    )


def test_supply_renderer_accepts_environment_and_returns_all_axes():
    fig, axes = plot_supply_chain(_supply_environment())

    assert set(axes) == {"network", "inventory", "flow", "demand", "performance"}
    assert len(fig.axes) == 5
    assert len(axes["inventory"].lines) == 2
    assert len(axes["performance"].lines) == 2
    assert axes["network"].get_title() == "Supply-chain network"
    fig.canvas.draw()
    matplotlib.pyplot.close(fig)


def test_process_renderers_accept_state_trace_without_environment_imports():
    env = _process_environment()
    trace = {
        "states": [
            {
                "t": 0,
                "inventory": np.array([8.0, 2.0, 1.0, 3.0]),
                "pending_outputs": np.array([0.0, 2.0, 0.0, 0.0, 1.0, 0.0]),
                "demand": np.array([-1.0]),
            },
            {
                "t": 1,
                "inventory": np.array([7.0, 1.0, 1.0, 2.0]),
                "pending_outputs": np.array([0.0, 4.0, 1.0, 0.0, 0.0, 0.0]),
                "demand": np.array([-2.0]),
            },
        ],
        "rewards": [0.0, -2.5],
        "costs": [0.0, 0.5],
    }

    for renderer in (plot_rtn, plot_stn):
        fig, axes = renderer(env, trace)
        assert len(fig.axes) == 5
        assert axes["network"].get_title().endswith("process network")
        assert axes["inventory"].lines
        assert axes["flow"].lines
        assert axes["demand"].lines
        assert axes["performance"].lines
        fig.canvas.draw()
        matplotlib.pyplot.close(fig)


def test_state_mapping_is_supported_without_topology_or_metrics():
    state = {
        "t": 4,
        "on_hand_inventory": {"retailer": 6.0},
        "pipeline_inventory": {"route": [2.0, 1.0]},
        "demand_window": {"route": [3.0, 2.0]},
    }

    fig, axes = plot_supply_chain(state)

    assert len(fig.axes) == 5
    assert axes["inventory"].lines
    assert axes["flow"].lines
    assert axes["demand"].lines
    fig.canvas.draw()
    matplotlib.pyplot.close(fig)
