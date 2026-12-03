"""Binary commitment and conditional dispatch checks for unit commitment."""

import numpy as np
import pytest

from conftest import load_environment_module


def _uc_env(
    *,
    scale_action=False,
    p_min=0.0,
    p_max=10.0,
    p0=0.0,
    u0=0.0,
    u0_prev=None,
    ru=10.0,
    rd=10.0,
    su=10.0,
    sd=10.0,
    ut=1,
    dt=1,
    no_change_before_0=True,
    u0_seq=None,
    penalty_threshold=0.0,
):
    env_type = load_environment_module("UnitCommitment").UnitCommitmentMasterEnv
    if u0_prev is None:
        u0_prev = u0
    if u0_seq is None:
        u0_seq = {0: np.full(max(ut, dt) + 1, u0, dtype=np.float64)}
    return env_type(
        "UC-v0",
        T=2,
        num_gen=1,
        num_bus=1,
        num_line=0,
        gen_bus={0: 0},
        bus_gen={0: [0]},
        line_bus={},
        B=np.array([], dtype=np.float64),
        F_max=np.array([], dtype=np.float64),
        F_min=np.array([], dtype=np.float64),
        Pi_max=np.array([0.0]),
        Pi_min=np.array([0.0]),
        pi0=np.array([0.0]),
        loc=np.array([0.0]),
        scale=np.array([0.0]),
        deterministic_demand=np.zeros((2, 1), dtype=np.float64),
        model_type="deterministic",
        forecast_mode="deterministic",
        forecast_length=1,
        forecast_known_steps=1,
        forecast_noise_std=0.0,
        forecast_bias=0.0,
        P_max=np.array([p_max], dtype=np.float64),
        P_min=np.array([p_min], dtype=np.float64),
        a=np.array([0.0]),
        b=np.array([0.0]),
        c=np.array([0.0]),
        UT=np.array([ut]),
        DT=np.array([dt]),
        RU=np.array([ru], dtype=np.float64),
        RD=np.array([rd], dtype=np.float64),
        SU=np.array([su], dtype=np.float64),
        SD=np.array([sd], dtype=np.float64),
        hot_cost=np.array([0.0]),
        cold_cost=np.array([0.0]),
        cold_hrs=np.array([0]),
        C_SD=np.array([0.0]),
        C_LS=2.0,
        C_RP=3.0,
        R=0.0,
        scale_action=scale_action,
        no_change_before_0=no_change_before_0,
        u0_seq=u0_seq,
        u0_prev=np.array([u0_prev], dtype=np.float64),
        u0=np.array([u0], dtype=np.float64),
        p0_prev=np.array([p0], dtype=np.float64),
        p0=np.array([p0], dtype=np.float64),
        penalty_threshold=penalty_threshold,
        seed=1,
    )


def _step(env, commitment, power):
    return env.step(np.asarray([commitment, power], dtype=np.float32))


@pytest.mark.parametrize(
    "commitment,expected",
    [(0.0, 0), (0.2, 0), (0.49, 0), (0.5, 1), (0.8, 1), (1.0, 1)],
)
def test_unscaled_commitment_uses_half_threshold_and_stores_binary_state(
    commitment, expected
):
    env = _uc_env()

    _step(env, commitment, 2.0)

    assert env.u.tolist() == [expected]
    assert env.v.tolist() in ([0.0], [1.0])
    assert env.w.tolist() in ([0.0], [1.0])
    for history in (env.u_seq, env.v_seq, env.w_seq):
        for values in history.values():
            assert np.all((values == 0.0) | (values == 1.0))
    assert env.p[0] == pytest.approx(0.0 if expected == 0 else 2.0)


@pytest.mark.parametrize(
    "commitment,expected",
    [(-1.0, 0), (-0.2, 0), (0.0, 1), (0.2, 1), (0.8, 1), (1.0, 1)],
)
def test_scaled_commitment_keeps_normalized_zero_boundary(commitment, expected):
    env = _uc_env(scale_action=True)

    _step(env, commitment, -0.6)

    assert env.u.tolist() == [expected]
    assert env.u[0] in (0.0, 1.0)
    assert env.p[0] == pytest.approx(0.0 if expected == 0 else 2.0)


def test_capacity_is_conditional_on_commitment_and_clips_dispatch():
    env = _uc_env(p_min=3.0, p_max=10.0)

    _step(env, 1.0, 100.0)
    assert env.u.tolist() == [1.0]
    assert env.p[0] == pytest.approx(10.0)

    env = _uc_env(p_min=3.0, p_max=10.0)
    _step(env, 1.0, 0.0)
    assert env.u.tolist() == [1.0]
    assert env.p[0] == pytest.approx(3.0)

    env = _uc_env(p_min=3.0, p_max=10.0)
    _step(env, 0.0, 10.0)
    assert env.u.tolist() == [0.0]
    assert env.p[0] == pytest.approx(0.0)


def test_ramp_bounds_can_change_commitment_without_fractional_dispatch():
    env = _uc_env(p_min=2.0, p_max=20.0, p0=5.0, u0=1.0, ru=1.0, rd=1.0, sd=1.0)

    _step(env, 1.0, 20.0)
    assert env.u.tolist() == [1.0]
    assert env.p[0] == pytest.approx(6.0)

    env = _uc_env(p_min=2.0, p_max=20.0, p0=5.0, u0=1.0, ru=1.0, rd=1.0, sd=1.0)
    _step(env, 0.0, 0.0)
    assert env.u.tolist() == [1.0]  # shutting down would exceed SD
    assert env.p[0] == pytest.approx(4.0)


def test_infeasible_capacity_bounds_report_a_diagnostic():
    env = _uc_env(p_min=6.0, p_max=5.0)

    with pytest.raises(ValueError, match=r"generator 0 has invalid capacity bounds"):
        env._repair_action(np.array([1.0]), np.array([3.0]), np.array([0.0]))


def test_infeasible_joint_minimum_time_capacity_and_ramp_reports_diagnostic():
    env = _uc_env(
        p_min=5.0,
        p_max=10.0,
        p0=0.0,
        u0=1.0,
        ru=0.0,
        rd=0.0,
        su=0.0,
        sd=0.0,
        ut=2,
        dt=2,
        no_change_before_0=False,
        u0_seq={0: np.array([1.0, 0.0, 0.0])},
    )

    with pytest.raises(ValueError, match="no binary commitment satisfies"):
        env._repair_action(np.array([0.0]), np.array([5.0]), np.array([0.0]))


def test_gurobi_easiest_unit_commitment_plan_replays_binary_state():
    pyo = pytest.importorskip("pyomo.environ")
    solver = pyo.SolverFactory("gurobi")
    if not solver.available(exception_flag=False):
        pytest.skip("Gurobi is not available in this environment")

    from algorithms.milp_agents import UnitCommitmentMILPAgent

    env = _uc_env(scale_action=True, p_min=0.0, p_max=10.0)
    result = UnitCommitmentMILPAgent(env).solve()
    assert np.asarray(result.plan).shape == (env.T, env.action_space.shape[0])

    for action in result.plan:
        env.step(action)
        assert np.all((env.u == 0.0) | (env.u == 1.0))
        assert np.all((env.v == 0.0) | (env.v == 1.0))
        assert np.all((env.w == 0.0) | (env.w == 1.0))
        assert env.p[0] >= 0.0
        assert env.p[0] <= env.P_max[0] * env.u[0]


def test_penalty_threshold_gates_full_natural_magnitude_but_not_flags():
    env = _uc_env(ut=2, dt=2, penalty_threshold=0.25)
    env.v_seq = {0: np.array([1.0, 0.0])}
    env.w_seq = {0: np.array([0.0, 0.0])}

    up_violation, down_violation, up_cost, down_cost = env._evaluate_UTDT(
        np.array([0.0]), np.array([0.0]), np.array([0.0])
    )
    assert up_violation.tolist() == [True]
    assert down_violation.tolist() == [False]
    assert up_cost == pytest.approx(1.0)  # full magnitude, not 1 - threshold
    assert down_cost == pytest.approx(0.0)

    env.v_seq = {0: np.array([0.0, 0.0])}
    env.RU[0] = 0.0
    env.SU[0] = 0.0
    up_violation, _down_violation, up_cost, _down_cost = env._evaluate_Ramp(
        np.array([1.0]), np.array([0.0]), np.array([0.25]), np.array([0.0]),
        np.array([1.0]), np.array([0.0]),
    )
    assert up_violation.tolist() == [True]  # physical flag uses v > 0
    assert up_cost == pytest.approx(0.0)  # equality with threshold is gated

    env.from_bus = [0]
    env.to_bus = [1]
    env.B = np.array([1.0])
    env.F_min = np.array([-0.5])
    env.F_max = np.array([0.5])
    fmin_violation, _fmax_violation, fmin_cost, _fmax_cost = env._evaluate_capacity(
        np.array([0.0, 0.75])
    )
    assert fmin_violation.tolist() == [True]
    assert fmin_cost == pytest.approx(0.0)  # exact threshold is not charged
    _fmin_violation, _fmax_violation, fmin_cost, _fmax_cost = env._evaluate_capacity(
        np.array([0.0, 1.0])
    )
    assert fmin_cost == pytest.approx(0.05)  # full 0.5 * existing 0.1 factor

    assert env._compute_fulfillment_reward(np.array([0.0]), np.array([0.5])) == pytest.approx(-1.0)
    env.R = 2.0
    assert env._compute_reservation_reward(np.array([1.5])) == pytest.approx(-1.5)


def test_penalty_threshold_defaults_to_zero_and_must_be_valid():
    assert _uc_env().penalty_threshold == 0.0
    with pytest.raises(ValueError, match="finite nonnegative"):
        _uc_env(penalty_threshold=-0.1)


def test_nonconstant_binary_initial_history_resets_to_binary_state():
    env = _uc_env(
        ut=2,
        dt=2,
        no_change_before_0=False,
        u0_seq={0: np.array([1.0, 0.0, 0.0])},
    )

    assert env.u.tolist() == [1.0]
    assert env.u_prev.tolist() == [0.0]
    np.testing.assert_array_equal(env.u_seq[0], [1.0, 0.0, 0.0])
    np.testing.assert_array_equal(env.v_seq[0], [1.0, 0.0])
    np.testing.assert_array_equal(env.w_seq[0], [0.0, 0.0])
    for values in (env.u_seq[0], env.v_seq[0], env.w_seq[0]):
        assert np.all((values == 0.0) | (values == 1.0))


def test_fractional_initial_commitment_history_is_rejected():
    with pytest.raises(ValueError, match=r"u0_seq\[0\].*binary"):
        _uc_env(
            ut=2,
            dt=2,
            no_change_before_0=False,
            u0_seq={0: np.array([1.0, 0.2, 0.0])},
        )

    with pytest.raises(ValueError, match="u0 must contain only binary"):
        _uc_env(u0=0.2, u0_prev=0.0)
