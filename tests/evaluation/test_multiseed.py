import math

import numpy as np
import pytest

from algorithms.evaluation import TrainingSeedStream, evaluate_seed_grid, split_seed


_SEED_INDEX_LIMIT = 1 << 28


def test_split_seed_replays_and_uses_disjoint_random_state_compatible_namespaces():
    splits = ("train", "validation", "test")
    seeds = {
        split: [split_seed(split, index, master_seed=17) for index in range(20)]
        for split in splits
    }

    assert seeds == {
        split: [split_seed(split, index, master_seed=17) for index in range(20)]
        for split in splits
    }
    assert all(set(seeds[left]).isdisjoint(seeds[right]) for left, right in (
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ))
    assert all(0 <= seed < 2**31 for values in seeds.values() for seed in values)
    assert all(seed >= 10_000_000 for values in seeds.values() for seed in values)
    for values in seeds.values():
        for seed in values:
            np.random.RandomState(seed)


def test_training_stream_is_lazy_replayable_and_unique_for_distinct_indices():
    stream = TrainingSeedStream(master_seed=23, start_index=5)
    first_thousand = [next(stream) for _ in range(1000)]
    assert len(set(first_thousand)) == 1000
    assert first_thousand[0] == split_seed("train", 5, master_seed=23)
    assert first_thousand[-1] == split_seed("train", 1004, master_seed=23)
    assert all((4 << 28) <= seed < (5 << 28) for seed in first_thousand)
    replay = TrainingSeedStream(master_seed=23, start_index=5)
    assert [next(replay) for _ in range(3)] == first_thousand[:3]


def test_training_stream_stops_at_the_bounded_index_limit():
    stream = TrainingSeedStream(start_index=_SEED_INDEX_LIMIT - 1)
    assert next(stream) == split_seed("train", _SEED_INDEX_LIMIT - 1)
    with pytest.raises(StopIteration):
        next(stream)

    exhausted = TrainingSeedStream(start_index=_SEED_INDEX_LIMIT)
    with pytest.raises(StopIteration):
        next(exhausted)


@pytest.mark.parametrize("bad_index", [True, 1.0, "1", -1, _SEED_INDEX_LIMIT])
def test_split_seed_rejects_invalid_indices(bad_index):
    with pytest.raises((TypeError, ValueError)):
        split_seed("train", bad_index)


@pytest.mark.parametrize("bad_master_seed", [True, 1.0, -1])
def test_split_seed_rejects_invalid_master_seeds(bad_master_seed):
    with pytest.raises((TypeError, ValueError)):
        split_seed("train", 0, master_seed=bad_master_seed)


def test_seed_zero_is_valid_and_boolean_seed_inputs_are_rejected():
    result = evaluate_seed_grid(
        lambda run_seed, scenario_seed: {
            "metrics": {"reward": float(run_seed + scenario_seed)}
        },
        run_seeds=[0],
        scenario_seeds=[0],
        bootstrap_samples=5,
    )
    assert result["records"][0]["run_seed"] == 0
    assert result["records"][0]["scenario_seed"] == 0

    with pytest.raises(TypeError):
        evaluate_seed_grid(lambda **_: {"metrics": {"x": 1}}, run_seeds=[False], scenario_seeds=[0])
    with pytest.raises(TypeError):
        evaluate_seed_grid(lambda **_: {"metrics": {"x": 1}}, run_seeds=[0], scenario_seeds=[True])
    with pytest.raises(TypeError):
        TrainingSeedStream(master_seed=True)
    with pytest.raises(ValueError):
        TrainingSeedStream(start_index=_SEED_INDEX_LIMIT + 1)


def test_grid_returns_episode_and_independent_run_statistics_and_seed_manifest():
    values = {
        (10, 101): 1.0,
        (10, 102): 3.0,
        (20, 101): 5.0,
        (20, 102): 7.0,
    }

    result = evaluate_seed_grid(
        lambda *, run_seed, scenario_seed: {
            "metrics": {"reward": values[(run_seed, scenario_seed)]},
            "episode_data": {"scenario": scenario_seed},
        },
        run_seeds=[10, 20],
        scenario_seeds=[101, 102],
        metadata={"run_kind": "trained_policy"},
        bootstrap_seed=41,
        bootstrap_samples=100,
    )

    reward = result["metrics"]["reward"]
    assert len(result["records"]) == 4
    assert reward["mean"] == pytest.approx(4.0)
    assert reward["episode_mean"] == pytest.approx(4.0)
    assert reward["episode_sample_std"] == pytest.approx(math.sqrt(20.0 / 3.0))
    assert reward["per_run_means"] == [
        {"run_seed": 10, "mean": 2.0},
        {"run_seed": 20, "mean": 6.0},
    ]
    assert reward["run_std"] == pytest.approx(math.sqrt(8.0))
    assert reward["bootstrap_ci_95"] is not None
    assert result["bootstrap"]["unit"] == "independent_run_mean"
    assert result["bootstrap"]["conditioning"] == "fixed_paired_scenario_seeds"
    assert result["metadata"]["run_kind"] == "trained_policy"
    assert result["metadata"]["evaluation_seed_namespace"] == "safeor.shared-evaluation.v1"
    assert result["seed_grid"] == {
        "run_seeds": [10, 20],
        "scenario_seeds": [101, 102],
        "record_count": 4,
    }
    assert result["records"][0]["episode_data"] == {"scenario": 101}


def test_repeated_scenarios_do_not_inflate_independent_run_count():
    values = {
        (1, 11): 1.0,
        (1, 12): 3.0,
        (1, 13): 5.0,
        (2, 11): 9.0,
        (2, 12): 11.0,
        (2, 13): 13.0,
    }
    result = evaluate_seed_grid(
        lambda *, run_seed, scenario_seed: {
            "metrics": {"cost": values[(run_seed, scenario_seed)]}
        },
        run_seeds=[1, 2],
        scenario_seeds=[11, 12, 13],
        bootstrap_samples=20,
    )

    cost = result["metrics"]["cost"]
    assert len(result["records"]) == 6
    assert len(cost["per_run_means"]) == 2
    assert [item["mean"] for item in cost["per_run_means"]] == [3.0, 11.0]
    assert cost["mean"] == 7.0
    assert cost["run_std"] == pytest.approx(math.sqrt(32.0))


def test_single_run_has_null_run_std_and_bootstrap_interval():
    result = evaluate_seed_grid(
        lambda *, run_seed, scenario_seed: {
            "metrics": {"reward": scenario_seed},
        },
        run_seeds=[5],
        scenario_seeds=[7, 9],
        bootstrap_samples=25,
    )
    reward = result["metrics"]["reward"]
    assert reward["run_std"] is None
    assert reward["bootstrap_ci_95"] is None
    assert reward["per_run_means"] == [{"run_seed": 5, "mean": 8.0}]


@pytest.mark.parametrize("invalid_metric", [float("nan"), float("inf"), True])
def test_nonfinite_or_boolean_metrics_fail_fast(invalid_metric):
    with pytest.raises((TypeError, ValueError)):
        evaluate_seed_grid(
            lambda **_: {"metrics": {"reward": invalid_metric}},
            run_seeds=[1],
            scenario_seeds=[2],
        )


def test_incomplete_metric_sets_fail_on_first_mismatch():
    calls = []

    def evaluate(*, run_seed, scenario_seed):
        calls.append((run_seed, scenario_seed))
        if run_seed == 1:
            return {"metrics": {"reward": 1.0}}
        return {"metrics": {"cost": 2.0}}

    with pytest.raises(ValueError, match="same metric names"):
        evaluate_seed_grid(
            evaluate,
            run_seeds=[1, 2, 3],
            scenario_seeds=[10],
        )
    assert calls == [(1, 10), (2, 10)]


def test_metadata_and_reused_episode_extras_are_snapshotted():
    metadata = {"run_kind": "random_policy", "labels": ["before"]}
    shared_extra = {"history": []}

    def evaluate(*, run_seed, scenario_seed):
        metadata["labels"].append(scenario_seed)
        shared_extra["history"].append(scenario_seed)
        return {
            "metrics": {"reward": scenario_seed},
            "episode_data": shared_extra,
        }

    result = evaluate_seed_grid(
        evaluate,
        run_seeds=[1],
        scenario_seeds=[10, 20],
        metadata=metadata,
    )

    assert result["metadata"]["labels"] == ["before"]
    assert result["records"][0]["episode_data"]["history"] == [10]
    assert result["records"][1]["episode_data"]["history"] == [10, 20]
    assert result["records"][0]["episode_data"] is not result["records"][1]["episode_data"]


def test_invalid_json_metadata_and_episode_extras_are_rejected():
    with pytest.raises(ValueError):
        evaluate_seed_grid(
            lambda **_: {"metrics": {"reward": 1.0}},
            run_seeds=[1],
            scenario_seeds=[2],
            metadata={"not_finite": float("nan")},
        )

    with pytest.raises(ValueError):
        evaluate_seed_grid(
            lambda **_: {"metrics": {"reward": 1.0}, "episode_data": {"bad": float("inf")}},
            run_seeds=[1],
            scenario_seeds=[2],
        )


def test_bootstrap_summary_is_stable_when_metric_insertion_order_changes():
    def make_evaluator(reverse):
        def evaluate(*, run_seed, scenario_seed):
            values = {"alpha": run_seed + scenario_seed, "zeta": run_seed - scenario_seed}
            if reverse:
                values = dict(reversed(list(values.items())))
            return {"metrics": values}

        return evaluate

    kwargs = {
        "run_seeds": [10, 20, 30],
        "scenario_seeds": [1, 2],
        "bootstrap_seed": 99,
        "bootstrap_samples": 100,
    }
    forward = evaluate_seed_grid(make_evaluator(False), **kwargs)
    reverse = evaluate_seed_grid(make_evaluator(True), **kwargs)
    assert list(forward["metrics"]) == ["alpha", "zeta"]
    assert forward["metrics"] == reverse["metrics"]
