import json

import pytest

from environments.seeding import SeedPlan, SeedStream


def _write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def _files(tmp_path, *, world=None, agent=None):
    world_file = _write_json(
        tmp_path / "world.json",
        world
        if world is not None
        else {
            "schema_version": 1,
            "family": "rtn",
            "physical_world": {
                "initial_state": {"seed": 11, "vary_by": ["split", "episode"]},
                "demand": {"seed": 100, "vary_by": ["split", "episode"]},
                "prices": {"seed": 200, "vary_by": ["split", "episode"]},
                "parameters": {"seed": 0, "vary_by": []},
            },
        },
    )
    agent_file = _write_json(
        tmp_path / "agent.json",
        agent
        if agent is not None
        else {
            "agent": "random",
            "learning": {},
            "execution": {
                "action_sampling": {"seed": 2, "vary_by": ["run", "split", "episode", "trial"]}
            },
        },
    )
    return world_file, agent_file


def _plan(tmp_path, *, overrides=None, world=None, agent=None):
    world_file, agent_file = _files(tmp_path, world=world, agent=agent)
    return SeedPlan.from_files(world_file=world_file, agent_file=agent_file, overrides=overrides)


def test_default_experiment_merges_with_world_and_agent_files(tmp_path):
    world_file, agent_file = _files(
        tmp_path,
        world={"schema_version": 1, "family": "rtn", "physical_world": {"parameters": {"seed": 0, "vary_by": []}}},
        agent={"agent": "random", "learning": {}, "execution": {"action_sampling": {"seed": 2, "vary_by": []}}},
    )
    resolved = SeedPlan.from_files(world_file=world_file, agent_file=agent_file).resolve()

    assert resolved["experiment"] == {"master_seed": 0}
    assert {"forecast_error", "forecaster_initialization", "forecaster_training_order"} <= set(resolved["information"])
    assert resolved["physical_world"]["parameters"] == 0
    assert resolved["execution"]["action_sampling"] == 2
    assert "analysis" not in resolved


def test_resolution_is_stable_role_specific_and_split_disjoint(tmp_path):
    plan = _plan(tmp_path)
    train = plan.resolve(split="train", episode_index=4)
    again = plan.resolve(split="train", episode_index=4)
    validation = plan.resolve(split="validation", episode_index=4)
    test = plan.resolve(split="test", episode_index=4)

    assert train == again
    assert len({
        train["information"]["forecast_error"],
        validation["information"]["forecast_error"],
        test["information"]["forecast_error"],
    }) == 3
    assert all(
        0 <= result["information"]["forecast_error"] <= 2**31 - 1
        for result in (train, validation, test)
    )
    assert train["physical_world"]["parameters"] == 0
    assert train["physical_world"]["demand"] != validation["physical_world"]["demand"]


def test_vary_by_axis_order_does_not_change_the_resolved_seed(tmp_path):
    world_file, agent_file = _files(tmp_path)
    ordinary = SeedPlan.from_files(world_file=world_file, agent_file=agent_file)
    reordered = SeedPlan.from_files(
        world_file=world_file,
        agent_file=agent_file,
        overrides={"physical_world": {"demand": {"vary_by": ["episode", "split"]}}},
    )

    assert ordinary.resolve(split="validation", episode_index=4)["physical_world"]["demand"] == (
        reordered.resolve(split="validation", episode_index=4)["physical_world"]["demand"]
    )


def test_overrides_are_role_specific_and_integer_overrides_are_literal(tmp_path):
    world_file, agent_file = _files(tmp_path)
    original_plan = SeedPlan.from_files(world_file=world_file, agent_file=agent_file)
    changed_plan = SeedPlan.from_files(
        world_file=world_file,
        agent_file=agent_file,
        overrides={"information": {"custom_role": 901, "forecast_error": {"seed": 301}}},
    )
    original = original_plan.resolve(split="train", episode_index=2)
    changed = changed_plan.resolve(split="train", episode_index=2)

    assert changed["information"]["custom_role"] == 901
    assert changed["information"]["forecast_error"] != original["information"]["forecast_error"]
    for role in ("forecaster_initialization", "forecaster_training_order"):
        assert changed["information"][role] == original["information"][role]
    for category in ("learning", "physical_world", "execution"):
        assert changed[category] == original[category]


def test_random_seeds_are_materialized_once_and_snapshotted(tmp_path, monkeypatch):
    world_file, agent_file = _files(
        tmp_path,
        world={"schema_version": 1, "family": "rtn", "physical_world": {"parameters": {"seed": "random", "vary_by": []}}},
        agent={"agent": "random", "learning": {}, "execution": {}},
    )
    draws = []

    def draw(limit):
        draws.append(limit)
        return 41

    monkeypatch.setattr("environments.seeding.secrets.randbelow", draw)
    plan = SeedPlan.from_files(world_file=world_file, agent_file=agent_file)
    snapshot = plan.to_dict()

    assert draws == [2**31]
    assert snapshot["physical_world"]["parameters"]["seed"] == 41
    assert plan.resolve()["physical_world"]["parameters"] == 41
    assert SeedPlan.from_state_dict(snapshot).to_dict() == snapshot


def test_analysis_seeds_are_separate_from_resolved_agent_categories(tmp_path):
    world_file, agent_file = _files(
        tmp_path,
        world={"schema_version": 1, "family": "rtn", "physical_world": {}},
        agent={"agent": "random", "learning": {}, "execution": {}},
    )
    experiment_file = _write_json(
        tmp_path / "experiment.json",
        {
            "schema_version": 1,
            "experiment": {"master_seed": 7},
            "information": {},
            "analysis": {"bootstrap": {"seed": 8, "vary_by": ["run"]}},
        },
    )
    plan = SeedPlan.from_files(experiment_file, world_file, agent_file)

    assert "analysis" not in plan.resolve()
    assert plan.resolve()["physical_world"] == {}
    assert plan.resolve_analysis(run_index=1)["bootstrap"] != 8
    assert plan.to_dict()["analysis"]["bootstrap"]["seed"] == 8


def test_seed_stream_state_restores_episode_cursor(tmp_path):
    plan = _plan(tmp_path)
    stream = SeedStream(plan, split="test", run_index=3, worker_index=2, start_episode=5)
    first = stream.next()
    replay = SeedStream.from_state_dict(stream.state_dict())

    assert stream.episode_index == 6
    assert replay.episode_index == 6
    assert replay.next() == stream.next()
    assert replay.episode_index == 7
    assert first == plan.resolve(split="test", run_index=3, worker_index=2, episode_index=5)


@pytest.mark.parametrize(
    "entry",
    [
        {"seed": True, "vary_by": []},
        {"seed": None, "vary_by": []},
        {"seed": -1, "vary_by": []},
        {"seed": 2**31, "vary_by": []},
        {"seed": 1, "vary_by": None},
        {"seed": 1, "vary_by": {}},
        {"seed": 1, "vary_by": "split"},
        {"seed": 1, "vary_by": ["epoch"]},
    ],
)
def test_invalid_seed_entries_are_rejected(tmp_path, entry):
    world_file, agent_file = _files(
        tmp_path,
        world={"schema_version": 1, "family": "rtn", "physical_world": {"bad_role": entry}},
        agent={"agent": "random", "learning": {}, "execution": {}},
    )
    with pytest.raises(ValueError):
        SeedPlan.from_files(world_file=world_file, agent_file=agent_file)


def test_unknown_categories_and_conflicting_family_or_agent_are_rejected(tmp_path):
    world_file, agent_file = _files(
        tmp_path,
        world={"schema_version": 1, "family": "other", "physical_world": {}},
        agent={"agent": "other", "learning": {}, "execution": {}},
    )
    with pytest.raises(ValueError, match="family"):
        SeedPlan.from_files(world_file=world_file, agent_file=agent_file)

    world_file, agent_file = _files(
        tmp_path,
        world={"schema_version": 1, "family": "rtn", "physical_world": {}},
        agent={"agent": "other", "learning": {}, "execution": {}},
    )
    with pytest.raises(ValueError, match="agent"):
        SeedPlan.from_files(world_file=world_file, agent_file=agent_file)
    with pytest.raises(ValueError, match="unknown category"):
        SeedPlan.from_files(
            world_file=world_file,
            agent_file=agent_file,
            agent="other",
            overrides={"unknown": {}},
        )
