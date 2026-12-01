"""Integration checks for the categorized-seed evaluation CLI."""
import json

import gymnasium as gym
import numpy as np
import pytest

from Benchmarks import run_seed_plan_evaluation as runner


def test_evaluation_consumes_action_stream_without_changing_world(monkeypatch):
    from environments import seeded_env

    made = []

    class FakeEnv:
        action_space = gym.spaces.Box(-1.0, 1.0, (1,), dtype=np.float32)
        horizon = 1

        def __init__(self, family, **kwargs):
            self.family, self.kwargs = family, kwargs
            self.closed = False
            made.append(self)

        def reset(self, seed=None):
            self.seed_manifest = {
                "family": self.family, "episode_index": seed,
                "seeds": self.kwargs["seed_plan"].resolve(
                    split=self.kwargs["split"], run_index=self.kwargs["run_index"],
                    episode_index=seed, trial_index=self.kwargs["trial_index"],
                ),
                "config_sha256": "fake",
            }
            return np.array([0.0], dtype=np.float32), {}

        def step(self, action):
            return np.array([1.0], dtype=np.float32), float(action[0]), True, False, {"cost": 0.0}

        def close(self):
            self.closed = True

    monkeypatch.setattr(seeded_env, "make_seeded_gymnasium_env", FakeEnv)
    kwargs = dict(families=("rtn",), run_indices=(0, 1), episode_indices=(0, 1),
                  bootstrap_samples=30)
    first = runner.run_panel(**kwargs)
    second = runner.run_panel(**kwargs)
    assert first == second
    changed = runner.run_panel(**kwargs, overrides={
        "execution": {"action_sampling": {"seed": 42, "vary_by": []}},
    })
    original_rows = first["reports"]["rtn"]["records"]
    changed_rows = changed["reports"]["rtn"]["records"]
    for original, new in zip(original_rows, changed_rows):
        before = original["rawdata"]["seed_manifest"]["seeds"]
        after = new["rawdata"]["seed_manifest"]["seeds"]
        assert before["physical_world"] == after["physical_world"]
        assert before["information"] == after["information"]
    assert [r["metrics"]["raw_return"] for r in original_rows] != [
        r["metrics"]["raw_return"] for r in changed_rows
    ]
    assert all(env.closed for env in made)


def test_cli_preserves_existing_output(tmp_path):
    output = tmp_path / "result.json"
    output.write_text(json.dumps({"preserve": True}), encoding="utf-8")
    with pytest.raises(FileExistsError):
        runner.main(["--output", str(output)])
    assert json.loads(output.read_text()) == {"preserve": True}

