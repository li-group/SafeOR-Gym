"""Canonical package layout and dependency direction contracts."""

from pathlib import Path
import ast
import re


ROOT = Path(__file__).resolve().parents[2]


def test_canonical_package_exposes_public_api():
    import environments
    from environments.gymnasium_api import make_gymnasium_env
    from environments.tensor_env import (
        TensorEnvSpec,
        TorchVectorEnv,
        make_tensor_env,
        make_tensor_spec,
    )

    assert environments.make_gymnasium_env is make_gymnasium_env
    assert environments.make_tensor_env is make_tensor_env
    assert environments.make_tensor_spec is make_tensor_spec
    assert environments.TensorEnvSpec is TensorEnvSpec
    assert environments.TorchVectorEnv is TorchVectorEnv
    assert Path(environments.__file__).parent.name == "environments"


def test_legacy_package_is_absent_from_source_and_distribution():
    assert not (ROOT / "SafeOR_Gym").exists()

    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    package_find = re.search(
        r"(?ms)^\[tool\.setuptools\.packages\.find\]\s*(.*?)(?=^\[|\Z)",
        pyproject,
    )
    assert package_find is not None
    assert "SafeOR_Gym" not in package_find.group(1)


def test_canonical_public_submodules_remain_importable():
    from environments.config_generators import DifficultySpec, get_difficulty
    from environments.forecasting import ForecastConfig

    assert ForecastConfig().known_steps == 1
    assert isinstance(get_difficulty("xxs"), DifficultySpec)
    assert get_difficulty("xxs").episode_horizon == 3


def test_native_dynamics_do_not_eagerly_import_policies():
    root = ROOT / "environments" / "envs"
    for path in root.rglob("gym_env.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("algorithms"), path
            elif isinstance(node, ast.Import):
                assert all(not alias.name.startswith("algorithms") for alias in node.names), path
