"""Repository-wide structural contracts that require no solver."""

import ast
import json
import runpy

import pytest

from conftest import load_environment_module


DIRECTORIES = [
    "Production Scheduling in Air Separation Unit (ASUEnv)",
    "Generation and Transmission Expansion Planning(GTEPEnv)",
    "Grid Integrated Energy Storage (GridStorageEnv)",
    "Integrated scheduling and maintenance (SchedMaintEnv)",
    "Multi-Echelon Supply Chain (InvMgmtEnv)",
    "Multiperiod Blending Problem(BlendingEnv)",
    "Resource Task Network", "State Task Network", "UnitCommitment",
]


def _environment_map(repo_root):
    return runpy.run_path(str(repo_root / "environments" / "environments.py"))["Env_dict"]


def test_registered_sources_and_default_configs_exist(repo_root):
    for directory, (_class, _ids, config) in _environment_map(repo_root).items():
        env_dir = repo_root / "environments" / "envs" / directory
        assert (env_dir / "gym_env.py").is_file()
        assert (env_dir / "full_space_opt.py").is_file()
        with (env_dir / config).open(encoding="utf-8") as stream:
            assert isinstance(json.load(stream), dict)


def test_all_environment_sources_parse(repo_root):
    for source in (repo_root / "environments" / "envs").rglob("*.py"):
        ast.parse(source.read_text(encoding="utf-8"), filename=str(source))


@pytest.mark.parametrize("directory", DIRECTORIES)
def test_each_base_gym_module_imports_in_isolation(directory):
    assert load_environment_module(directory) is not None


@pytest.mark.parametrize(
    "directory",
    [
        DIRECTORIES[0], DIRECTORIES[1], DIRECTORIES[2],
        DIRECTORIES[3],
        *DIRECTORIES[4:],
    ],
)
def test_registered_environment_exposes_solver_bridge(repo_root, directory):
    source = repo_root / "environments" / "envs" / directory / "full_space_opt.py"
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    assert "optimal_simulation" in {
        node.name for node in tree.body if isinstance(node, ast.FunctionDef)
    }
