"""Public API and dependency direction for the multiagent split."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def _absolute_imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            modules.add(node.module)
    return modules


def test_world_modules_do_not_depend_on_policy_package():
    world_dir = ROOT / "environments" / "multiagent"
    for filename in ("env.py", "scenarios.py", "tools.py"):
        assert not any(
            module == "algorithms" or module.startswith("algorithms.")
            for module in _absolute_imports(world_dir / filename)
        ), filename


def test_algorithm_modules_depend_on_canonical_world_api():
    algorithms_dir = ROOT / "algorithms" / "multiagent"
    baseline_imports = _absolute_imports(algorithms_dir / "baselines.py")
    evaluation_imports = _absolute_imports(algorithms_dir / "evaluation.py")

    assert "environments.multiagent.tools" in baseline_imports
    assert "environments.multiagent.env" in evaluation_imports
    assert "environments.diagnostics" in evaluation_imports
    assert "environments.multiagent.baselines" not in baseline_imports
    assert "environments.multiagent.evaluation" not in evaluation_imports


def test_world_api_keeps_lazy_policy_exports_without_import_shims():
    assert not (ROOT / "environments" / "multiagent" / "baselines.py").exists()
    assert not (ROOT / "environments" / "multiagent" / "evaluation.py").exists()

    script = r'''
import sys
import environments.multiagent as worlds

assert "FixedModelForecaster" not in worlds.__all__
assert "run_episode" not in worlds.__all__
assert "algorithms" not in sys.modules

from environments.multiagent import FixedModelForecaster, run_episode
assert "algorithms.multiagent.baselines" in sys.modules
assert "algorithms.multiagent.evaluation" in sys.modules

from algorithms.multiagent import FixedModelForecaster as CanonicalPolicy
from algorithms.multiagent import run_episode as CanonicalRunner

assert FixedModelForecaster is CanonicalPolicy
assert run_episode is CanonicalRunner
assert CanonicalPolicy.__module__ == "algorithms.multiagent.baselines"
assert CanonicalRunner.__module__ == "algorithms.multiagent.evaluation"
'''
    subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
