"""Every family consumes the same configuration-file keyword."""

from pathlib import Path

import pytest

from environments.gymnasium_api import FAMILIES, _load, make_gymnasium_env


@pytest.mark.parametrize("family", tuple(FAMILIES))
def test_generated_config_reaches_native_environment(family):
    env = make_gymnasium_env(family, difficulty="xxs", seed=7)
    try:
        native = env.legacy_env
        assert Path(native.config_file).is_file()
        assert int(native.T) == 3
        env.reset(seed=7)
    finally:
        env.close()


@pytest.mark.parametrize("family", tuple(FAMILIES))
def test_old_config_path_keyword_is_rejected_clearly(family):
    directory, class_name, env_id, _generator = FAMILIES[family]
    cls = getattr(_load(directory), class_name)
    with pytest.raises(TypeError, match="config_file"):
        cls(env_id, config_path="unused.json", device="cpu")
