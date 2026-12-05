from pathlib import Path

import pytest

from rpl.config import EnvConfig, env_config_from_dict, load_yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_repo_env_config_loads():
    cfg = env_config_from_dict(load_yaml(REPO_ROOT / "configs" / "env.yaml"))
    assert cfg == EnvConfig(env_id="Reacher-v5", max_episode_steps=50, success_threshold_m=0.02)


def test_missing_section_gives_defaults():
    assert env_config_from_dict({}) == EnvConfig()


def test_unknown_key_rejected():
    with pytest.raises(ValueError, match="Unknown env config keys"):
        env_config_from_dict({"env": {"succes_threshold_m": 0.05}})


@pytest.mark.parametrize("kwargs", [{"max_episode_steps": 0}, {"success_threshold_m": 0.0}])
def test_invalid_values_rejected(kwargs):
    with pytest.raises(ValueError):
        EnvConfig(**kwargs)


def test_load_yaml_rejects_non_mapping(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("- a\n- b\n")
    with pytest.raises(ValueError, match="mapping"):
        load_yaml(p)


def test_load_yaml_empty_file(tmp_path):
    p = tmp_path / "empty.yaml"
    p.write_text("")
    assert load_yaml(p) == {}
