from collections.abc import Iterator

import gymnasium as gym
import pytest

from rpl.config import EnvConfig
from rpl.envs import make_env


@pytest.fixture
def env_cfg() -> EnvConfig:
    return EnvConfig()


@pytest.fixture
def env(env_cfg: EnvConfig) -> Iterator[gym.Env]:
    e = make_env(env_cfg)
    yield e
    e.close()
