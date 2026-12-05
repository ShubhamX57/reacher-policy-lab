"""Read the YAML config files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class EnvConfig:
    env_id: str = "Reacher-v5"
    max_episode_steps: int = 50
    success_threshold_m: float = 0.02

    def __post_init__(self) -> None:
        if self.max_episode_steps <= 0:
            raise ValueError(f"max_episode_steps must be > 0, got {self.max_episode_steps}")
        if self.success_threshold_m <= 0:
            raise ValueError(f"success_threshold_m must be > 0, got {self.success_threshold_m}")


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file as a dict. An empty file gives an empty dict."""
    with Path(path).open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Top level of {path} must be a mapping, got {type(data).__name__}")
    return data


def env_config_from_dict(data: dict[str, Any]) -> EnvConfig:
    """Build an EnvConfig from the `env:` section.

    We raise on unknown keys so a typo in the YAML does not get silently ignored.
    """
    section = data.get("env", {})
    allowed = set(EnvConfig.__dataclass_fields__)
    unknown = set(section) - allowed
    if unknown:
        raise ValueError(f"Unknown env config keys: {sorted(unknown)}")
    return EnvConfig(**section)
