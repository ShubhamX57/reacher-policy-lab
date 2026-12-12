"""Make the Reacher env and add a success flag to it.

Importing this module also registers the project's own 3-joint arm as
rpl/Reacher3-v0 (see rpl.reacher3).

We count an episode as a success if the fingertip ends up less than
`success_threshold_m` (2 cm by default) from the target in the x-y plane.
Only the last step matters. If the arm swings through the target halfway
and then drifts off, that is a failure, so the policy has to reach the
target and stay there.
"""

from __future__ import annotations

from typing import Any, SupportsFloat

import gymnasium as gym
import numpy as np

from rpl.config import EnvConfig


def register_envs() -> None:
    """Make this project's own envs known to gymnasium.make. Safe to call more than once."""
    from rpl.reacher3 import ENV_ID

    if ENV_ID not in gym.registry:
        gym.register(id=ENV_ID, entry_point="rpl.reacher3:Reacher3Env", max_episode_steps=50)


register_envs()


def fingertip_distance(env: gym.Env) -> float:
    """Distance in metres between fingertip and target in the x-y plane."""
    base = env.unwrapped
    fingertip = base.get_body_com("fingertip")[:2]  # type: ignore[attr-defined]
    target = base.get_body_com("target")[:2]  # type: ignore[attr-defined]
    return float(np.linalg.norm(fingertip - target))


def is_success(final_distance: float, threshold_m: float) -> bool:
    """Success means the final distance is below the threshold. Equal to it is a fail."""
    return final_distance < threshold_m


class ReacherSuccessWrapper(gym.Wrapper):
    """Put the fingertip distance and a success flag into `info`.

    On every step (and on reset) info["distance"] holds the fingertip to
    target distance in metres. On the last step of an episode we also add
    info["final_distance"] and info["is_success"].

    We use the name "is_success" because Stable-Baselines3 looks for that
    key, so its callbacks can log the success rate without extra code.
    """

    def __init__(self, env: gym.Env, success_threshold_m: float = 0.02) -> None:
        super().__init__(env)
        if success_threshold_m <= 0:
            raise ValueError("success_threshold_m must be > 0")
        self.success_threshold_m = success_threshold_m

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = self.env.reset(seed=seed, options=options)
        info["distance"] = fingertip_distance(self.env)
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, SupportsFloat, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        dist = fingertip_distance(self.env)
        info["distance"] = dist
        if terminated or truncated:
            info["final_distance"] = dist
            info["is_success"] = is_success(dist, self.success_threshold_m)
        return obs, reward, terminated, truncated, info


def action_dim(cfg: EnvConfig) -> int:
    """How many joint torques the env takes (2 for Reacher-v5, 3 for rpl/Reacher3-v0)."""
    env = make_env(cfg)
    shape = env.action_space.shape
    env.close()
    if shape is None or len(shape) != 1:
        raise ValueError(f"expected a flat action space, got shape {shape}")
    return int(shape[0])


def make_env(cfg: EnvConfig, **make_kwargs: Any) -> gym.Env:
    """Build the wrapped env. Remember to seed it with env.reset(seed=...)."""
    env = gym.make(cfg.env_id, max_episode_steps=cfg.max_episode_steps, **make_kwargs)
    return ReacherSuccessWrapper(env, success_threshold_m=cfg.success_threshold_m)
