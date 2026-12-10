"""A short memory of recent observations and actions, for PPO.

A policy that only sees the current observation cannot tell a heavy arm from a
light one, because both look the same at any single moment. It only shows in
how the arm responds to the last few actions. Giving the policy its last few
observations and the actions it took is the simplest way to let it notice.

Each frame is one observation plus the action taken just before it. The
policy gets the newest `length` frames as one flat vector, newest first. At
the start of an episode every frame holds the first observation and a zero
action.

The same ObsHistory is used in two places, which must agree exactly:
    HistoryWrapper  builds the vector inside the env, for training with SB3
    PPOPolicy       builds it inside the policy, so evaluation code can keep
                    passing plain observations (see rpl.policies)
"""

from __future__ import annotations

from collections import deque
from typing import Any, SupportsFloat

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class ObsHistory:
    def __init__(self, length: int, obs_dim: int, action_dim: int) -> None:
        if length < 1:
            raise ValueError("history length must be >= 1")
        if obs_dim < 1 or action_dim < 1:
            raise ValueError("obs_dim and action_dim must be >= 1")
        self.length = length
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.frames: deque[np.ndarray] = deque(maxlen=length)

    @property
    def size(self) -> int:
        return self.length * (self.obs_dim + self.action_dim)

    def frame(self, obs: np.ndarray, action: np.ndarray) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float64).reshape(-1)
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        if obs.shape != (self.obs_dim,) or action.shape != (self.action_dim,):
            raise ValueError(
                f"expected obs of size {self.obs_dim} and action of size {self.action_dim}, "
                f"got {obs.size} and {action.size}"
            )
        return np.concatenate([obs, action])

    def reset(self, obs: np.ndarray) -> np.ndarray:
        """Start a new episode and return the first vector."""
        first = self.frame(obs, np.zeros(self.action_dim))
        self.frames = deque([first] * self.length, maxlen=self.length)
        return self.vector()

    def push(self, action: np.ndarray, obs: np.ndarray) -> np.ndarray:
        """Record the action just taken and the observation it led to."""
        if not self.frames:
            raise RuntimeError("call reset() before push()")
        self.frames.appendleft(self.frame(obs, action))
        return self.vector()

    def vector(self) -> np.ndarray:
        return np.concatenate(self.frames)


class HistoryWrapper(gym.Wrapper):
    """Give the agent the last `length` (observation, previous action) frames.

    It records the action passed to step(), which is what the policy chose. If
    a wrapper further in adds noise or delay, the policy still only knows what
    it asked for, and that is what it should remember.
    """

    def __init__(self, env: gym.Env, length: int) -> None:
        super().__init__(env)
        obs_shape = env.observation_space.shape
        act_shape = env.action_space.shape
        if obs_shape is None or act_shape is None or len(obs_shape) != 1 or len(act_shape) != 1:
            raise ValueError("HistoryWrapper needs flat Box observations and actions")
        self.history = ObsHistory(length, obs_shape[0], act_shape[0])
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.history.size,), dtype=np.float64
        )

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = self.env.reset(seed=seed, options=options)
        return self.history.reset(obs), info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, SupportsFloat, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self.history.push(action, obs), reward, terminated, truncated, info
