"""Small policy classes that all look the same to the evaluation code.

A policy here is anything you can call as policy(obs) to get an action. obs is
the raw observation from the env (no normalisation) and the action is a float32
array of shape (2,) inside [-1, 1].
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO


class ZeroPolicy:
    """Always outputs zero torque."""

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return np.zeros(2, dtype=np.float32)


class RandomPolicy:
    """Uniform random torques, with its own seeded generator so runs repeat."""

    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return self.rng.uniform(-1.0, 1.0, size=2).astype(np.float32)


@dataclass(frozen=True)
class ObsNormaliser:
    """The observation scaling PPO was trained with, saved as plain arrays.

    This does the same sum as Stable-Baselines3's VecNormalize.normalize_obs,
    but we store the numbers in an .npz file so that loading a policy does not
    need a VecNormalize object or a pickle.
    """

    mean: np.ndarray
    var: np.ndarray
    epsilon: float
    clip_obs: float

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        scaled = (obs - self.mean) / np.sqrt(self.var + self.epsilon)
        return np.clip(scaled, -self.clip_obs, self.clip_obs).astype(np.float32)

    def save(self, path: str | Path) -> None:
        np.savez(
            path,
            mean=self.mean,
            var=self.var,
            epsilon=np.array(self.epsilon),
            clip_obs=np.array(self.clip_obs),
        )

    @classmethod
    def load(cls, path: str | Path) -> ObsNormaliser:
        with np.load(path) as d:
            return cls(
                mean=d["mean"].copy(),
                var=d["var"].copy(),
                epsilon=float(d["epsilon"]),
                clip_obs=float(d["clip_obs"]),
            )


class PPOPolicy:
    """A trained PPO model plus its observation scaling. Acts deterministically."""

    def __init__(self, model: PPO, normaliser: ObsNormaliser | None) -> None:
        self.model = model
        self.normaliser = normaliser

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        x = self.normaliser(obs) if self.normaliser is not None else obs
        action, _ = self.model.predict(x, deterministic=True)
        return np.asarray(action, dtype=np.float32)


def load_ppo_policy(run_dir: str | Path) -> PPOPolicy:
    """Load model.zip and, if present, obs_norm.npz from a training run folder."""
    run_dir = Path(run_dir)
    model = PPO.load(run_dir / "model.zip", device="cpu")
    norm_path = run_dir / "obs_norm.npz"
    normaliser = ObsNormaliser.load(norm_path) if norm_path.exists() else None
    return PPOPolicy(model, normaliser)
