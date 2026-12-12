"""Small policy classes that all look the same to the evaluation code.

A policy here is anything you can call as policy(obs) to get an action. obs is
the raw observation from the env (no normalisation) and the action is a float32
array inside [-1, 1], one torque per joint (2 for Reacher-v5, 3 for the
project's own rpl/Reacher3-v0).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.distributions import DiagGaussianDistribution
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.preprocessing import preprocess_obs

from rpl.history import ObsHistory

# Saved PPO models carry their learning rate and clip range schedules as pickled
# functions. Evaluation never uses them, and a pickled function saved with one
# Python version can fail to load with another, so they are replaced on load.
EVAL_ONLY_OBJECTS = {
    "learning_rate": 0.0,
    "lr_schedule": lambda _: 0.0,
    "clip_range": lambda _: 0.0,
}


class ZeroPolicy:
    """Always outputs zero torque."""

    def __init__(self, action_dim: int = 2) -> None:
        self.action_dim = action_dim

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return np.zeros(self.action_dim, dtype=np.float32)


class RandomPolicy:
    """Uniform random torques, with its own seeded generator so runs repeat."""

    def __init__(self, seed: int, action_dim: int = 2) -> None:
        self.rng = np.random.default_rng(seed)
        self.action_dim = action_dim

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return self.rng.uniform(-1.0, 1.0, size=self.action_dim).astype(np.float32)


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


def can_call_actor_directly(model: PPO) -> bool:
    """True for the usual PPO setup: an actor-critic with a plain Gaussian on Box actions.

    For that setup the deterministic action is the Gaussian's mean clipped to the
    action bounds, which is easy to compute without model.predict.
    """
    net = model.policy
    return (
        isinstance(net, ActorCriticPolicy)
        and isinstance(net.action_dist, DiagGaussianDistribution)
        and not net.squash_output
        and isinstance(model.action_space, spaces.Box)
    )


class PPOPolicy:
    """A trained PPO model plus its observation scaling. Acts deterministically.

    By default it calls the actor network directly. That gives the same action as
    model.predict(obs, deterministic=True), but predict also puts every layer into
    eval mode and checks its input on every call. The benchmark showed that this
    extra work took most of the time per action. Pass direct=False to use predict.

    With history > 0 the network was trained on the last `history` frames of
    observations and actions (see rpl.history). The policy then keeps those
    frames itself, so it is still called with one plain observation at a time.
    It must be told when a new episode starts, with reset(). run_episode in
    rpl.evaluate does that.
    """

    def __init__(
        self,
        model: PPO,
        normaliser: ObsNormaliser | None,
        direct: bool = True,
        history: int = 0,
    ) -> None:
        self.model = model
        self.normaliser = normaliser
        self.direct = direct and can_call_actor_directly(model)
        self.history: ObsHistory | None = None
        self.last_action: np.ndarray | None = None
        if history > 0:
            obs_shape = model.observation_space.shape
            act_shape = model.action_space.shape
            assert obs_shape is not None and act_shape is not None
            frame_size, rest = divmod(obs_shape[0], history)
            if rest or frame_size <= act_shape[0]:
                raise ValueError(
                    f"the model sees {obs_shape[0]} numbers, which does not fit "
                    f"{history} history frames"
                )
            self.history = ObsHistory(history, frame_size - act_shape[0], act_shape[0])

    @property
    def history_length(self) -> int:
        return 0 if self.history is None else self.history.length

    def reset(self) -> None:
        """Forget the last episode. Only matters with observation history."""
        self.last_action = None

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        if self.history is not None:
            if self.last_action is None:
                obs = self.history.reset(obs)
            else:
                obs = self.history.push(self.last_action, obs)
        x = self.normaliser(obs) if self.normaliser is not None else obs
        if self.direct:
            action = self.actor_mean(x)
        else:
            raw, _ = self.model.predict(x, deterministic=True)
            action = np.asarray(raw, dtype=np.float32)
        if self.history is not None:
            self.last_action = action
        return action

    def actor_mean(self, x: np.ndarray) -> np.ndarray:
        net = self.model.policy
        assert isinstance(net, ActorCriticPolicy)
        if net.training:
            # predict does this on every call. Checking first is much cheaper.
            net.set_training_mode(False)
        with torch.no_grad():
            t = torch.as_tensor(x, dtype=torch.float32).reshape(1, -1)
            features = net.pi_features_extractor(preprocess_obs(t, net.observation_space))
            mean = net.action_net(net.mlp_extractor.forward_actor(features))
        space = self.model.action_space
        assert isinstance(space, spaces.Box)
        return np.clip(mean.numpy()[0], space.low, space.high).astype(np.float32)


POLICY_INFO = "policy_info.json"


def save_policy_info(run_dir: str | Path, obs_history: int) -> None:
    """What a PPO run folder needs besides model.zip to be loaded the right way."""
    path = Path(run_dir) / POLICY_INFO
    path.write_text(json.dumps({"obs_history": obs_history}, indent=2) + "\n", encoding="utf-8")


def load_ppo_policy(run_dir: str | Path, direct: bool = True) -> PPOPolicy:
    """Load model.zip and, if present, obs_norm.npz and policy_info.json from a run folder.

    Runs trained before policy_info.json existed have no observation history.
    """
    run_dir = Path(run_dir)
    model = PPO.load(run_dir / "model.zip", device="cpu", custom_objects=EVAL_ONLY_OBJECTS)
    norm_path = run_dir / "obs_norm.npz"
    normaliser = ObsNormaliser.load(norm_path) if norm_path.exists() else None
    info_path = run_dir / POLICY_INFO
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    history = int(info.get("obs_history", 0))
    return PPOPolicy(model, normaliser, direct=direct, history=history)


def load_expert_policy(run_dir: str | Path) -> PPOPolicy:
    """Load the PPO expert that labels states for BC and DAgger.

    The expert is asked about single states, often out of order, so it must
    not depend on what came before.
    """
    expert = load_ppo_policy(run_dir)
    if expert.history is not None:
        raise ValueError(f"the expert in {run_dir} uses observation history, use one without")
    return expert
