"""Shifted physics, noise, delay and domain randomisation for Reacher-v5.

This is how we get a small taste of the sim-to-real gap: a policy trained in
one simulator is tested in a simulator with different physics.

What can be changed (all relative to the default Reacher model):
    mass_scale       heavier arm. Scales the mass and inertia of the arm's links
                     and the fingertip, and the joint armature. The armature is
                     the motor's rotor inertia. In Reacher it is 1.0, which is
                     thousands of times the links' own inertia, so scaling the
                     link masses alone would change almost nothing.
    link_mass_scale  only the links and fingertip, not the armature. Kept so we
                     can show the point above with a real number.
    damping_scale    scales the viscous damping of both arm joints (default 1.0)
    friction         dry friction (MuJoCo frictionloss) added to both arm joints
    action_noise_std Gaussian noise added to every action before it is applied,
                     then clipped to [-1, 1]
    action_delay_steps  each action is applied this many steps late (one step
                     is 0.02 s). Until the first real action comes through
                     the arm gets zero actions.
    obs_noise_std    Gaussian noise added to every observation the policy
                     sees, like a noisy sensor. The same std is used for every
                     entry. Success is still measured on the true positions.

Randomness is seeded from the env reset seed, so the same test episode gets
the same noise for every policy we compare.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, fields
from typing import Any, SupportsFloat

import gymnasium as gym
import mujoco
import numpy as np

NOISE_STREAM = 7_001  # extra number mixed into seeds so noise and physics use separate streams
PHYSICS_STREAM = 7_002
OBS_NOISE_STREAM = 7_003
INTEGER_FIELDS = ("action_delay_steps",)


def arm_names(model: Any) -> tuple[list[str], list[str]]:
    """The arm's bodies and joints, found by Reacher's naming.

    Bodies are body0, body1, ... and the fingertip. Joints are joint0, joint1, ...
    This works for Reacher-v5 (2 joints) and for rpl/Reacher3-v0 (3 joints).
    """

    def count(kind: Any, prefix: str) -> int:
        n = 0
        while mujoco.mj_name2id(model, kind, f"{prefix}{n}") >= 0:
            n += 1
        return n

    n_bodies = count(mujoco.mjtObj.mjOBJ_BODY, "body")
    n_joints = count(mujoco.mjtObj.mjOBJ_JOINT, "joint")
    has_tip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "fingertip") >= 0
    if n_bodies == 0 or n_bodies != n_joints or not has_tip:
        raise ValueError("this env does not look like Reacher (arm bodies or joints missing)")
    bodies = [f"body{i}" for i in range(n_bodies)] + ["fingertip"]
    return bodies, [f"joint{i}" for i in range(n_joints)]


@dataclass(frozen=True)
class PhysicsShift:
    mass_scale: float = 1.0
    link_mass_scale: float = 1.0
    damping_scale: float = 1.0
    friction: float = 0.0
    action_noise_std: float = 0.0
    action_delay_steps: int = 0
    obs_noise_std: float = 0.0

    def __post_init__(self) -> None:
        for name in ("mass_scale", "link_mass_scale", "damping_scale"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be > 0")
        for name in ("friction", "action_noise_std", "obs_noise_std"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")
        delay = self.action_delay_steps
        if isinstance(delay, bool) or delay < 0 or float(delay) != int(delay):
            raise ValueError("action_delay_steps must be a whole number >= 0")
        # YAML or a range may give 2.0. Store it as the int 2.
        object.__setattr__(self, "action_delay_steps", int(delay))

    @property
    def is_nominal(self) -> bool:
        return self == PhysicsShift()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PhysicsShift:
        """Build a shift from a config dict, e.g. {"damping_scale": 4}."""
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown shift keys: {sorted(unknown)}")
        values: dict[str, Any] = {}
        for k, v in data.items():
            values[k] = v if k in INTEGER_FIELDS else float(v)
        return cls(**values)


@dataclass(frozen=True)
class RandomisationRanges:
    """Uniform ranges (low, high) for each shift. A range like (1.0, 1.0) switches it off."""

    mass_scale: tuple[float, float] = (1.0, 1.0)
    link_mass_scale: tuple[float, float] = (1.0, 1.0)
    damping_scale: tuple[float, float] = (1.0, 1.0)
    friction: tuple[float, float] = (0.0, 0.0)
    action_noise_std: tuple[float, float] = (0.0, 0.0)
    action_delay_steps: tuple[int, int] = (0, 0)
    obs_noise_std: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        for f in fields(self):
            low, high = getattr(self, f.name)
            if low > high:
                raise ValueError(f"{f.name}: low {low} is above high {high}")
        # Building the extreme shifts runs the same checks as PhysicsShift.
        PhysicsShift(**{f.name: getattr(self, f.name)[0] for f in fields(self)})
        PhysicsShift(**{f.name: getattr(self, f.name)[1] for f in fields(self)})

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RandomisationRanges:
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown randomisation keys: {sorted(unknown)}")
        ranges: dict[str, Any] = {}
        for k, (low, high) in data.items():
            cast = int if k in INTEGER_FIELDS else float
            ranges[k] = (cast(low), cast(high))
        return cls(**ranges)

    def sample(self, rng: np.random.Generator) -> PhysicsShift:
        """Draw one shift. Whole numbers for the delay, uniform for the rest.

        Fields whose range is a single value use no random numbers, so adding a
        new field that is switched off does not change what the others get.
        """
        values: dict[str, Any] = {}
        for f in fields(self):
            low, high = getattr(self, f.name)
            if high <= low:
                values[f.name] = low
            elif f.name in INTEGER_FIELDS:
                values[f.name] = int(rng.integers(low, high + 1))
            else:
                values[f.name] = float(rng.uniform(low, high))
        return PhysicsShift(**values)

    def contains(self, shift: PhysicsShift) -> bool:
        """True if every value of the shift lies inside its range."""
        return all(
            getattr(self, f.name)[0] <= getattr(shift, f.name) <= getattr(self, f.name)[1]
            for f in fields(self)
        )


class PhysicsShiftWrapper(gym.Wrapper):
    """Apply a fixed PhysicsShift to a Reacher env.

    A new action delay takes effect at the next reset.
    """

    def __init__(self, env: gym.Env, shift: PhysicsShift = PhysicsShift()) -> None:
        super().__init__(env)
        model = env.unwrapped.model  # type: ignore[attr-defined]
        bodies, joints = arm_names(model)
        self._bodies = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in bodies]
        joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in joints]
        self._dofs = [int(model.jnt_dofadr[j]) for j in joint_ids]
        self._nominal = {
            "body_mass": model.body_mass.copy(),
            "body_inertia": model.body_inertia.copy(),
            "dof_damping": model.dof_damping.copy(),
            "dof_frictionloss": model.dof_frictionloss.copy(),
            "dof_armature": model.dof_armature.copy(),
        }
        self.noise_rng = np.random.default_rng(NOISE_STREAM)
        self.obs_noise_rng = np.random.default_rng(OBS_NOISE_STREAM)
        self.pending: deque[np.ndarray] = deque()
        self.shift = shift
        self.set_shift(shift)

    def set_shift(self, shift: PhysicsShift) -> None:
        """Reset the model to its default values, then apply the shift."""
        model = self.env.unwrapped.model  # type: ignore[attr-defined]
        for name, value in self._nominal.items():
            getattr(model, name)[:] = value
        body_scale = shift.mass_scale * shift.link_mass_scale
        for b in self._bodies:
            model.body_mass[b] *= body_scale
            model.body_inertia[b] *= body_scale
        for d in self._dofs:
            model.dof_armature[d] *= shift.mass_scale
            model.dof_damping[d] *= shift.damping_scale
            model.dof_frictionloss[d] += shift.friction
        self.shift = shift

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self.noise_rng = np.random.default_rng([seed, NOISE_STREAM])
            self.obs_noise_rng = np.random.default_rng([seed, OBS_NOISE_STREAM])
        obs, info = self.env.reset(seed=seed, options=options)
        shape = self.action_space.shape
        assert shape is not None
        zero = np.zeros(shape, dtype=np.float32)
        self.pending = deque([zero] * self.shift.action_delay_steps)
        info["physics"] = asdict(self.shift)
        return self.observe(obs), info

    def observe(self, obs: np.ndarray) -> np.ndarray:
        """What the policy sees: the true observation plus sensor noise, if any."""
        if self.shift.obs_noise_std > 0:
            noise = self.obs_noise_rng.normal(0.0, self.shift.obs_noise_std, size=obs.shape)
            obs = (obs + noise).astype(obs.dtype)
        return obs

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, SupportsFloat, bool, bool, dict[str, Any]]:
        # With no shift the action and observation go through untouched, so the
        # nominal condition gives exactly the same episodes as an unwrapped env.
        if self.shift.action_delay_steps > 0:
            self.pending.append(np.asarray(action, dtype=np.float32))
            action = self.pending.popleft()
        if self.shift.action_noise_std > 0:
            action = np.asarray(action, dtype=np.float32)
            noise = self.noise_rng.normal(0.0, self.shift.action_noise_std, size=action.shape)
            low, high = self.action_space.low, self.action_space.high  # type: ignore[attr-defined]
            action = np.clip(action + noise, low, high).astype(np.float32)
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self.observe(obs), reward, terminated, truncated, info


class DomainRandomisationWrapper(PhysicsShiftWrapper):
    """Sample new physics from the ranges at the start of every episode.

    The policy is not told which physics it got. It has to work for all of them.
    """

    def __init__(self, env: gym.Env, ranges: RandomisationRanges) -> None:
        super().__init__(env)
        self.ranges = ranges
        self.physics_rng = np.random.default_rng(PHYSICS_STREAM)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            self.physics_rng = np.random.default_rng([seed, PHYSICS_STREAM])
        self.set_shift(self.ranges.sample(self.physics_rng))
        return super().reset(seed=seed, options=options)
