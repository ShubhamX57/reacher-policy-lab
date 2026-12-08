"""Shifted physics, action noise and domain randomisation for Reacher-v5.

This is how we get a small taste of the sim-to-real gap: a policy trained in
one simulator is tested in a simulator with different physics.

What can be changed (all relative to the default Reacher model):
    mass_scale       heavier arm. Scales the mass and inertia of the two links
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

Randomness is seeded from the env reset seed, so the same test episode gets
the same noise for every policy we compare.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any, SupportsFloat

import gymnasium as gym
import mujoco
import numpy as np

ARM_BODIES = ("body0", "body1", "fingertip")
ARM_JOINTS = ("joint0", "joint1")
NOISE_STREAM = 7_001  # extra number mixed into seeds so noise and physics use separate streams
PHYSICS_STREAM = 7_002


@dataclass(frozen=True)
class PhysicsShift:
    mass_scale: float = 1.0
    link_mass_scale: float = 1.0
    damping_scale: float = 1.0
    friction: float = 0.0
    action_noise_std: float = 0.0

    def __post_init__(self) -> None:
        for name in ("mass_scale", "link_mass_scale", "damping_scale"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be > 0")
        if self.friction < 0 or self.action_noise_std < 0:
            raise ValueError("friction and action_noise_std must be >= 0")

    @property
    def is_nominal(self) -> bool:
        return self == PhysicsShift()


@dataclass(frozen=True)
class RandomisationRanges:
    """Uniform ranges (low, high) for each shift. A range like (1.0, 1.0) switches it off."""

    mass_scale: tuple[float, float] = (1.0, 1.0)
    link_mass_scale: tuple[float, float] = (1.0, 1.0)
    damping_scale: tuple[float, float] = (1.0, 1.0)
    friction: tuple[float, float] = (0.0, 0.0)
    action_noise_std: tuple[float, float] = (0.0, 0.0)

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
        return cls(**{k: (float(v[0]), float(v[1])) for k, v in data.items()})

    def sample(self, rng: np.random.Generator) -> PhysicsShift:
        values = {}
        for f in fields(self):
            low, high = getattr(self, f.name)
            values[f.name] = float(rng.uniform(low, high)) if high > low else low
        return PhysicsShift(**values)

    def contains(self, shift: PhysicsShift) -> bool:
        """True if every value of the shift lies inside its range."""
        return all(
            getattr(self, f.name)[0] <= getattr(shift, f.name) <= getattr(self, f.name)[1]
            for f in fields(self)
        )


class PhysicsShiftWrapper(gym.Wrapper):
    """Apply a fixed PhysicsShift to a Reacher env."""

    def __init__(self, env: gym.Env, shift: PhysicsShift = PhysicsShift()) -> None:
        super().__init__(env)
        model = env.unwrapped.model  # type: ignore[attr-defined]
        self._bodies = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in ARM_BODIES]
        joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in ARM_JOINTS]
        if min(self._bodies + joint_ids) < 0:
            raise ValueError("this env does not look like Reacher (arm bodies or joints missing)")
        self._dofs = [int(model.jnt_dofadr[j]) for j in joint_ids]
        self._nominal = {
            "body_mass": model.body_mass.copy(),
            "body_inertia": model.body_inertia.copy(),
            "dof_damping": model.dof_damping.copy(),
            "dof_frictionloss": model.dof_frictionloss.copy(),
            "dof_armature": model.dof_armature.copy(),
        }
        self.noise_rng = np.random.default_rng(NOISE_STREAM)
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
        obs, info = self.env.reset(seed=seed, options=options)
        info["physics"] = asdict(self.shift)
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, SupportsFloat, bool, bool, dict[str, Any]]:
        # With no noise the action goes through untouched, so the nominal
        # condition gives exactly the same episodes as an unwrapped env.
        if self.shift.action_noise_std > 0:
            action = np.asarray(action, dtype=np.float32)
            noise = self.noise_rng.normal(0.0, self.shift.action_noise_std, size=action.shape)
            low, high = self.action_space.low, self.action_space.high  # type: ignore[attr-defined]
            action = np.clip(action + noise, low, high).astype(np.float32)
        return self.env.step(action)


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
