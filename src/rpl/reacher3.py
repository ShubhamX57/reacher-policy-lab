"""A 3-joint version of Reacher, built for this project.

    import rpl.envs  # registers it
    env = gymnasium.make("rpl/Reacher3-v0")

The arm is described in rpl/assets/reacher3.xml. The task is the same as
Reacher-v5: move the fingertip to a target that appears at a random place each
episode. What changes:

    joints       3 instead of 2, so any reachable point can be reached in many
                 arm poses. The policy has to settle on one.
    actions      3 torques in [-1, 1], with motors that get weaker towards the
                 tip (gear 200, 150 and 100).
    targets      uniform over a ring from 5 to 20 cm around the base. The inner
                 limit keeps targets out of the base, where any arm is awkward.
    observation  13 numbers: cos and sin of the 3 joint angles, the target's
                 x and y, the 3 joint velocities, and fingertip minus target
                 in x and y (the last two, as in Reacher-v5).

The reward has the same form as Reacher-v5, so the two tasks can be compared:
minus the fingertip to target distance, minus the sum of squared actions.
The time limit (50 steps) and the success check come from rpl.envs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from gymnasium import utils
from gymnasium.envs.mujoco import MujocoEnv
from gymnasium.spaces import Box
from numpy.typing import NDArray

XML_PATH = Path(__file__).resolve().parent / "assets" / "reacher3.xml"
N_JOINTS = 3
ENV_ID = "rpl/Reacher3-v0"
# Looking straight down at the base, close enough that the arm fills the frame
CAMERA = {"distance": 0.6, "elevation": -90.0, "azimuth": 90.0, "lookat": np.zeros(3)}


class Reacher3Env(MujocoEnv, utils.EzPickle):
    metadata: dict[str, Any] = {
        "render_modes": ["human", "rgb_array", "depth_array", "rgbd_tuple"],
    }

    def __init__(
        self,
        frame_skip: int = 2,
        ctrl_cost_weight: float = 1.0,
        target_radius: tuple[float, float] = (0.05, 0.20),
        init_noise: float = 0.1,
        **kwargs: Any,
    ) -> None:
        low, high = target_radius
        if not 0 <= low < high <= 0.22:
            raise ValueError("target_radius must satisfy 0 <= low < high <= 0.22 (the arm's reach)")
        utils.EzPickle.__init__(
            self, frame_skip, ctrl_cost_weight, target_radius, init_noise, **kwargs
        )
        self.ctrl_cost_weight = ctrl_cost_weight
        self.target_radius = (float(low), float(high))
        self.init_noise = init_noise
        obs_space = Box(low=-np.inf, high=np.inf, shape=(4 * N_JOINTS + 1,), dtype=np.float64)
        kwargs.setdefault("default_camera_config", CAMERA)
        MujocoEnv.__init__(self, str(XML_PATH), frame_skip, observation_space=obs_space, **kwargs)
        self.metadata = {
            "render_modes": ["human", "rgb_array", "depth_array", "rgbd_tuple"],
            "render_fps": int(np.round(1.0 / self.dt)),
        }

    def fingertip_to_target(self) -> NDArray[np.float64]:
        return (self.get_body_com("fingertip") - self.get_body_com("target"))[:2]

    def step(
        self, action: NDArray[np.float32]
    ) -> tuple[NDArray[np.float64], np.float64, bool, bool, dict[str, np.float64]]:
        self.do_simulation(action, self.frame_skip)
        dist = np.linalg.norm(self.fingertip_to_target())
        ctrl_cost = self.ctrl_cost_weight * np.square(action).sum()
        reward = np.float64(-dist - ctrl_cost)
        info = {"reward_dist": np.float64(-dist), "reward_ctrl": np.float64(-ctrl_cost)}
        if self.render_mode == "human":
            self.render()
        # The time limit is added by gymnasium.make, so this never ends the episode itself
        return self._get_obs(), reward, False, False, info

    def sample_target(self) -> NDArray[np.float64]:
        """Uniform over the ring: the radius is drawn so that equal areas are equally likely."""
        low, high = self.target_radius
        radius = np.sqrt(self.np_random.uniform(low**2, high**2))
        angle = self.np_random.uniform(-np.pi, np.pi)
        return np.array([radius * np.cos(angle), radius * np.sin(angle)])

    def reset_model(self) -> NDArray[np.float64]:
        noise = self.init_noise
        qpos = self.init_qpos + self.np_random.uniform(-noise, noise, size=self.model.nq)
        qpos[N_JOINTS:] = self.sample_target()
        qvel = self.init_qvel + self.np_random.uniform(-0.005, 0.005, size=self.model.nv)
        qvel[N_JOINTS:] = 0.0
        self.set_state(qpos, qvel)
        return self._get_obs()

    def _get_obs(self) -> NDArray[np.float64]:
        angles = self.data.qpos[:N_JOINTS]
        return np.concatenate(
            [
                np.cos(angles),
                np.sin(angles),
                self.data.qpos[N_JOINTS:],
                self.data.qvel[:N_JOINTS],
                self.fingertip_to_target(),
            ]
        )
