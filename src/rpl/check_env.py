"""Quick check that the environment works before we train anything.

    python -m rpl.check_env --config configs/env.yaml

It prints the versions and the first observation, then runs two dumb
policies (zero torque and random actions) for 100 episodes each. Their
success rates are the floor that any trained policy has to beat.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable

import gymnasium as gym
import mujoco
import numpy as np

import rpl
from rpl.config import env_config_from_dict, load_yaml
from rpl.envs import make_env
from rpl.seeding import set_global_seeds

Policy = Callable[[np.ndarray], np.ndarray]


def run_episodes(env: gym.Env, policy: Policy, n_episodes: int, seed: int) -> dict[str, float]:
    """Run n episodes, seeding episode i with seed + i, and summarise the results."""
    final_distances: list[float] = []
    successes: list[bool] = []
    lengths: list[int] = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        steps = 0
        info: dict = {}
        while not done:
            obs, _, terminated, truncated, info = env.step(policy(obs))
            done = terminated or truncated
            steps += 1
        final_distances.append(info["final_distance"])
        successes.append(info["is_success"])
        lengths.append(steps)
    d = np.asarray(final_distances)
    return {
        "success_rate": float(np.mean(successes)),
        "final_distance_mean": float(d.mean()),
        "final_distance_std": float(d.std()),
        "episode_length_mean": float(np.mean(lengths)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/env.yaml")
    args = parser.parse_args()

    raw = load_yaml(args.config)
    cfg = env_config_from_dict(raw)
    check = raw.get("check", {})
    seed = int(check.get("seed", 0))
    n_episodes = int(check.get("n_episodes", 100))

    set_global_seeds(seed)
    env = make_env(cfg)
    env.action_space.seed(seed)

    print(f"rpl {rpl.__version__} | gymnasium {gym.__version__} | mujoco {mujoco.__version__}")
    print(
        f"env: {cfg.env_id}, max steps {cfg.max_episode_steps}, "
        f"success < {cfg.success_threshold_m * 100:.1f} cm at final step"
    )
    print(f"observation shape: {env.observation_space.shape}, action space: {env.action_space}")

    obs, info = env.reset(seed=seed)
    print(f"first obs (seed {seed}): {np.array2string(obs, precision=3)}")
    print(f"start distance: {info['distance'] * 100:.2f} cm")

    action_shape = env.action_space.shape
    assert action_shape is not None
    zero_action = np.zeros(action_shape, dtype=np.float32)
    policies: dict[str, Policy] = {
        "zero": lambda _obs: zero_action,
        "random": lambda _obs: env.action_space.sample(),
    }
    for name, policy in policies.items():
        stats = run_episodes(env, policy, n_episodes, seed=seed)
        print(
            f"{name:>6} policy, {n_episodes} episodes: "
            f"success {stats['success_rate'] * 100:.1f}% | "
            f"final dist {stats['final_distance_mean'] * 100:.2f} "
            f"+/- {stats['final_distance_std'] * 100:.2f} cm | "
            f"length {stats['episode_length_mean']:.0f}"
        )
    env.close()


if __name__ == "__main__":
    main()
