"""Record expert demonstrations for behaviour cloning.

    python -m rpl.collect_demos --config configs/bc.yaml

The expert is the saved PPO policy named in the config. For every step we
store the observation the expert saw and the action it chose. Episode i of the
training demos is reset with seed seed_start + i, so the same config always
gives exactly the same demos. Validation demos come from a separate seed range
and are only used to measure how well BC copies the expert on expert states.

Demos are saved as .npz files in data/ (not committed to git).
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np

from rpl.config import EnvConfig
from rpl.envs import make_env

Policy = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class DemoSet:
    """Flat arrays of (observation, expert action) pairs, plus per-episode info.

    obs[i] and actions[i] belong to episode episode_index[i]. Episodes are
    numbered 0 to n_episodes - 1 in the order they were recorded.
    """

    obs: np.ndarray  # (n_steps, obs_dim) float32
    actions: np.ndarray  # (n_steps, act_dim) float32
    episode_index: np.ndarray  # (n_steps,) int64
    episode_seeds: np.ndarray  # (n_episodes,) int64
    episode_success: np.ndarray  # (n_episodes,) bool
    episode_final_distance: np.ndarray  # (n_episodes,) float64

    @property
    def n_episodes(self) -> int:
        return len(self.episode_seeds)

    @property
    def n_steps(self) -> int:
        return len(self.obs)

    def select_episodes(self, episodes: Sequence[int]) -> DemoSet:
        """Keep only the given episodes, renumbered 0, 1, 2, ... in the order given."""
        episodes = [int(e) for e in episodes]
        if len(set(episodes)) != len(episodes):
            raise ValueError("episode list has duplicates")
        if any(e < 0 or e >= self.n_episodes for e in episodes):
            raise IndexError("episode index out of range")
        rows = [np.flatnonzero(self.episode_index == e) for e in episodes]
        new_index = np.concatenate([np.full(len(r), i) for i, r in enumerate(rows)])
        all_rows = np.concatenate(rows)
        idx = np.asarray(episodes)
        return DemoSet(
            obs=self.obs[all_rows],
            actions=self.actions[all_rows],
            episode_index=new_index.astype(np.int64),
            episode_seeds=self.episode_seeds[idx],
            episode_success=self.episode_success[idx],
            episode_final_distance=self.episode_final_distance[idx],
        )

    def concat(self, other: DemoSet) -> DemoSet:
        """Append another DemoSet. Its episodes are numbered after this set's episodes."""
        return DemoSet(
            obs=np.concatenate([self.obs, other.obs]),
            actions=np.concatenate([self.actions, other.actions]),
            episode_index=np.concatenate(
                [self.episode_index, other.episode_index + self.n_episodes]
            ),
            episode_seeds=np.concatenate([self.episode_seeds, other.episode_seeds]),
            episode_success=np.concatenate([self.episode_success, other.episode_success]),
            episode_final_distance=np.concatenate(
                [self.episode_final_distance, other.episode_final_distance]
            ),
        )

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            obs=self.obs,
            actions=self.actions,
            episode_index=self.episode_index,
            episode_seeds=self.episode_seeds,
            episode_success=self.episode_success,
            episode_final_distance=self.episode_final_distance,
        )

    @classmethod
    def load(cls, path: str | Path) -> DemoSet:
        with np.load(path) as d:
            return cls(**{k: d[k].copy() for k in d.files})


def record_episode(
    env: gym.Env,
    expert: Policy,
    seed: int,
    actor: Policy | None = None,
    expert_prob: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, bool, float]:
    """Run one episode and record the expert's action for every state.

    By default the expert also drives the arm. If `actor` is given, the actor
    drives and the expert only labels the states the actor reaches (this is
    what DAgger needs). With expert_prob > 0, each step is driven by the expert
    with that probability and by the actor otherwise. Success and final
    distance always describe the episode that was actually played.
    """
    if not 0.0 <= expert_prob <= 1.0:
        raise ValueError("expert_prob must be between 0 and 1")
    if actor is not None and expert_prob > 0 and rng is None:
        raise ValueError("pass an rng when mixing expert and actor")
    obs, _ = env.reset(seed=seed)
    observations: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    info: dict = {}
    done = False
    while not done:
        label = np.asarray(expert(obs), dtype=np.float32)
        observations.append(np.asarray(obs, dtype=np.float32))
        actions.append(label)
        if actor is None:
            played = label
        else:
            use_expert = rng is not None and expert_prob > 0 and rng.random() < expert_prob
            played = label if use_expert else np.asarray(actor(obs), dtype=np.float32)
        obs, _, terminated, truncated, info = env.step(played)
        done = terminated or truncated
    return (
        np.stack(observations),
        np.stack(actions),
        bool(info["is_success"]),
        float(info["final_distance"]),
    )


def collect_demos(
    expert: Policy,
    env_cfg: EnvConfig,
    seeds: Sequence[int],
    actor: Policy | None = None,
    expert_prob: float = 0.0,
    rng: np.random.Generator | None = None,
) -> DemoSet:
    """Record one episode per seed. See record_episode for what `actor` does."""
    env = make_env(env_cfg)
    obs_list, act_list, idx_list, success, final_dist = [], [], [], [], []
    try:
        for i, seed in enumerate(seeds):
            obs, act, ok, dist = record_episode(env, expert, seed, actor, expert_prob, rng)
            obs_list.append(obs)
            act_list.append(act)
            idx_list.append(np.full(len(obs), i, dtype=np.int64))
            success.append(ok)
            final_dist.append(dist)
    finally:
        env.close()
    return DemoSet(
        obs=np.concatenate(obs_list),
        actions=np.concatenate(act_list),
        episode_index=np.concatenate(idx_list),
        episode_seeds=np.asarray(seeds, dtype=np.int64),
        episode_success=np.asarray(success, dtype=bool),
        episode_final_distance=np.asarray(final_dist, dtype=np.float64),
    )


def main() -> None:
    from rpl.bc import load_bc_config
    from rpl.policies import load_expert_policy

    parser = argparse.ArgumentParser(description="Record expert demos for BC.")
    parser.add_argument("--config", default="configs/bc.yaml")
    args = parser.parse_args()

    env_cfg, cfg = load_bc_config(args.config)
    expert = load_expert_policy(cfg.expert_run_dir)

    for name, start, n, path in [
        ("train", cfg.demo_seed_start, cfg.demo_episodes, cfg.demo_path),
        ("validation", cfg.val_demo_seed_start, cfg.val_demo_episodes, cfg.val_demo_path),
    ]:
        demos = collect_demos(expert, env_cfg, list(range(start, start + n)))
        demos.save(path)
        print(
            f"{name}: {demos.n_episodes} episodes, {demos.n_steps} steps "
            f"(seeds {start} to {start + n - 1}) | expert success "
            f"{demos.episode_success.mean() * 100:.1f}% | mean final dist "
            f"{demos.episode_final_distance.mean() * 100:.2f} cm | saved to {path}"
        )


if __name__ == "__main__":
    main()
