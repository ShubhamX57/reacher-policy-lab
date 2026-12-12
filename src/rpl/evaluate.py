"""Shared evaluation code. Every policy in the project is scored by this file.

The same metrics, the same test seeds and the same file formats are used for
PPO, BC and DAgger, so their numbers can be compared directly.

Metrics for one episode:
    final_distance   fingertip to target distance at the last step (m)
    success          final_distance < success threshold (2 cm by default)
    episode_return   sum of the env reward
    smoothness       mean squared change between consecutive actions.
                     0 means the action never changes. Lower is smoother.
    expert_gap       optional. Mean of ||a - a_expert||^2 over the states this
                     policy visits, where a_expert is what the expert would have
                     done in the same state. The expert is only asked, it never
                     acts. This is how we see distribution shift: a cloned policy
                     can match the expert well on the expert's own states but
                     badly on the states it drives itself into.

Robustness score (see robustness_score below): the policy is tested again under
several kinds of shifted physics, and the score is its mean success rate over
those shifted conditions. rpl.robustness runs this for every policy.

Seeds: we keep three separate seed ranges so nothing used for choosing or
plotting during training is reused for the final test.
    0 to 99_999            check_env, training env seeds, demo collection
    500_000 onwards        validation episodes for learning curves
    1_000_000 onwards      final test episodes (only used for reported numbers)

Run from the command line to score one policy, for example:

    python -m rpl.evaluate --policy ppo --run-dir runs/ppo/seed_0 --out results/check
    python -m rpl.evaluate --policy bc --model runs/bc/n_50/seed_0/policy.pt \
        --expert-run-dir runs/ppo/seed_3 --out results/check_bc
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from rpl.config import EnvConfig, env_config_from_dict, load_yaml
from rpl.envs import action_dim, make_env

Policy = Callable[[np.ndarray], np.ndarray]

VALIDATION_SEED_START = 500_000
TEST_SEED_START = 1_000_000


def validation_seeds(n: int) -> list[int]:
    return list(range(VALIDATION_SEED_START, VALIDATION_SEED_START + n))


def final_test_seeds(n: int) -> list[int]:
    return list(range(TEST_SEED_START, TEST_SEED_START + n))


@dataclass(frozen=True)
class EpisodeResult:
    seed: int
    final_distance: float
    success: bool
    episode_return: float
    smoothness: float
    length: int
    expert_gap: float | None = None


def action_smoothness(actions: np.ndarray) -> float:
    """Mean of ||a_t - a_(t-1)||^2 over the episode. Returns 0 for fewer than 2 actions."""
    actions = np.asarray(actions, dtype=np.float64)
    if actions.ndim != 2:
        raise ValueError(f"actions must be 2-D (steps, action_dim), got shape {actions.shape}")
    if len(actions) < 2:
        return 0.0
    diffs = np.diff(actions, axis=0)
    return float(np.mean(np.sum(diffs**2, axis=1)))


def run_episode(
    env: gym.Env, policy: Policy, seed: int, expert: Policy | None = None
) -> EpisodeResult:
    """Play one full episode with the given reset seed.

    If `expert` is given, it is asked for its action at every state the policy
    visits, and the squared difference is averaged into expert_gap.

    A policy with a reset() method (one that remembers earlier steps) is reset
    before the episode starts.
    """
    for p in (policy, expert):
        reset = getattr(p, "reset", None)
        if callable(reset):
            reset()
    obs, _ = env.reset(seed=seed)
    actions: list[np.ndarray] = []
    gaps: list[float] = []
    total_reward = 0.0
    info: dict[str, Any] = {}
    done = False
    while not done:
        action = np.asarray(policy(obs), dtype=np.float32)
        if expert is not None:
            expert_action = np.asarray(expert(obs), dtype=np.float32)
            gaps.append(float(np.sum((action - expert_action) ** 2)))
        actions.append(action)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        done = terminated or truncated
    return EpisodeResult(
        seed=seed,
        final_distance=float(info["final_distance"]),
        success=bool(info["is_success"]),
        episode_return=total_reward,
        smoothness=action_smoothness(np.stack(actions)),
        length=len(actions),
        expert_gap=float(np.mean(gaps)) if gaps else None,
    )


def evaluate_policy(
    env: gym.Env, policy: Policy, seeds: Sequence[int], expert: Policy | None = None
) -> list[EpisodeResult]:
    return [run_episode(env, policy, s, expert=expert) for s in seeds]


def summarise(results: Sequence[EpisodeResult]) -> dict[str, float]:
    """Average the per-episode metrics. Standard deviations here are over episodes."""
    if not results:
        raise ValueError("no episodes to summarise")
    dist = np.array([r.final_distance for r in results])
    out: dict[str, float] = {
        "n_episodes": len(results),
        "success_rate": float(np.mean([r.success for r in results])),
        "final_distance_mean": float(dist.mean()),
        "final_distance_std": float(dist.std()),
        "final_distance_median": float(np.median(dist)),
        "return_mean": float(np.mean([r.episode_return for r in results])),
        "smoothness_mean": float(np.mean([r.smoothness for r in results])),
    }
    gaps = [r.expert_gap for r in results if r.expert_gap is not None]
    if gaps:
        out["expert_gap_mean"] = float(np.mean(gaps))
    return out


def across_seeds(values: Sequence[float]) -> dict[str, float]:
    """Mean and spread of one metric across training seeds.

    std uses ddof=1 (sample standard deviation) because the seeds are a small
    sample of what training could produce. With one seed, std is reported as nan.
    """
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        raise ValueError("no values")
    std = float(v.std(ddof=1)) if v.size > 1 else math.nan
    return {
        "mean": float(v.mean()),
        "std": std,
        "min": float(v.min()),
        "max": float(v.max()),
        "n": int(v.size),
    }


def robustness_score(default_success: float, shifted_success: Sequence[float]) -> dict[str, float]:
    """Sum up how well one policy copes with shifted physics.

    default_success is the success rate (0 to 1) with the normal physics.
    shifted_success holds one success rate per shifted condition, all tested
    on the same episode seeds.

    Returns:
        robustness_score  mean success over the shifted conditions. This is the
                          main number. A policy that fails everywhere cannot
                          score well, unlike a pure ratio.
        retained          robustness_score / default_success, the share of its
                          normal performance that survives. nan if
                          default_success is 0.
        worst_success     success in the hardest condition for this policy.
    """
    shifted = np.asarray(shifted_success, dtype=np.float64)
    if shifted.size == 0:
        raise ValueError("need at least one shifted condition")
    values = np.append(shifted, default_success)
    if np.any(values < 0) or np.any(values > 1):
        raise ValueError("success rates must be between 0 and 1")
    score = float(shifted.mean())
    return {
        "default_success": float(default_success),
        "robustness_score": score,
        "retained": score / default_success if default_success > 0 else math.nan,
        "worst_success": float(shifted.min()),
    }


def save_json(data: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")


def load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def save_episodes_csv(results: Sequence[EpisodeResult], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(EpisodeResult.__dataclass_fields__)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in results:
            writer.writerow(asdict(r))


def evaluate_and_save(
    policy: Policy,
    env_cfg: EnvConfig,
    n_episodes: int,
    out_dir: str | Path,
    expert: Policy | None = None,
) -> dict[str, float]:
    """Score a policy on the fixed test seeds and write test_metrics.json and test_episodes.csv."""
    env = make_env(env_cfg)
    try:
        results = evaluate_policy(env, policy, final_test_seeds(n_episodes), expert=expert)
    finally:
        env.close()
    summary = summarise(results)
    out_dir = Path(out_dir)
    save_json(summary, out_dir / "test_metrics.json")
    save_episodes_csv(results, out_dir / "test_episodes.csv")
    return summary


def main() -> None:
    from rpl.bc import BCPolicy
    from rpl.policies import RandomPolicy, ZeroPolicy, load_expert_policy, load_ppo_policy

    parser = argparse.ArgumentParser(description="Score a policy on the fixed test seeds.")
    parser.add_argument("--policy", choices=["ppo", "bc", "zero", "random"], required=True)
    parser.add_argument("--run-dir", help="folder with model.zip and obs_norm.npz (for ppo)")
    parser.add_argument("--model", help="policy.pt file (for bc)")
    parser.add_argument("--expert-run-dir", help="PPO run folder, to also report expert_gap")
    parser.add_argument("--config", default="configs/env.yaml")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--out", required=True, help="folder to write the results into")
    args = parser.parse_args()

    env_cfg = env_config_from_dict(load_yaml(args.config))
    policy: Policy
    if args.policy == "ppo":
        if not args.run_dir:
            parser.error("--run-dir is needed for --policy ppo")
        policy = load_ppo_policy(args.run_dir)
    elif args.policy == "bc":
        if not args.model:
            parser.error("--model is needed for --policy bc")
        policy = BCPolicy.load(args.model)
    elif args.policy == "zero":
        policy = ZeroPolicy(action_dim(env_cfg))
    else:
        policy = RandomPolicy(seed=0, action_dim=action_dim(env_cfg))

    expert = load_expert_policy(args.expert_run_dir) if args.expert_run_dir else None
    summary = evaluate_and_save(policy, env_cfg, args.episodes, args.out, expert=expert)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
