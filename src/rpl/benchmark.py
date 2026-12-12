"""Measure how fast the simulator, the policies and the evaluation run.

    python -m rpl.benchmark
    python -m rpl.benchmark --profile

--profile also saves a cProfile report of one PPO evaluation.

What it measures:
    env steps per second   plain env, the physics shift wrapper with action
                           noise on, and the domain randomisation wrapper.
                           Random actions, so only the simulator is timed.
    policy call time       microseconds for one action from one observation,
                           which is what a controller running at 50 Hz pays
                           every step (Reacher's step is 0.02 s). PPO is timed
                           twice: calling its actor directly, as rpl does, and
                           through SB3's model.predict.
    evaluation time        seconds to play the 100 test episodes.

Each timing is repeated and the median is kept, so one slow run (the OS doing
something else) does not decide the result. Numbers depend on the machine, so
the output also records the platform and library versions.

Writes results/benchmark/benchmark.json, and profile.txt with --profile.
"""

from __future__ import annotations

import argparse
import cProfile
import io
import platform
import pstats
import statistics
import time
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
import torch

from rpl.config import EnvConfig, env_config_from_dict, load_yaml
from rpl.envs import action_dim, make_env
from rpl.evaluate import Policy, evaluate_policy, final_test_seeds, save_json
from rpl.policies import ZeroPolicy
from rpl.randomise import (
    DomainRandomisationWrapper,
    PhysicsShift,
    PhysicsShiftWrapper,
    RandomisationRanges,
)

# Ranges used only to time the DR wrapper. Same as configs/ppo_dr.yaml.
BENCH_RANGES = RandomisationRanges(
    mass_scale=(0.7, 1.5),
    damping_scale=(0.5, 4.0),
    friction=(0.0, 4.0),
    action_noise_std=(0.0, 0.05),
)


def median_of(repeats: int, fn: Callable[[], float]) -> float:
    if repeats <= 0:
        raise ValueError("repeats must be > 0")
    return statistics.median(fn() for _ in range(repeats))


def env_steps_per_second(env: gym.Env, n_steps: int, seed: int = 0) -> float:
    """Step the env n_steps times with random actions. Resets do not count as steps."""
    if n_steps <= 0:
        raise ValueError("n_steps must be > 0")
    env.action_space.seed(seed)
    env.reset(seed=seed)
    start = time.perf_counter()
    for _ in range(n_steps):
        _, _, terminated, truncated, _ = env.step(env.action_space.sample())
        if terminated or truncated:
            env.reset()
    return n_steps / (time.perf_counter() - start)


def collect_observations(env: gym.Env, n: int, seed: int = 0) -> np.ndarray:
    """Real observations to feed the policies, so they are timed on realistic inputs."""
    env.action_space.seed(seed)
    obs, _ = env.reset(seed=seed)
    out = []
    for _ in range(n):
        out.append(obs)
        obs, _, terminated, truncated, _ = env.step(env.action_space.sample())
        if terminated or truncated:
            obs, _ = env.reset()
    return np.array(out)


def policy_call_seconds(policy: Policy, observations: np.ndarray) -> float:
    """Mean seconds for one call policy(obs), one observation at a time."""
    if len(observations) == 0:
        raise ValueError("need at least one observation")
    policy(observations[0])  # warm-up, so first-call setup is not timed
    start = time.perf_counter()
    for obs in observations:
        policy(obs)
    return (time.perf_counter() - start) / len(observations)


def evaluation_seconds(env: gym.Env, policy: Policy, seeds: Sequence[int]) -> float:
    start = time.perf_counter()
    evaluate_policy(env, policy, seeds)
    return time.perf_counter() - start


def profile_evaluation(env: gym.Env, policy: Policy, seeds: Sequence[int], top: int = 15) -> str:
    """cProfile one evaluation and return the top functions by cumulative time as text."""
    profiler = cProfile.Profile()
    profiler.runcall(evaluate_policy, env, policy, seeds)
    text = io.StringIO()
    pstats.Stats(profiler, stream=text).sort_stats("cumulative").print_stats(top)
    return text.getvalue()


def load_policies(
    ppo_run: str | None, mlp_model: str | None, n_actions: int = 2
) -> dict[str, Policy]:
    """The zero policy always, plus PPO (two ways) and the MLP if their files exist."""
    policies: dict[str, Policy] = {"zero": ZeroPolicy(n_actions)}
    if ppo_run and (Path(ppo_run) / "model.zip").is_file():
        from rpl.policies import PPOPolicy, load_ppo_policy

        ppo = load_ppo_policy(ppo_run)
        policies["ppo"] = ppo
        # The same network through SB3's predict, to show what calling it directly saves
        policies["ppo_via_predict"] = PPOPolicy(
            ppo.model, ppo.normaliser, direct=False, history=ppo.history_length
        )
    elif ppo_run:
        print(f"no PPO model in {ppo_run}, skipping it")
    if mlp_model and Path(mlp_model).is_file():
        from rpl.bc import BCPolicy

        policies["mlp"] = BCPolicy.load(mlp_model)
    elif mlp_model:
        print(f"no MLP policy at {mlp_model}, skipping it")
    return policies


def machine_info() -> dict[str, Any]:
    return {
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "mujoco": mujoco.__version__,
        "gymnasium": gym.__version__,
    }


def run_benchmark(
    env_cfg: EnvConfig,
    policies: dict[str, Policy],
    n_steps: int,
    n_episodes: int,
    repeats: int,
) -> dict[str, Any]:
    envs: dict[str, Callable[[], gym.Env]] = {
        "plain": lambda: make_env(env_cfg),
        "shift_wrapper_with_noise": lambda: PhysicsShiftWrapper(
            make_env(env_cfg), PhysicsShift(mass_scale=2.0, action_noise_std=0.1)
        ),
        "domain_randomisation": lambda: DomainRandomisationWrapper(make_env(env_cfg), BENCH_RANGES),
    }
    steps: dict[str, float] = {}
    for name, factory in envs.items():
        env = factory()
        steps[name] = median_of(repeats, partial(env_steps_per_second, env, n_steps))
        env.close()

    env = make_env(env_cfg)
    observations = collect_observations(env, 1_000)
    seeds = final_test_seeds(n_episodes)
    calls: dict[str, float] = {}
    evals: dict[str, float] = {}
    for name, policy in policies.items():
        calls[name] = median_of(repeats, partial(policy_call_seconds, policy, observations))
        evals[name] = median_of(repeats, partial(evaluation_seconds, env, policy, seeds))
    env.close()

    return {
        "machine": machine_info(),
        "settings": {"n_steps": n_steps, "n_episodes": n_episodes, "repeats": repeats},
        "env_steps_per_second": steps,
        "policy_call_microseconds": {k: v * 1e6 for k, v in calls.items()},
        "evaluation_seconds": evals,
    }


def print_report(result: dict[str, Any]) -> None:
    m = result["machine"]
    print(f"machine: {m['platform']}, Python {m['python']}, torch threads {m['torch_threads']}")
    print("\nenv steps per second (random actions)")
    for name, v in result["env_steps_per_second"].items():
        print(f"  {name:<26} {v:>10,.0f}")
    n = result["settings"]["n_episodes"]
    print(f"\npolicy             | one action (us) | {n} test episodes (s)")
    for name, us in result["policy_call_microseconds"].items():
        print(f"  {name:<16} | {us:>15.1f} | {result['evaluation_seconds'][name]:>8.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Time the simulator, policies and evaluation.")
    parser.add_argument("--config", default="configs/env.yaml")
    parser.add_argument("--ppo-run", default="runs/ppo/seed_3")
    parser.add_argument("--mlp-model", default="runs/bc/n_100/seed_0/policy.pt")
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", default="results/benchmark")
    parser.add_argument("--profile", action="store_true", help="also profile a PPO evaluation")
    args = parser.parse_args()

    torch.set_num_threads(1)  # the same setting training and evaluation use
    env_cfg = env_config_from_dict(load_yaml(args.config))
    policies = load_policies(args.ppo_run, args.mlp_model, action_dim(env_cfg))
    result = run_benchmark(env_cfg, policies, args.steps, args.episodes, args.repeats)
    out = Path(args.out)
    save_json(result, out / "benchmark.json")
    print_report(result)

    if args.profile:
        name = "ppo" if "ppo" in policies else next(iter(policies))
        env = make_env(env_cfg)
        report = profile_evaluation(env, policies[name], final_test_seeds(args.episodes))
        env.close()
        (out / "profile.txt").write_text(f"profile of evaluating {name}\n\n{report}")
        print(f"\nwrote {out / 'profile.txt'}")
    print(f"wrote {out / 'benchmark.json'}")


if __name__ == "__main__":
    main()
