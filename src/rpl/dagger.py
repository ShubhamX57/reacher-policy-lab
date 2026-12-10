"""DAgger (Dataset Aggregation), written from scratch on top of our BC code.

    python -m rpl.dagger --config configs/dagger.yaml
    python -m rpl.dagger --config configs/dagger.yaml --budgets 10 --seeds 0

BC only learns from states the expert visited. When the cloned policy makes
a small mistake it reaches states that are not in its data, so it can make
bigger mistakes there. DAgger fixes this by collecting data where the learner
actually goes:

    round 0: train BC on a few expert demo episodes
    round r: let the current policy play some episodes, ask the expert what
             it would have done in every state the policy visited, add these
             (state, expert action) pairs to the dataset, retrain from scratch

In the original DAgger paper the policy that plays in round r is a mix: at
each step the expert acts with probability beta_r and the learner otherwise,
with beta_r = beta_decay ** r. Early rounds then stay closer to sensible states
while still showing the learner's own mistakes. Whoever acts, every state is
labelled with the expert's action. beta_decay = 0 gives "pure" DAgger, where
the learner always drives from round 1 on.

Fair comparison with BC. A budget of B means B episodes worth of expert
labels in total (B x 50 labels), the same unit as BC's demo count. The budget
is split evenly over the rounds. DAgger uses the same network, the same
training settings (read from the BC config), the same expert and the same
test episodes. The final policy is trained once on all the data with the same
number of gradient steps as BC. Two differences are real and are reported:
DAgger trains n_rounds times in total, and it needs to run the learner in the
environment and ask the expert questions while it runs, which BC does not.
"""

from __future__ import annotations

import argparse
import csv
import math
import platform
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from rpl.bc import BCConfig, BCPolicy, action_error, choose_episodes, load_bc_config, train_bc
from rpl.collect_demos import DemoSet, collect_demos
from rpl.config import EnvConfig, load_yaml
from rpl.evaluate import VALIDATION_SEED_START, evaluate_and_save, save_json
from rpl.seeding import set_global_seeds

Policy = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class DaggerConfig:
    bc_config: str = "configs/bc.yaml"
    budgets: list[int] = field(default_factory=lambda: [5, 10, 20, 50])
    n_rounds: int = 5
    beta_decay: float = 0.5
    rollout_seed_start: int = 30_000
    rollout_seed_count: int = 10_000
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    runs_dir: str = "runs/dagger"
    results_dir: str = "results/dagger"

    def __post_init__(self) -> None:
        if self.n_rounds < 2:
            raise ValueError("DAgger needs at least 2 rounds (round 0 is plain BC)")
        if not self.budgets or any(b <= 0 or b % self.n_rounds for b in self.budgets):
            raise ValueError(
                f"every budget must be a positive multiple of n_rounds={self.n_rounds}"
            )
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be a non-empty list without repeats")
        if not 0.0 <= self.beta_decay < 1.0:
            raise ValueError("beta_decay must be in [0, 1)")
        if self.rollout_seed_count <= 0:
            raise ValueError("rollout_seed_count must be > 0")
        if self.rollout_seed_start + self.rollout_seed_count > VALIDATION_SEED_START:
            raise ValueError("rollout seeds must stay below the validation and test seed ranges")


def load_dagger_config(path: str | Path) -> tuple[EnvConfig, DaggerConfig, BCConfig]:
    raw = load_yaml(path)
    section = raw.get("dagger", {})
    unknown = set(section) - set(DaggerConfig.__dataclass_fields__)
    if unknown:
        raise ValueError(f"Unknown dagger config keys: {sorted(unknown)}")
    cfg = DaggerConfig(**section)
    env_cfg, bc_cfg = load_bc_config(cfg.bc_config)
    rollout = set(range(cfg.rollout_seed_start, cfg.rollout_seed_start + cfg.rollout_seed_count))
    demo = set(range(bc_cfg.demo_seed_start, bc_cfg.demo_seed_start + bc_cfg.demo_episodes))
    val = set(
        range(bc_cfg.val_demo_seed_start, bc_cfg.val_demo_seed_start + bc_cfg.val_demo_episodes)
    )
    if rollout & (demo | val):
        raise ValueError("DAgger rollout seeds overlap the demo seeds")
    if max(cfg.budgets) // cfg.n_rounds > bc_cfg.demo_episodes:
        raise ValueError("not enough recorded demos for round 0")
    return env_cfg, cfg, bc_cfg


def rollout_seeds(cfg: DaggerConfig, seed: int, budget: int, n: int) -> list[int]:
    """n different reset seeds for the learner's rollouts in one DAgger run."""
    if n > cfg.rollout_seed_count:
        raise ValueError("not enough rollout seeds")
    rng = np.random.default_rng([seed, budget])
    picks = rng.choice(cfg.rollout_seed_count, size=n, replace=False)
    return [cfg.rollout_seed_start + int(i) for i in picks]


def beta(cfg: DaggerConfig, round_index: int) -> float:
    """Probability that the expert acts at a step in the given round (round 0 is all expert)."""
    return cfg.beta_decay**round_index if round_index > 0 else 1.0


def run_dagger(
    pool: DemoSet,
    val: DemoSet,
    expert: Policy,
    env_cfg: EnvConfig,
    bc_cfg: BCConfig,
    cfg: DaggerConfig,
    budget: int,
    seed: int,
) -> tuple[BCPolicy, DemoSet, list[dict[str, float]]]:
    """Run all DAgger rounds. Returns the final policy, all labelled data and a per-round log."""
    per_round = budget // cfg.n_rounds
    seeds_for_rollouts = iter(rollout_seeds(cfg, seed, budget, per_round * (cfg.n_rounds - 1)))

    data = pool.select_episodes(choose_episodes(pool.n_episodes, per_round, seed))
    policy, train_log = train_bc(data, bc_cfg, seed, val)
    log = [
        {
            "round": 0,
            "new_episodes": per_round,
            "total_episodes": data.n_episodes,
            "total_labels": data.n_steps,
            "beta": 1.0,
            "rollout_success": math.nan,  # round 0 data is expert demos, not rollouts
            "rollout_action_error": math.nan,
            "val_action_error": train_log[-1]["val_action_error"],
        }
    ]

    for r in range(1, cfg.n_rounds):
        seeds = [next(seeds_for_rollouts) for _ in range(per_round)]
        b = beta(cfg, r)
        mix_rng = np.random.default_rng([seed, budget, r])
        new = collect_demos(expert, env_cfg, seeds, actor=policy, expert_prob=b, rng=mix_rng)
        # How well the current policy does on the states it reaches itself,
        # measured before it is retrained on them.
        rollout_error = action_error(policy, new)
        data = data.concat(new)
        policy, train_log = train_bc(data, bc_cfg, seed, val)
        log.append(
            {
                "round": r,
                "new_episodes": per_round,
                "total_episodes": data.n_episodes,
                "total_labels": data.n_steps,
                "beta": b,
                "rollout_success": float(new.episode_success.mean()),
                "rollout_action_error": rollout_error,
                "val_action_error": train_log[-1]["val_action_error"],
            }
        )
    return policy, data, log


def write_rows(rows: list[dict[str, float]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_one(
    env_cfg: EnvConfig,
    cfg: DaggerConfig,
    bc_cfg: BCConfig,
    pool: DemoSet,
    val: DemoSet,
    expert: Policy,
    budget: int,
    seed: int,
) -> dict[str, float]:
    """Run, save and test one DAgger run."""
    run_dir = Path(cfg.runs_dir) / f"b_{budget}" / f"seed_{seed}"
    res_dir = Path(cfg.results_dir) / f"b_{budget}" / f"seed_{seed}"

    set_global_seeds(seed)
    torch.set_num_threads(1)
    start = time.perf_counter()
    policy, data, log = run_dagger(pool, val, expert, env_cfg, bc_cfg, cfg, budget, seed)
    run_time = time.perf_counter() - start

    policy.save(run_dir / "policy.pt")
    write_rows(log, res_dir / "rounds.csv")
    summary = evaluate_and_save(policy, env_cfg, bc_cfg.test_episodes, res_dir, expert=expert)
    summary["budget_episodes"] = budget
    summary["n_expert_labels"] = data.n_steps
    summary["val_action_error"] = log[-1]["val_action_error"]
    save_json(summary, res_dir / "test_metrics.json")
    save_json(
        {
            "budget": budget,
            "seed": seed,
            "episode_seeds": [int(s) for s in data.episode_seeds],
            "env": asdict(env_cfg),
            "dagger": asdict(cfg),
            "bc": asdict(bc_cfg),
            "run_time_s": round(run_time, 1),
            "versions": {"python": platform.python_version(), "torch": torch.__version__},
        },
        res_dir / "run_info.json",
    )
    rollout = ", ".join(f"{row['rollout_success'] * 100:.0f}%" for row in log[1:])
    print(
        f"  budget={budget:>3} seed={seed}: test success {summary['success_rate'] * 100:5.1f}% | "
        f"final dist {summary['final_distance_mean'] * 100:5.2f} cm | "
        f"error on own states {summary['expert_gap_mean']:.2e} | "
        f"rollout success by round {rollout} | {run_time:.0f}s"
    )
    return summary


def main() -> None:
    from rpl.policies import load_expert_policy

    parser = argparse.ArgumentParser(description="Run DAgger for each label budget and seed.")
    parser.add_argument("--config", default="configs/dagger.yaml")
    parser.add_argument("--budgets", type=int, nargs="+", help="override budgets")
    parser.add_argument("--seeds", type=int, nargs="+", help="override seeds")
    args = parser.parse_args()

    env_cfg, cfg, bc_cfg = load_dagger_config(args.config)
    pool = DemoSet.load(bc_cfg.demo_path)
    val = DemoSet.load(bc_cfg.val_demo_path)
    expert = load_expert_policy(bc_cfg.expert_run_dir)

    for budget in args.budgets or cfg.budgets:
        print(
            f"DAgger with a budget of {budget} episodes "
            f"({budget * env_cfg.max_episode_steps} labels)"
        )
        for seed in args.seeds or cfg.seeds:
            run_one(env_cfg, cfg, bc_cfg, pool, val, expert, budget, seed)


if __name__ == "__main__":
    main()
