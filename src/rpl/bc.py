"""Behaviour cloning written from scratch in PyTorch.

    python -m rpl.bc --config configs/bc.yaml                 # every demo count and seed
    python -m rpl.bc --config configs/bc.yaml --counts 10 --seeds 0

Behaviour cloning (BC) treats imitation as plain supervised learning: given
the expert's (observation, action) pairs, fit a network that maps observation
to action with a squared-error loss. It never interacts with the env while
training, and it only ever sees states the expert visited.

For each number of demo episodes N and each seed s:
    1. pick N episodes at random (using seed s) from the recorded demos
    2. scale the inputs with the mean and std of those N episodes only
    3. train an MLP for a fixed number of gradient steps
    4. score it on the shared test episodes, also asking the expert what it
       would have done in every state the BC policy visits (expert_gap)

Every run uses the same number of gradient steps, so bigger datasets are not
helped by extra compute.
"""

from __future__ import annotations

import argparse
import csv
import platform
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from rpl.collect_demos import DemoSet
from rpl.config import EnvConfig, env_config_from_dict, load_yaml
from rpl.evaluate import VALIDATION_SEED_START, evaluate_and_save, save_json
from rpl.seeding import set_global_seeds

Policy = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class BCConfig:
    expert_run_dir: str = "runs/ppo/seed_3"
    demo_episodes: int = 1000
    demo_seed_start: int = 10_000
    demo_path: str = "data/demos/train.npz"
    val_demo_episodes: int = 50
    val_demo_seed_start: int = 20_000
    val_demo_path: str = "data/demos/val.npz"
    demo_counts: list[int] = field(default_factory=lambda: [10, 50, 200, 1000])
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    hidden_sizes: list[int] = field(default_factory=lambda: [128, 128])
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    batch_size: int = 256
    grad_steps: int = 20_000
    log_every: int = 1000
    test_episodes: int = 100
    runs_dir: str = "runs/bc"
    results_dir: str = "results/bc"

    def __post_init__(self) -> None:
        if not self.demo_counts or min(self.demo_counts) <= 0:
            raise ValueError("demo_counts must be positive")
        if max(self.demo_counts) > self.demo_episodes:
            raise ValueError("a demo count is larger than the number of recorded episodes")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be a non-empty list without repeats")
        if not self.hidden_sizes or min(self.hidden_sizes) <= 0:
            raise ValueError("hidden_sizes must be positive")
        if self.grad_steps <= 0 or self.batch_size <= 0 or self.log_every <= 0:
            raise ValueError("grad_steps, batch_size and log_every must be > 0")
        train = range(self.demo_seed_start, self.demo_seed_start + self.demo_episodes)
        val = range(self.val_demo_seed_start, self.val_demo_seed_start + self.val_demo_episodes)
        if set(train) & set(val):
            raise ValueError("training and validation demo seeds overlap")
        if max(train[-1], val[-1]) >= VALIDATION_SEED_START:
            raise ValueError("demo seeds must stay below the validation and test seed ranges")


def load_bc_config(path: str | Path) -> tuple[EnvConfig, BCConfig]:
    raw = load_yaml(path)
    section = raw.get("bc", {})
    unknown = set(section) - set(BCConfig.__dataclass_fields__)
    if unknown:
        raise ValueError(f"Unknown bc config keys: {sorted(unknown)}")
    return env_config_from_dict(raw), BCConfig(**section)


class MLP(nn.Module):
    """Plain feed-forward network. tanh on the output keeps actions inside [-1, 1]."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_sizes: Sequence[int]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        d = obs_dim
        for h in hidden_sizes:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers.append(nn.Linear(d, act_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(x))


class BCPolicy:
    """A trained MLP plus the input scaling it was trained with."""

    def __init__(
        self, net: MLP, obs_mean: np.ndarray, obs_std: np.ndarray, hidden_sizes: Sequence[int]
    ) -> None:
        self.net = net.eval()
        self.obs_mean = np.asarray(obs_mean, dtype=np.float32)
        self.obs_std = np.asarray(obs_std, dtype=np.float32)
        self.hidden_sizes = list(hidden_sizes)

    def act_batch(self, obs: np.ndarray) -> np.ndarray:
        x = torch.as_tensor((np.asarray(obs, dtype=np.float32) - self.obs_mean) / self.obs_std)
        with torch.no_grad():
            return self.net(x).numpy()

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        return self.act_batch(np.asarray(obs, dtype=np.float32)[None])[0]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.net.state_dict(),
                "obs_mean": torch.as_tensor(self.obs_mean),
                "obs_std": torch.as_tensor(self.obs_std),
                "hidden_sizes": self.hidden_sizes,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path) -> BCPolicy:
        d = torch.load(path, weights_only=True)
        obs_mean = d["obs_mean"].numpy()
        net = MLP(len(obs_mean), _act_dim(d), d["hidden_sizes"])
        net.load_state_dict(d["state_dict"])
        return cls(net, obs_mean, d["obs_std"].numpy(), d["hidden_sizes"])


def _act_dim(saved: dict[str, Any]) -> int:
    last_bias = [k for k in saved["state_dict"] if k.endswith(".bias")][-1]
    return int(saved["state_dict"][last_bias].shape[0])


def fit_obs_scaling(obs: np.ndarray, min_std: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Mean and std of each observation feature. Tiny stds are raised to min_std."""
    obs = np.asarray(obs, dtype=np.float64)
    return obs.mean(axis=0), np.maximum(obs.std(axis=0), min_std)


def action_error(policy: BCPolicy, demos: DemoSet) -> float:
    """Mean of ||a_policy - a_expert||^2 over the demo states (the expert's own states)."""
    pred = policy.act_batch(demos.obs)
    return float(np.mean(np.sum((pred - demos.actions) ** 2, axis=1)))


def train_bc(
    train: DemoSet,
    cfg: BCConfig,
    seed: int,
    val: DemoSet | None = None,
) -> tuple[BCPolicy, list[dict[str, float]]]:
    """Fit an MLP to the expert actions. Returns the policy and a training log."""
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)

    mean, std = fit_obs_scaling(train.obs)
    x = torch.as_tensor(((train.obs - mean) / std).astype(np.float32))
    y = torch.as_tensor(train.actions.astype(np.float32))

    net = MLP(x.shape[1], y.shape[1], cfg.hidden_sizes)
    optimiser = torch.optim.Adam(
        net.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    log: list[dict[str, float]] = []

    for step in range(1, cfg.grad_steps + 1):
        net.train()
        idx = torch.randint(0, len(x), (cfg.batch_size,), generator=generator)
        loss = ((net(x[idx]) - y[idx]) ** 2).sum(dim=1).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()

        if step % cfg.log_every == 0 or step == cfg.grad_steps:
            policy = BCPolicy(net, mean, std, cfg.hidden_sizes)
            row = {"step": step, "train_action_error": action_error(policy, train)}
            if val is not None:
                row["val_action_error"] = action_error(policy, val)
            log.append(row)

    return BCPolicy(net, mean, std, cfg.hidden_sizes), log


def choose_episodes(n_available: int, n: int, seed: int) -> list[int]:
    """n different episode indices, picked at random with the given seed."""
    if n > n_available:
        raise ValueError(f"asked for {n} episodes but only {n_available} exist")
    rng = np.random.default_rng(seed)
    return sorted(int(i) for i in rng.choice(n_available, size=n, replace=False))


def write_log(log: list[dict[str, float]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(log[0]))
        writer.writeheader()
        writer.writerows(log)


def run_one(
    env_cfg: EnvConfig,
    cfg: BCConfig,
    pool: DemoSet,
    val: DemoSet,
    expert: Policy,
    n_demos: int,
    seed: int,
) -> dict[str, float]:
    """Train and test one BC policy. Writes everything to runs/ and results/."""
    run_dir = Path(cfg.runs_dir) / f"n_{n_demos}" / f"seed_{seed}"
    res_dir = Path(cfg.results_dir) / f"n_{n_demos}" / f"seed_{seed}"

    set_global_seeds(seed)
    torch.set_num_threads(1)
    episodes = choose_episodes(pool.n_episodes, n_demos, seed)
    data = pool.select_episodes(episodes)

    start = time.perf_counter()
    policy, log = train_bc(data, cfg, seed, val)
    train_time = time.perf_counter() - start
    policy.save(run_dir / "policy.pt")
    write_log(log, res_dir / "train_log.csv")

    summary = evaluate_and_save(policy, env_cfg, cfg.test_episodes, res_dir, expert=expert)
    summary["n_demo_episodes"] = n_demos
    summary["n_expert_labels"] = data.n_steps
    summary["train_action_error"] = log[-1]["train_action_error"]
    summary["val_action_error"] = log[-1]["val_action_error"]
    save_json(summary, res_dir / "test_metrics.json")
    save_json(
        {
            "n_demos": n_demos,
            "seed": seed,
            "episodes_used": episodes,
            "env": asdict(env_cfg),
            "bc": asdict(cfg),
            "train_time_s": round(train_time, 1),
            "versions": {"python": platform.python_version(), "torch": torch.__version__},
        },
        res_dir / "run_info.json",
    )
    print(
        f"  n={n_demos:>4} seed={seed}: test success {summary['success_rate'] * 100:5.1f}% | "
        f"final dist {summary['final_distance_mean'] * 100:5.2f} cm | "
        f"error on expert states {summary['val_action_error']:.2e} | "
        f"error on own states {summary['expert_gap_mean']:.2e} | {train_time:.0f}s"
    )
    return summary


def main() -> None:
    from rpl.policies import load_expert_policy

    parser = argparse.ArgumentParser(description="Train BC for each demo count and seed.")
    parser.add_argument("--config", default="configs/bc.yaml")
    parser.add_argument("--counts", type=int, nargs="+", help="override demo_counts")
    parser.add_argument("--seeds", type=int, nargs="+", help="override seeds")
    args = parser.parse_args()

    env_cfg, cfg = load_bc_config(args.config)
    pool = DemoSet.load(cfg.demo_path)
    val = DemoSet.load(cfg.val_demo_path)
    if pool.n_episodes < max(cfg.demo_counts):
        raise SystemExit(
            f"{cfg.demo_path} has {pool.n_episodes} episodes, need {max(cfg.demo_counts)}. "
            "Run python -m rpl.collect_demos first."
        )
    expert = load_expert_policy(cfg.expert_run_dir)

    for n in args.counts or cfg.demo_counts:
        print(f"BC with {n} demo episodes")
        for seed in args.seeds or cfg.seeds:
            run_one(env_cfg, cfg, pool, val, expert, n, seed)


if __name__ == "__main__":
    main()
