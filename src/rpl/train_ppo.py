"""Train the PPO expert with Stable-Baselines3, one run per seed.

    python -m rpl.train_ppo --config configs/ppo.yaml
    python -m rpl.train_ppo --config configs/ppo.yaml --seeds 0      # just one seed

For each seed this writes:
    runs/ppo/seed_<s>/model.zip            trained network (not committed to git)
    runs/ppo/seed_<s>/obs_norm.npz         observation scaling used in training
    runs/ppo/seed_<s>/policy_info.json     how to load it (observation history length)
    results/ppo/seed_<s>/learning_curve.csv  validation scores during training
    results/ppo/seed_<s>/test_metrics.json   final score on the 100 test episodes
    results/ppo/seed_<s>/test_episodes.csv   per-episode test results
    results/ppo/seed_<s>/run_info.json       config, seed, versions and run time

Learning curves use the validation seeds and the final numbers use the test
seeds (see rpl.evaluate), so the test episodes are never looked at during
training.

If the config has a `randomisation` section, every training episode gets new
physics sampled from those ranges (domain randomisation, see rpl.randomise).
Validation and test episodes always use the default physics, so the numbers
in learning_curve.csv and test_metrics.json mean the same thing for both
kinds of run. Robustness to shifted physics is measured separately by
rpl.robustness.

With `obs_history: k` the policy sees its last k observations and actions
instead of only the current observation (see rpl.history).
"""

from __future__ import annotations

import argparse
import csv
import platform
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

from rpl.config import EnvConfig, env_config_from_dict, load_yaml
from rpl.envs import make_env
from rpl.evaluate import (
    evaluate_and_save,
    evaluate_policy,
    save_json,
    summarise,
    validation_seeds,
)
from rpl.history import HistoryWrapper
from rpl.policies import ObsNormaliser, PPOPolicy, save_policy_info
from rpl.randomise import DomainRandomisationWrapper, RandomisationRanges
from rpl.seeding import set_global_seeds


@dataclass(frozen=True)
class PPOConfig:
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    total_timesteps: int = 1_000_000
    n_envs: int = 4
    normalise_obs: bool = True
    normalise_reward: bool = True
    hyperparams: dict[str, Any] = field(default_factory=dict)
    learning_rate_schedule: str = "constant"
    eval_every_steps: int = 50_000
    eval_episodes: int = 50
    test_episodes: int = 100
    runs_dir: str = "runs/ppo"
    results_dir: str = "results/ppo"
    randomisation: dict[str, list[float]] | None = None  # None means default physics only
    obs_history: int = 0  # 0 means the policy sees only the current observation

    def __post_init__(self) -> None:
        if self.total_timesteps <= 0 or self.n_envs <= 0:
            raise ValueError("total_timesteps and n_envs must be > 0")
        if self.eval_every_steps <= 0 or self.eval_episodes <= 0 or self.test_episodes <= 0:
            raise ValueError("eval settings must be > 0")
        if not self.seeds:
            raise ValueError("need at least one seed")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError(f"seeds must be unique, got {self.seeds}")
        if self.learning_rate_schedule not in ("constant", "linear"):
            raise ValueError(
                f"learning_rate_schedule must be 'constant' or 'linear', "
                f"got {self.learning_rate_schedule!r}"
            )
        if self.randomisation is not None:
            self.ranges()  # fails early on bad keys or ranges
        if self.obs_history < 0:
            raise ValueError("obs_history must be >= 0")

    def ranges(self) -> RandomisationRanges | None:
        if self.randomisation is None:
            return None
        return RandomisationRanges.from_dict(self.randomisation)


class LinearSchedule:
    """Learning rate that falls in a straight line from `initial` to 0 over training.

    Stable-Baselines3 calls this with progress_remaining, which goes from 1 at
    the start of training to 0 at the end. Smaller steps near the end stop the
    policy from drifting away from a good solution in the last updates.
    """

    def __init__(self, initial: float) -> None:
        if initial <= 0:
            raise ValueError("initial learning rate must be > 0")
        self.initial = initial

    def __call__(self, progress_remaining: float) -> float:
        return self.initial * progress_remaining


def build_hyperparams(cfg: PPOConfig) -> dict[str, Any]:
    """The keyword arguments for PPO, with the learning-rate schedule applied."""
    hp = dict(cfg.hyperparams)
    if cfg.learning_rate_schedule == "linear":
        hp["learning_rate"] = LinearSchedule(float(hp.get("learning_rate", 3e-4)))
    return hp


def load_ppo_config(path: str | Path) -> tuple[EnvConfig, PPOConfig]:
    raw = load_yaml(path)
    section = raw.get("ppo", {})
    unknown = set(section) - set(PPOConfig.__dataclass_fields__)
    if unknown:
        raise ValueError(f"Unknown ppo config keys: {sorted(unknown)}")
    return env_config_from_dict(raw), PPOConfig(**section)


def normaliser_from_vecnormalize(venv: VecNormalize) -> ObsNormaliser:
    rms = venv.obs_rms
    if isinstance(rms, dict):  # only happens with dict observations, which Reacher does not have
        raise TypeError("expected a single observation array, got a dict")
    return ObsNormaliser(
        mean=rms.mean.copy(),
        var=rms.var.copy(),
        epsilon=float(venv.epsilon),
        clip_obs=float(venv.clip_obs),
    )


class LearningCurveCallback(BaseCallback):
    """Every `every` env steps, score the current deterministic policy on validation seeds.

    Rows are written to the CSV straight away, so a run that is stopped early
    still leaves a usable learning curve behind.
    """

    FIELDS = ("timesteps", "wall_time_s", "success_rate", "final_distance_mean", "return_mean")

    def __init__(
        self,
        env_cfg: EnvConfig,
        every: int,
        n_episodes: int,
        csv_path: Path,
        obs_history: int = 0,
    ) -> None:
        super().__init__()
        self.env_cfg = env_cfg
        self.obs_history = obs_history
        self.every = every
        self.seeds = validation_seeds(n_episodes)
        self.csv_path = csv_path
        self.next_eval = every
        self.start = time.perf_counter()
        self.eval_env: gym.Env | None = None

    def _on_training_start(self) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        with self.csv_path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(self.FIELDS)
        self.eval_env = make_env(self.env_cfg)

    def current_policy(self) -> PPOPolicy:
        venv = self.model.get_env()
        normaliser = normaliser_from_vecnormalize(venv) if isinstance(venv, VecNormalize) else None
        assert isinstance(self.model, PPO)
        return PPOPolicy(self.model, normaliser, history=self.obs_history)

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.every
            self.log_point()
        return True

    def log_point(self) -> None:
        assert self.eval_env is not None
        stats = summarise(evaluate_policy(self.eval_env, self.current_policy(), self.seeds))
        row = (
            self.num_timesteps,
            round(time.perf_counter() - self.start, 1),
            stats["success_rate"],
            stats["final_distance_mean"],
            stats["return_mean"],
        )
        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)
        print(
            f"  step {self.num_timesteps:>8d} | val success {stats['success_rate'] * 100:5.1f}%"
            f" | val final dist {stats['final_distance_mean'] * 100:5.2f} cm"
        )

    def _on_training_end(self) -> None:
        if self.eval_env is not None:
            self.eval_env.close()


def train_one_seed(env_cfg: EnvConfig, cfg: PPOConfig, seed: int) -> dict[str, float]:
    """Train, save and test one PPO run. Returns the test summary."""
    run_dir = Path(cfg.runs_dir) / f"seed_{seed}"
    res_dir = Path(cfg.results_dir) / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    set_global_seeds(seed)
    # One thread is faster for these tiny networks and makes CPU runs more repeatable.
    torch.set_num_threads(1)

    ranges = cfg.ranges()

    def make_train_env() -> gym.Env:
        env = make_env(env_cfg)
        if ranges is not None:
            env = DomainRandomisationWrapper(env, ranges)
        if cfg.obs_history > 0:
            # Outermost, so it remembers the action the policy chose before any noise
            env = HistoryWrapper(env, cfg.obs_history)
        return env

    venv = make_vec_env(make_train_env, n_envs=cfg.n_envs, seed=seed)
    gamma = float(cfg.hyperparams.get("gamma", 0.99))
    if cfg.normalise_obs or cfg.normalise_reward:
        venv = VecNormalize(
            venv, norm_obs=cfg.normalise_obs, norm_reward=cfg.normalise_reward, gamma=gamma
        )

    model = PPO("MlpPolicy", venv, seed=seed, device="cpu", verbose=0, **build_hyperparams(cfg))
    callback = LearningCurveCallback(
        env_cfg,
        cfg.eval_every_steps,
        cfg.eval_episodes,
        res_dir / "learning_curve.csv",
        obs_history=cfg.obs_history,
    )

    physics = "randomised physics" if ranges is not None else "default physics"
    memory = f", last {cfg.obs_history} observations" if cfg.obs_history else ""
    print(f"seed {seed}: training for {cfg.total_timesteps} steps with {physics}{memory}")
    start = time.perf_counter()
    model.learn(total_timesteps=cfg.total_timesteps, callback=callback)
    train_time = time.perf_counter() - start

    model.save(run_dir / "model.zip")
    save_policy_info(run_dir, cfg.obs_history)
    normaliser = None
    if isinstance(venv, VecNormalize) and cfg.normalise_obs:
        normaliser = normaliser_from_vecnormalize(venv)
        normaliser.save(run_dir / "obs_norm.npz")
    venv.close()

    policy = PPOPolicy(model, normaliser, history=cfg.obs_history)
    summary = evaluate_and_save(policy, env_cfg, cfg.test_episodes, res_dir)
    save_json(
        {
            "seed": seed,
            "env": asdict(env_cfg),
            "ppo": asdict(cfg),
            "train_time_s": round(train_time, 1),
            "versions": {
                "python": platform.python_version(),
                "gymnasium": gym.__version__,
                "mujoco": mujoco.__version__,
                "stable_baselines3": stable_baselines3.__version__,
                "torch": torch.__version__,
                "numpy": np.__version__,
            },
            "platform": platform.platform(),
        },
        res_dir / "run_info.json",
    )
    print(
        f"seed {seed}: done in {train_time / 60:.1f} min | test success "
        f"{summary['success_rate'] * 100:.1f}% | test final dist "
        f"{summary['final_distance_mean'] * 100:.2f} cm"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO on Reacher-v5 for each seed.")
    parser.add_argument("--config", default="configs/ppo.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", help="override the seeds in the config")
    args = parser.parse_args()

    env_cfg, cfg = load_ppo_config(args.config)
    seeds = args.seeds if args.seeds is not None else cfg.seeds
    for seed in seeds:
        train_one_seed(env_cfg, cfg, seed)


if __name__ == "__main__":
    main()
