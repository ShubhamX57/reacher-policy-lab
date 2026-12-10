import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from rpl.config import EnvConfig
from rpl.evaluate import load_json
from rpl.policies import load_ppo_policy
from rpl.train_ppo import (
    LinearSchedule,
    PPOConfig,
    build_hyperparams,
    load_ppo_config,
    train_one_seed,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def tiny_config(tmp_path: Path) -> PPOConfig:
    """A PPO run small enough to finish in a few seconds. It learns nothing useful."""
    return PPOConfig(
        seeds=[0],
        total_timesteps=512,
        n_envs=2,
        hyperparams={"n_steps": 128, "batch_size": 64, "n_epochs": 1, "gamma": 0.9},
        eval_every_steps=256,
        eval_episodes=2,
        test_episodes=3,
        runs_dir=str(tmp_path / "runs"),
        results_dir=str(tmp_path / "results"),
    )


def test_repo_ppo_config_loads():
    env_cfg, cfg = load_ppo_config(REPO_ROOT / "configs" / "ppo.yaml")
    assert env_cfg == EnvConfig()
    assert cfg.seeds == [0, 1, 2, 3, 4]
    assert cfg.test_episodes == 100
    assert cfg.total_timesteps % (cfg.n_envs * cfg.hyperparams["n_steps"]) == 0


def test_unknown_ppo_key_rejected(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("ppo:\n  total_timestep: 10\n")
    with pytest.raises(ValueError, match="Unknown ppo config keys"):
        load_ppo_config(p)


@pytest.mark.parametrize(
    "change",
    [
        {"seeds": []},
        {"seeds": [1, 1]},
        {"total_timesteps": 0},
        {"eval_episodes": 0},
        {"learning_rate_schedule": "cosine"},
    ],
)
def test_bad_ppo_values_rejected(change):
    with pytest.raises(ValueError):
        replace(PPOConfig(), **change)


def test_linear_schedule_values():
    sched = LinearSchedule(3e-4)
    assert sched(1.0) == pytest.approx(3e-4)
    assert sched(0.5) == pytest.approx(1.5e-4)
    assert sched(0.0) == 0.0
    with pytest.raises(ValueError):
        LinearSchedule(0.0)


def test_build_hyperparams_applies_schedule():
    constant = PPOConfig(hyperparams={"learning_rate": 1e-3, "gamma": 0.9})
    assert build_hyperparams(constant) == {"learning_rate": 1e-3, "gamma": 0.9}

    linear = replace(constant, learning_rate_schedule="linear")
    hp = build_hyperparams(linear)
    assert isinstance(hp["learning_rate"], LinearSchedule)
    assert hp["learning_rate"](1.0) == pytest.approx(1e-3)
    assert hp["gamma"] == 0.9
    # The config itself must not be changed by building the hyperparameters.
    assert linear.hyperparams["learning_rate"] == 1e-3


def test_linear_schedule_reaches_the_optimiser(tmp_path):
    cfg = replace(tiny_config(tmp_path), learning_rate_schedule="linear")
    train_one_seed(EnvConfig(), cfg, seed=0)
    from stable_baselines3 import PPO

    model = PPO.load(tmp_path / "runs" / "seed_0" / "model.zip", device="cpu")
    # The last update happens at the end of training, where the linear schedule is 0.
    # With a constant schedule this would still be the default 3e-4.
    lr = model.policy.optimizer.param_groups[0]["lr"]
    assert lr == pytest.approx(0.0, abs=1e-9)


def test_tiny_training_run_writes_everything(tmp_path):
    cfg = tiny_config(tmp_path)
    summary = train_one_seed(EnvConfig(), cfg, seed=0)

    run_dir = tmp_path / "runs" / "seed_0"
    res_dir = tmp_path / "results" / "seed_0"
    assert (run_dir / "model.zip").exists()
    assert (run_dir / "obs_norm.npz").exists()
    assert json.loads((run_dir / "policy_info.json").read_text()) == {"obs_history": 0}

    with (res_dir / "learning_curve.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r["timesteps"]) for r in rows] == [256, 512]
    assert all(0.0 <= float(r["success_rate"]) <= 1.0 for r in rows)

    metrics = load_json(res_dir / "test_metrics.json")
    assert metrics == pytest.approx(summary)
    assert metrics["n_episodes"] == 3

    info = json.loads((res_dir / "run_info.json").read_text())
    assert info["seed"] == 0
    assert info["ppo"]["total_timesteps"] == 512
    assert "stable_baselines3" in info["versions"]


def test_same_seed_gives_same_policy(tmp_path):
    """Two runs with the same seed on the same machine should train the same network."""
    base = tiny_config(tmp_path)
    a = replace(base, runs_dir=str(tmp_path / "a"), results_dir=str(tmp_path / "ra"))
    b = replace(base, runs_dir=str(tmp_path / "b"), results_dir=str(tmp_path / "rb"))
    train_one_seed(EnvConfig(), a, seed=7)
    train_one_seed(EnvConfig(), b, seed=7)
    pa = load_ppo_policy(tmp_path / "a" / "seed_7")
    pb = load_ppo_policy(tmp_path / "b" / "seed_7")
    obs = np.random.default_rng(0).normal(size=(20, 10)).astype(np.float32)
    for o in obs:
        np.testing.assert_array_equal(pa(o), pb(o))


@pytest.mark.slow
def test_short_real_training_beats_random(tmp_path):
    """About 200k steps. Not run in CI. Checks that PPO actually learns something."""
    _, repo_cfg = load_ppo_config(REPO_ROOT / "configs" / "ppo.yaml")
    cfg = replace(
        repo_cfg,
        total_timesteps=204_800,
        eval_every_steps=102_400,
        eval_episodes=20,
        test_episodes=50,
        runs_dir=str(tmp_path / "runs"),
        results_dir=str(tmp_path / "results"),
    )
    summary = train_one_seed(EnvConfig(), cfg, seed=0)
    # Random actions end about 18 cm away on average (see check_env).
    assert summary["final_distance_mean"] < 0.05


def test_repo_dr_config_only_adds_randomisation():
    _, base = load_ppo_config(REPO_ROOT / "configs" / "ppo.yaml")
    _, dr = load_ppo_config(REPO_ROOT / "configs" / "ppo_dr.yaml")
    assert base.ranges() is None
    assert dr.ranges() is not None
    assert dr.runs_dir != base.runs_dir and dr.results_dir != base.results_dir
    same = replace(dr, randomisation=None, runs_dir=base.runs_dir, results_dir=base.results_dir)
    assert same == base


@pytest.mark.parametrize(
    "bad",
    [{"gravity": [0.0, 1.0]}, {"mass_scale": [2.0, 1.0]}, {"friction": [-1.0, 1.0]}],
)
def test_bad_randomisation_rejected(bad):
    with pytest.raises(ValueError):
        PPOConfig(randomisation=bad)


def test_dr_training_randomises_train_envs_only(tmp_path, monkeypatch):
    import rpl.train_ppo as tp

    made = []

    class Spy(tp.DomainRandomisationWrapper):
        def __init__(self, env, ranges):
            super().__init__(env, ranges)
            made.append(self)

    monkeypatch.setattr(tp, "DomainRandomisationWrapper", Spy)
    ranges = {"mass_scale": [0.5, 2.0], "action_noise_std": [0.0, 0.1]}
    cfg = replace(tiny_config(tmp_path), randomisation=ranges)
    train_one_seed(EnvConfig(), cfg, seed=0)
    # One wrapper per training env. Validation and test envs are not wrapped.
    assert len(made) == cfg.n_envs
    assert all(not w.shift.is_nominal for w in made)
    info = json.loads((tmp_path / "results" / "seed_0" / "run_info.json").read_text())
    assert info["ppo"]["randomisation"] == ranges
