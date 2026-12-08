from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from rpl.bc import (
    MLP,
    BCConfig,
    BCPolicy,
    action_error,
    choose_episodes,
    fit_obs_scaling,
    load_bc_config,
    run_one,
    train_bc,
)
from rpl.collect_demos import DemoSet, collect_demos
from rpl.config import EnvConfig
from rpl.evaluate import load_json

REPO_ROOT = Path(__file__).resolve().parents[1]


class LinearExpert:
    """A simple expert that BC should be able to copy almost exactly."""

    def __call__(self, obs):
        return np.tanh(np.array([obs[8] * 4.0 - obs[6] * 0.1, obs[9] * 4.0 - obs[7] * 0.1]))


def synthetic_demos(n_steps=400, seed=0):
    rng = np.random.default_rng(seed)
    obs = rng.normal(size=(n_steps, 10)).astype(np.float32)
    actions = np.tanh(obs[:, :2] * 0.5 - obs[:, 2:4] * 0.3).astype(np.float32)
    return DemoSet(
        obs=obs,
        actions=actions,
        episode_index=np.repeat(np.arange(n_steps // 50), 50),
        episode_seeds=np.arange(n_steps // 50),
        episode_success=np.zeros(n_steps // 50, dtype=bool),
        episode_final_distance=np.ones(n_steps // 50),
    )


def fast_cfg(tmp_path, **changes):
    base = BCConfig(
        demo_episodes=4,
        demo_counts=[2, 4],
        seeds=[0],
        hidden_sizes=[32, 32],
        grad_steps=300,
        log_every=100,
        batch_size=64,
        test_episodes=3,
        runs_dir=str(tmp_path / "runs"),
        results_dir=str(tmp_path / "results"),
    )
    return replace(base, **changes)


def test_repo_bc_config_loads():
    env_cfg, cfg = load_bc_config(REPO_ROOT / "configs" / "bc.yaml")
    assert env_cfg == EnvConfig()
    assert cfg.demo_counts == [5, 10, 20, 50, 100, 200, 1000]
    assert cfg.seeds == [0, 1, 2, 3, 4]
    assert cfg.expert_run_dir == "runs/ppo/seed_3"


@pytest.mark.parametrize(
    "change",
    [
        {"demo_counts": [2000]},
        {"demo_counts": [0]},
        {"seeds": [1, 1]},
        {"val_demo_seed_start": 10_500},  # overlaps the training demo seeds
        {"demo_seed_start": 499_500},  # runs into the validation seed range
    ],
)
def test_bad_bc_config_rejected(change):
    with pytest.raises(ValueError):
        replace(BCConfig(), **change)


def test_mlp_output_is_bounded():
    net = MLP(10, 2, [16])
    out = net(torch.randn(100, 10) * 100)
    assert out.shape == (100, 2)
    assert torch.all(out.abs() <= 1)


def test_obs_scaling_uses_given_data_only():
    obs = np.array([[1.0, 5.0], [3.0, 5.0]])
    mean, std = fit_obs_scaling(obs)
    np.testing.assert_allclose(mean, [2.0, 5.0])
    np.testing.assert_allclose(std, [1.0, 1e-6])  # constant feature gets the minimum std


def test_bc_learns_a_simple_mapping():
    data = synthetic_demos()
    cfg = BCConfig(hidden_sizes=[64, 64], grad_steps=1500, log_every=500, batch_size=64)
    policy, log = train_bc(data, cfg, seed=0)
    assert [row["step"] for row in log] == [500, 1000, 1500]
    # Predicting all zeros would give this error. BC must do far better.
    baseline = float(np.mean(np.sum(data.actions**2, axis=1)))
    assert action_error(policy, data) < 0.02 * baseline


def test_bc_training_is_repeatable():
    data = synthetic_demos()
    cfg = BCConfig(hidden_sizes=[16], grad_steps=50, log_every=50)
    p1, _ = train_bc(data, cfg, seed=3)
    p2, _ = train_bc(data, cfg, seed=3)
    p3, _ = train_bc(data, cfg, seed=4)
    np.testing.assert_array_equal(p1.act_batch(data.obs), p2.act_batch(data.obs))
    assert not np.array_equal(p1.act_batch(data.obs), p3.act_batch(data.obs))


def test_bc_copies_an_expert_in_the_real_env(env_cfg):
    expert = LinearExpert()
    demos = collect_demos(expert, env_cfg, seeds=list(range(300, 310)))
    held_out = collect_demos(expert, env_cfg, seeds=list(range(400, 403)))
    cfg = BCConfig(hidden_sizes=[64, 64], grad_steps=1500, log_every=500, batch_size=128)
    policy, log = train_bc(demos, cfg, seed=0, val=held_out)
    assert log[-1]["train_action_error"] < 0.01
    assert log[-1]["val_action_error"] < 0.05
    assert log[-1]["val_action_error"] < log[0]["val_action_error"] * 1.5


def test_policy_call_matches_batch_and_save_load(tmp_path):
    data = synthetic_demos()
    policy, _ = train_bc(data, BCConfig(hidden_sizes=[16, 8], grad_steps=20, log_every=20), 0)
    single = np.stack([policy(o) for o in data.obs[:10]])
    np.testing.assert_allclose(single, policy.act_batch(data.obs[:10]), atol=1e-6)

    policy.save(tmp_path / "p" / "policy.pt")
    loaded = BCPolicy.load(tmp_path / "p" / "policy.pt")
    assert loaded.hidden_sizes == [16, 8]
    np.testing.assert_array_equal(loaded.act_batch(data.obs), policy.act_batch(data.obs))


def test_choose_episodes():
    a = choose_episodes(1000, 50, seed=0)
    assert a == choose_episodes(1000, 50, seed=0)
    assert a != choose_episodes(1000, 50, seed=1)
    assert len(set(a)) == 50 and min(a) >= 0 and max(a) < 1000
    assert choose_episodes(5, 5, seed=0) == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError):
        choose_episodes(5, 6, seed=0)


def test_run_one_writes_results(tmp_path, env_cfg):
    expert = LinearExpert()
    pool = collect_demos(expert, env_cfg, seeds=[10_000, 10_001, 10_002, 10_003])
    val = collect_demos(expert, env_cfg, seeds=[20_000])
    cfg = fast_cfg(tmp_path)
    summary = run_one(env_cfg, cfg, pool, val, expert, n_demos=2, seed=0)

    res = tmp_path / "results" / "n_2" / "seed_0"
    assert (tmp_path / "runs" / "n_2" / "seed_0" / "policy.pt").exists()
    metrics = load_json(res / "test_metrics.json")
    assert metrics == pytest.approx(summary)
    assert metrics["n_demo_episodes"] == 2
    assert metrics["n_expert_labels"] == 100
    assert metrics["n_episodes"] == 3
    assert metrics["expert_gap_mean"] >= 0
    info = load_json(res / "run_info.json")
    assert info["episodes_used"] == choose_episodes(4, 2, seed=0)
    assert (res / "train_log.csv").read_text().startswith("step,train_action_error")
