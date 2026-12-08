from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from rpl.bc import BCConfig
from rpl.collect_demos import collect_demos
from rpl.config import EnvConfig
from rpl.dagger import (
    DaggerConfig,
    beta,
    load_dagger_config,
    rollout_seeds,
    run_dagger,
    run_one,
)
from rpl.evaluate import load_json

REPO_ROOT = Path(__file__).resolve().parents[1]


class LinearExpert:
    def __call__(self, obs):
        return np.tanh(np.array([obs[8] * 4.0 - obs[6] * 0.1, obs[9] * 4.0 - obs[7] * 0.1]))


@pytest.fixture
def setup(env_cfg):
    expert = LinearExpert()
    pool = collect_demos(expert, env_cfg, seeds=list(range(10_000, 10_006)))
    val = collect_demos(expert, env_cfg, seeds=[20_000])
    bc_cfg = BCConfig(
        demo_episodes=6,
        demo_counts=[2],
        hidden_sizes=[16],
        grad_steps=30,
        log_every=30,
        batch_size=32,
        test_episodes=2,
    )
    return expert, pool, val, bc_cfg


def test_repo_dagger_config_loads():
    env_cfg, cfg, bc_cfg = load_dagger_config(REPO_ROOT / "configs" / "dagger.yaml")
    assert env_cfg == EnvConfig()
    assert cfg.budgets == [5, 10, 20, 50, 100]
    assert cfg.n_rounds == 5 and cfg.beta_decay == 0.5
    # Every DAgger budget has a BC run with the same number of labels.
    assert set(cfg.budgets) <= set(bc_cfg.demo_counts)


def test_ablation_config_has_no_mixing():
    _, cfg, _ = load_dagger_config(REPO_ROOT / "configs" / "dagger_no_mixing.yaml")
    assert cfg.beta_decay == 0.0
    assert cfg.results_dir != "results/dagger"


@pytest.mark.parametrize(
    "change",
    [
        {"n_rounds": 1},
        {"budgets": [12]},  # not a multiple of 5 rounds
        {"budgets": []},
        {"beta_decay": 1.0},
        {"seeds": [0, 0]},
        {"rollout_seed_start": 495_000},  # runs into validation seeds
    ],
)
def test_bad_dagger_config_rejected(change):
    with pytest.raises(ValueError):
        replace(DaggerConfig(), **change)


def test_rollout_seeds_overlapping_demos_rejected(tmp_path):
    p = tmp_path / "d.yaml"
    p.write_text(
        f"dagger:\n  bc_config: {REPO_ROOT / 'configs' / 'bc.yaml'}\n"
        "  rollout_seed_start: 10500\n  rollout_seed_count: 100\n"
    )
    with pytest.raises(ValueError, match="overlap"):
        load_dagger_config(p)


def test_beta_schedule():
    cfg = DaggerConfig(beta_decay=0.5)
    assert [beta(cfg, r) for r in range(4)] == [1.0, 0.5, 0.25, 0.125]
    assert beta(DaggerConfig(beta_decay=0.0), 1) == 0.0


def test_rollout_seeds():
    cfg = DaggerConfig()
    a = rollout_seeds(cfg, seed=0, budget=10, n=8)
    assert a == rollout_seeds(cfg, seed=0, budget=10, n=8)
    assert a != rollout_seeds(cfg, seed=1, budget=10, n=8)
    assert a != rollout_seeds(cfg, seed=0, budget=20, n=8)
    assert len(set(a)) == 8
    assert all(30_000 <= s < 40_000 for s in a)


@pytest.mark.parametrize("beta_decay", [0.0, 0.5])
def test_dagger_loop_counts_labels_and_rounds(setup, env_cfg, beta_decay):
    expert, pool, val, bc_cfg = setup
    cfg = DaggerConfig(budgets=[5], n_rounds=5, beta_decay=beta_decay, seeds=[0])
    policy, data, log = run_dagger(pool, val, expert, env_cfg, bc_cfg, cfg, budget=5, seed=0)

    # Budget 5 episodes, 1 new episode per round, 50 labels per episode.
    assert data.n_episodes == 5
    assert data.n_steps == 5 * 50
    assert [row["round"] for row in log] == [0, 1, 2, 3, 4]
    assert [row["total_labels"] for row in log] == [50, 100, 150, 200, 250]
    assert [row["beta"] for row in log] == [beta(cfg, r) for r in range(5)]
    assert np.isnan(log[0]["rollout_success"])

    # Round 0 comes from the recorded demos, later rounds from fresh rollout seeds.
    assert set(data.episode_seeds[:1]) <= set(pool.episode_seeds)
    assert all(30_000 <= s < 40_000 for s in data.episode_seeds[1:])

    # Every stored label is what the expert says in that state, whoever was driving.
    expected = np.stack([expert(o) for o in data.obs])
    np.testing.assert_allclose(data.actions, expected, atol=1e-6)


def test_dagger_is_repeatable(setup, env_cfg):
    expert, pool, val, bc_cfg = setup
    cfg = DaggerConfig(budgets=[5], seeds=[0])
    p1, d1, _ = run_dagger(pool, val, expert, env_cfg, bc_cfg, cfg, budget=5, seed=0)
    p2, d2, _ = run_dagger(pool, val, expert, env_cfg, bc_cfg, cfg, budget=5, seed=0)
    np.testing.assert_array_equal(d1.obs, d2.obs)
    np.testing.assert_array_equal(p1.act_batch(d1.obs), p2.act_batch(d1.obs))


def test_learner_drives_rollouts(setup, env_cfg):
    """With no mixing, rollout states must come from the learner, not the expert."""
    expert, pool, val, bc_cfg = setup
    cfg = DaggerConfig(budgets=[5], beta_decay=0.0, seeds=[0])
    _, data, _ = run_dagger(pool, val, expert, env_cfg, bc_cfg, cfg, budget=5, seed=0)
    first_rollout = data.select_episodes([1])
    by_expert = collect_demos(expert, env_cfg, [int(first_rollout.episode_seeds[0])])
    # Same start state, different path, because the (barely trained) learner drove.
    np.testing.assert_array_equal(first_rollout.obs[0], by_expert.obs[0])
    assert not np.allclose(first_rollout.obs[10:], by_expert.obs[10:])


def test_run_one_writes_results(tmp_path, setup, env_cfg):
    expert, pool, val, bc_cfg = setup
    cfg = DaggerConfig(
        budgets=[5],
        seeds=[0],
        runs_dir=str(tmp_path / "runs"),
        results_dir=str(tmp_path / "results"),
    )
    summary = run_one(env_cfg, cfg, bc_cfg, pool, val, expert, budget=5, seed=0)
    res = tmp_path / "results" / "b_5" / "seed_0"
    assert (tmp_path / "runs" / "b_5" / "seed_0" / "policy.pt").exists()
    metrics = load_json(res / "test_metrics.json")
    assert metrics == pytest.approx(summary, nan_ok=True)
    assert metrics["n_expert_labels"] == 250
    assert metrics["budget_episodes"] == 5
    assert metrics["n_episodes"] == 2
    rounds = (res / "rounds.csv").read_text().strip().splitlines()
    assert len(rounds) == 1 + 5
    assert len(load_json(res / "run_info.json")["episode_seeds"]) == 5
