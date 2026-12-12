from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from rpl.config import EnvConfig
from rpl.envs import action_dim, make_env
from rpl.evaluate import run_episode
from rpl.history import HistoryWrapper
from rpl.policies import RandomPolicy, ZeroPolicy, load_ppo_policy
from rpl.randomise import PhysicsShift, PhysicsShiftWrapper, arm_names
from rpl.reacher3 import ENV_ID, XML_PATH, Reacher3Env
from rpl.train_ppo import PPOConfig, load_ppo_config, train_one_seed

REPO_ROOT = Path(__file__).resolve().parents[1]
CFG = EnvConfig(env_id=ENV_ID)


@pytest.fixture
def env3():
    e = make_env(CFG)
    yield e
    e.close()


# The checker warns about the unbounded observation space, which Reacher-v5 has too
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_passes_the_gymnasium_env_checker():
    env = Reacher3Env()
    check_env(env, skip_render_check=True)
    env.close()


def test_spaces_timing_and_time_limit(env3):
    assert XML_PATH.is_file()
    assert env3.observation_space.shape == (13,)
    assert env3.action_space.shape == (3,)
    assert env3.unwrapped.dt == pytest.approx(0.02)
    env3.reset(seed=0)
    steps, done = 0, False
    while not done:
        _, _, terminated, truncated, info = env3.step(np.zeros(3, dtype=np.float32))
        steps += 1
        done = terminated or truncated
    assert steps == 50 and truncated and not terminated
    assert "final_distance" in info and "is_success" in info


def test_reset_is_seeded(env3):
    a, _ = env3.reset(seed=4)
    b, _ = env3.reset(seed=4)
    c, _ = env3.reset(seed=5)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a[6:8], c[6:8])


def test_targets_are_spread_evenly_over_the_ring(env3):
    radii = np.array([np.linalg.norm(env3.reset(seed=s)[0][6:8]) for s in range(400)])
    assert radii.min() >= 0.05 and radii.max() <= 0.20
    # Even by area, so half the targets fall inside sqrt((0.05^2 + 0.2^2) / 2) = 14.6 cm
    inner = np.mean(radii < np.sqrt((0.05**2 + 0.20**2) / 2))
    assert 0.4 < inner < 0.6


def test_observation_layout(env3):
    obs, _ = env3.reset(seed=1)
    base = env3.unwrapped
    angles = base.data.qpos[:3]
    np.testing.assert_allclose(obs[0:3], np.cos(angles))
    np.testing.assert_allclose(obs[3:6], np.sin(angles))
    np.testing.assert_allclose(obs[6:8], base.get_body_com("target")[:2])
    np.testing.assert_allclose(obs[8:11], base.data.qvel[:3])
    np.testing.assert_allclose(obs[11:13], base.fingertip_to_target())


def test_reward_is_minus_distance_minus_control_cost(env3):
    env3.reset(seed=2)
    action = np.array([0.5, -0.3, 0.2], dtype=np.float32)
    obs, reward, *_, info = env3.step(action)
    dist = np.linalg.norm(obs[11:13])
    assert reward == pytest.approx(-dist - np.square(action).sum())
    assert info["distance"] == pytest.approx(dist)


def test_straight_arm_reaches_22_cm():
    env = Reacher3Env(init_noise=0.0)
    env.reset(seed=0)
    qpos = env.data.qpos.copy()
    qpos[:3] = 0.0
    env.set_state(qpos, np.zeros_like(env.data.qvel))
    np.testing.assert_allclose(env.get_body_com("fingertip")[:2], [0.22, 0.0], atol=1e-9)
    env.close()


def test_bad_target_ring_rejected():
    with pytest.raises(ValueError, match="target_radius"):
        Reacher3Env(target_radius=(0.1, 0.3))


def test_arm_names_for_both_arms(env, env3):
    assert arm_names(env.unwrapped.model) == (["body0", "body1", "fingertip"], ["joint0", "joint1"])
    bodies, joints = arm_names(env3.unwrapped.model)
    assert bodies == ["body0", "body1", "body2", "fingertip"]
    assert joints == ["joint0", "joint1", "joint2"]


def test_shifts_reach_all_three_joints_and_not_the_target(env3):
    shift = PhysicsShift(mass_scale=2.0, damping_scale=4.0, friction=3.0)
    wrapped = PhysicsShiftWrapper(env3, shift)
    model = env3.unwrapped.model
    np.testing.assert_allclose(model.dof_armature[:3], 2.0)
    np.testing.assert_allclose(model.dof_damping[:3], 4.0)
    np.testing.assert_allclose(model.dof_frictionloss[:3], 3.0)
    np.testing.assert_array_equal(model.dof_armature[3:], 0.0)  # the target's slide joints
    np.testing.assert_array_equal(model.dof_damping[3:], 0.0)
    wrapped.set_shift(PhysicsShift())
    np.testing.assert_allclose(model.dof_armature[:3], 1.0)


def test_baselines_and_history_fit_three_joints(env3):
    assert action_dim(CFG) == 3
    assert action_dim(EnvConfig()) == 2
    assert ZeroPolicy(3)(np.zeros(13)).shape == (3,)
    assert RandomPolicy(seed=0, action_dim=3)(np.zeros(13)).shape == (3,)
    result = run_episode(env3, RandomPolicy(seed=0, action_dim=3), seed=1_000_000)
    assert result.length == 50
    hist = HistoryWrapper(env3, 2)
    assert hist.observation_space.shape == (2 * (13 + 3),)


def test_random_policy_with_two_actions_is_unchanged():
    """Adding action_dim must not change the numbers the earlier baselines used."""
    old_style = np.random.default_rng(7).uniform(-1.0, 1.0, size=2).astype(np.float32)
    np.testing.assert_array_equal(RandomPolicy(seed=7)(np.zeros(10)), old_style)


def test_repo_config_differs_from_ppo_only_in_env_and_folders():
    env_a, base = load_ppo_config(REPO_ROOT / "configs" / "ppo.yaml")
    env_b, cfg3 = load_ppo_config(REPO_ROOT / "configs" / "ppo_reacher3.yaml")
    assert env_b == replace(env_a, env_id=ENV_ID)
    same = replace(cfg3, runs_dir=base.runs_dir, results_dir=base.results_dir)
    assert same == replace(base, total_timesteps=cfg3.total_timesteps)


def test_tiny_ppo_run_on_the_new_arm(tmp_path):
    cfg = PPOConfig(
        seeds=[0],
        total_timesteps=256,
        n_envs=2,
        hyperparams={"n_steps": 128, "batch_size": 64, "n_epochs": 1, "gamma": 0.9},
        eval_every_steps=256,
        eval_episodes=2,
        test_episodes=2,
        runs_dir=str(tmp_path / "runs"),
        results_dir=str(tmp_path / "results"),
    )
    train_one_seed(CFG, cfg, seed=0)
    policy = load_ppo_policy(tmp_path / "runs" / "seed_0")
    assert policy.normaliser is not None and policy.normaliser.mean.shape == (13,)
    assert policy(np.zeros(13)).shape == (3,)
