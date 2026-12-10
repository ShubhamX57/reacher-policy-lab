import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from rpl.config import EnvConfig
from rpl.envs import make_env
from rpl.evaluate import evaluate_policy, run_episode
from rpl.history import HistoryWrapper, ObsHistory
from rpl.policies import PPOPolicy, load_expert_policy, load_ppo_policy, save_policy_info
from rpl.randomise import PhysicsShift, PhysicsShiftWrapper
from rpl.train_ppo import PPOConfig, load_ppo_config, train_one_seed

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_history_starts_with_copies_of_the_first_obs():
    h = ObsHistory(3, obs_dim=2, action_dim=1)
    v = h.reset(np.array([1.0, 2.0]))
    assert h.size == 9
    np.testing.assert_array_equal(v, [1, 2, 0, 1, 2, 0, 1, 2, 0])


def test_history_newest_first_and_oldest_dropped():
    h = ObsHistory(2, obs_dim=1, action_dim=1)
    h.reset(np.array([0.0]))
    h.push(np.array([0.5]), np.array([1.0]))
    v = h.push(np.array([-0.5]), np.array([2.0]))
    np.testing.assert_array_equal(v, [2.0, -0.5, 1.0, 0.5])


def test_history_input_checks():
    with pytest.raises(ValueError):
        ObsHistory(0, 10, 2)
    h = ObsHistory(2, obs_dim=3, action_dim=2)
    with pytest.raises(RuntimeError, match="reset"):
        h.push(np.zeros(2), np.zeros(3))
    with pytest.raises(ValueError, match="expected obs of size 3"):
        h.reset(np.zeros(4))


def test_wrapper_space_and_vectors(env_cfg):
    env = HistoryWrapper(make_env(env_cfg), 4)
    assert env.observation_space.shape == (48,)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (48,) and env.observation_space.contains(obs)
    action = np.array([0.3, -0.2], dtype=np.float32)
    obs2, *_ = env.step(action)
    np.testing.assert_array_equal(obs2[12:24], obs[:12])  # last frame moved back one
    np.testing.assert_allclose(obs2[10:12], action)
    env.close()


def test_wrapper_remembers_the_commanded_action_not_the_noisy_one(env_cfg):
    noisy = PhysicsShiftWrapper(make_env(env_cfg), PhysicsShift(action_noise_std=0.5))
    env = HistoryWrapper(noisy, 2)
    env.reset(seed=0)
    action = np.array([0.1, 0.1], dtype=np.float32)
    obs, *_ = env.step(action)
    np.testing.assert_allclose(obs[10:12], action)
    env.close()


def make_history_model(env_cfg, length):
    venv = make_vec_env(lambda: HistoryWrapper(make_env(env_cfg), length), n_envs=1, seed=0)
    return PPO("MlpPolicy", venv, seed=0, device="cpu", n_steps=64, batch_size=64)


def test_policy_history_matches_the_wrapper_exactly(env_cfg):
    """The policy builds its own history at test time. It must equal what training saw."""
    model = make_history_model(env_cfg, 3)
    plain = PPOPolicy(model, None)  # fed the wrapper's vectors directly
    with_memory = PPOPolicy(model, None, history=3)
    wrapped = HistoryWrapper(make_env(env_cfg), 3)
    raw = make_env(env_cfg)
    hist_obs, _ = wrapped.reset(seed=5)
    raw_obs, _ = raw.reset(seed=5)
    with_memory.reset()
    for _ in range(50):
        a = with_memory(raw_obs)
        np.testing.assert_array_equal(a, plain(hist_obs))
        np.testing.assert_array_equal(with_memory.history.vector(), hist_obs)
        hist_obs, *_ = wrapped.step(a)
        raw_obs, *_ = raw.step(a)
    wrapped.close()
    raw.close()


def test_run_episode_resets_the_memory(env_cfg):
    model = make_history_model(env_cfg, 2)
    policy = PPOPolicy(model, None, history=2)
    env = make_env(env_cfg)
    first = run_episode(env, policy, seed=3)
    run_episode(env, policy, seed=4)
    assert run_episode(env, policy, seed=3) == first
    env.close()


def test_history_policy_through_predict_matches_direct(env_cfg):
    model = make_history_model(env_cfg, 2)
    env = make_env(env_cfg)
    a = evaluate_policy(env, PPOPolicy(model, None, history=2), [0, 1])
    b = evaluate_policy(env, PPOPolicy(model, None, direct=False, history=2), [0, 1])
    assert a == b
    env.close()


def test_history_that_does_not_fit_the_model_is_rejected(env_cfg):
    model = make_history_model(env_cfg, 2)  # 24 inputs
    with pytest.raises(ValueError, match="does not fit"):
        PPOPolicy(model, None, history=5)


def test_policy_info_round_trip(tmp_path, env_cfg):
    model = make_history_model(env_cfg, 2)
    model.save(tmp_path / "model.zip")
    save_policy_info(tmp_path, 2)
    assert json.loads((tmp_path / "policy_info.json").read_text()) == {"obs_history": 2}
    loaded = load_ppo_policy(tmp_path)
    assert loaded.history_length == 2
    with pytest.raises(ValueError, match="uses observation history"):
        load_expert_policy(tmp_path)


def test_run_without_policy_info_has_no_history(tmp_path, env_cfg):
    venv = make_vec_env(lambda: make_env(env_cfg), n_envs=1, seed=0)
    PPO("MlpPolicy", venv, seed=0, device="cpu", n_steps=64).save(tmp_path / "model.zip")
    assert load_ppo_policy(tmp_path).history is None
    assert load_expert_policy(tmp_path).history_length == 0


def test_negative_history_rejected():
    with pytest.raises(ValueError, match="obs_history"):
        PPOConfig(obs_history=-1)


def test_repo_history_config_only_adds_history():
    _, dr = load_ppo_config(REPO_ROOT / "configs" / "ppo_dr.yaml")
    _, hist = load_ppo_config(REPO_ROOT / "configs" / "ppo_dr_history.yaml")
    assert hist.obs_history == 4
    assert hist.runs_dir != dr.runs_dir and hist.results_dir != dr.results_dir
    same = replace(hist, obs_history=0, runs_dir=dr.runs_dir, results_dir=dr.results_dir)
    assert same == dr


def test_tiny_training_run_with_history(tmp_path):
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
        obs_history=3,
    )
    train_one_seed(EnvConfig(), cfg, seed=0)
    run_dir = tmp_path / "runs" / "seed_0"
    assert json.loads((run_dir / "policy_info.json").read_text()) == {"obs_history": 3}
    policy = load_ppo_policy(run_dir)
    assert policy.history_length == 3
    assert policy.normaliser is not None and policy.normaliser.mean.shape == (36,)
    env = make_env(EnvConfig())
    assert run_episode(env, policy, seed=0).length == 50
    env.close()
