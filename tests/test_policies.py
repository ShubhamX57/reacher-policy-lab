import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize

from rpl.envs import make_env
from rpl.policies import ObsNormaliser, PPOPolicy, RandomPolicy, ZeroPolicy, load_ppo_policy
from rpl.train_ppo import normaliser_from_vecnormalize


@pytest.fixture
def warmed_vecnormalize(env_cfg):
    """A VecNormalize whose running stats have seen some real observations."""
    venv = VecNormalize(make_vec_env(lambda: make_env(env_cfg), n_envs=2, seed=0))
    venv.reset()
    rng = np.random.default_rng(0)
    for _ in range(100):
        venv.step(rng.uniform(-1, 1, size=(2, 2)).astype(np.float32))
    yield venv
    venv.close()


def test_zero_and_random_policies_shapes_and_bounds():
    obs = np.zeros(10, dtype=np.float32)
    assert np.array_equal(ZeroPolicy()(obs), np.zeros(2, dtype=np.float32))
    actions = np.stack([RandomPolicy(seed=1)(obs) for _ in range(200)])
    assert actions.shape == (200, 2)
    assert actions.dtype == np.float32
    assert np.all(actions >= -1) and np.all(actions <= 1)


def test_random_policy_repeats_with_same_seed():
    obs = np.zeros(10)
    a, b = RandomPolicy(seed=5), RandomPolicy(seed=5)
    assert all(np.array_equal(a(obs), b(obs)) for _ in range(10))


def test_normaliser_matches_vecnormalize(warmed_vecnormalize):
    norm = normaliser_from_vecnormalize(warmed_vecnormalize)
    rng = np.random.default_rng(1)
    for _ in range(20):
        obs = rng.normal(size=10).astype(np.float32) * 3
        expected = warmed_vecnormalize.normalize_obs(obs)
        np.testing.assert_allclose(norm(obs), expected, rtol=1e-6, atol=1e-6)


def test_normaliser_save_load(tmp_path, warmed_vecnormalize):
    norm = normaliser_from_vecnormalize(warmed_vecnormalize)
    norm.save(tmp_path / "obs_norm.npz")
    loaded = ObsNormaliser.load(tmp_path / "obs_norm.npz")
    np.testing.assert_array_equal(loaded.mean, norm.mean)
    np.testing.assert_array_equal(loaded.var, norm.var)
    assert loaded.epsilon == norm.epsilon
    assert loaded.clip_obs == norm.clip_obs


def test_normaliser_clips():
    norm = ObsNormaliser(mean=np.zeros(2), var=np.ones(2), epsilon=0.0, clip_obs=5.0)
    np.testing.assert_array_equal(norm(np.array([100.0, -100.0])), [5.0, -5.0])


def test_saved_ppo_policy_acts_like_the_original(tmp_path, env_cfg, warmed_vecnormalize):
    model = PPO("MlpPolicy", warmed_vecnormalize, seed=0, device="cpu", n_steps=64, batch_size=64)
    norm = normaliser_from_vecnormalize(warmed_vecnormalize)
    original = PPOPolicy(model, norm)
    model.save(tmp_path / "model.zip")
    norm.save(tmp_path / "obs_norm.npz")
    loaded = load_ppo_policy(tmp_path)

    env = make_env(env_cfg)
    obs, _ = env.reset(seed=0)
    for _ in range(10):
        a1, a2 = original(obs), loaded(obs)
        np.testing.assert_allclose(a1, a2, atol=1e-6)
        assert a1.shape == (2,) and a1.dtype == np.float32
        obs, *_ = env.step(a1)
    env.close()


def test_direct_actor_call_matches_predict_exactly(env_cfg, warmed_vecnormalize):
    model = PPO("MlpPolicy", warmed_vecnormalize, seed=0, device="cpu", n_steps=64, batch_size=64)
    norm = normaliser_from_vecnormalize(warmed_vecnormalize)
    direct = PPOPolicy(model, norm)
    via_predict = PPOPolicy(model, norm, direct=False)
    assert direct.direct and not via_predict.direct

    env = make_env(env_cfg)
    obs, _ = env.reset(seed=0)
    for _ in range(100):
        a = direct(obs)
        np.testing.assert_array_equal(a, via_predict(obs))
        assert a.shape == (2,) and a.dtype == np.float32
        obs, *_ = env.step(a)
    env.close()


def test_direct_actor_call_clips_like_predict(warmed_vecnormalize):
    model = PPO("MlpPolicy", warmed_vecnormalize, seed=0, device="cpu", n_steps=64, batch_size=64)
    # A new network's last layer is tiny. Make it big so many means fall outside [-1, 1].
    with torch.no_grad():
        model.policy.action_net.weight.mul_(1000.0)
    direct = PPOPolicy(model, None)
    via_predict = PPOPolicy(model, None, direct=False)
    obs = np.random.default_rng(0).normal(size=(50, 10)).astype(np.float32)
    actions = np.array([direct(o) for o in obs])
    np.testing.assert_array_equal(actions, np.array([via_predict(o) for o in obs]))
    assert np.any(np.abs(actions) == 1.0)


def test_direct_actor_call_switches_off_training_mode(warmed_vecnormalize):
    model = PPO("MlpPolicy", warmed_vecnormalize, seed=0, device="cpu", n_steps=64, batch_size=64)
    model.policy.set_training_mode(True)
    PPOPolicy(model, None)(np.zeros(10, dtype=np.float32))
    assert not model.policy.training


def test_direct_call_is_not_used_for_state_dependent_noise(warmed_vecnormalize):
    model = PPO("MlpPolicy", warmed_vecnormalize, use_sde=True, seed=0, device="cpu", n_steps=64)
    assert not PPOPolicy(model, None).direct


def test_loaded_policy_does_not_need_the_saved_schedules(tmp_path, warmed_vecnormalize):
    model = PPO("MlpPolicy", warmed_vecnormalize, seed=0, device="cpu", n_steps=64, batch_size=64)
    model.save(tmp_path / "model.zip")
    loaded = load_ppo_policy(tmp_path)
    assert loaded.normaliser is None
    assert loaded.model.lr_schedule(1.0) == 0.0
