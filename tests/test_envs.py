import gymnasium as gym
import numpy as np
import pytest

from rpl.config import EnvConfig
from rpl.envs import ReacherSuccessWrapper, fingertip_distance, is_success, make_env


def rollout(env: gym.Env, seed: int, actions: np.ndarray):
    obs, info = env.reset(seed=seed)
    observations, infos = [obs], [info]
    for a in actions:
        obs, _, terminated, truncated, info = env.step(a)
        observations.append(obs)
        infos.append(info)
        if terminated or truncated:
            break
    return np.array(observations), infos


@pytest.mark.parametrize(
    ("dist", "expected"),
    [(0.0, True), (0.0199, True), (0.02, False), (0.05, False)],
)
def test_is_success_boundary(dist, expected):
    assert is_success(dist, 0.02) is expected


def test_wrapper_rejects_bad_threshold():
    base = gym.make("Reacher-v5")
    with pytest.raises(ValueError):
        ReacherSuccessWrapper(base, success_threshold_m=0.0)
    base.close()


def test_spaces(env):
    assert env.observation_space.shape == (10,)
    assert env.action_space.shape == (2,)
    np.testing.assert_array_equal(env.action_space.low, [-1.0, -1.0])
    np.testing.assert_array_equal(env.action_space.high, [1.0, 1.0])


def test_episode_length_is_50_and_ends_by_truncation(env):
    env.reset(seed=0)
    for t in range(1, 51):
        _, _, terminated, truncated, info = env.step(np.zeros(2, dtype=np.float32))
        assert not terminated  # Reacher never terminates early
        if t < 50:
            assert not truncated
            assert "is_success" not in info
    assert truncated
    assert "is_success" in info and "final_distance" in info


def test_custom_episode_length():
    e = make_env(EnvConfig(max_episode_steps=7))
    _, infos = rollout(e, seed=0, actions=np.zeros((100, 2), dtype=np.float32))
    assert len(infos) == 1 + 7
    e.close()


def test_distance_matches_observation(env):
    """obs[8:10] in Reacher-v5 is fingertip minus target, so its norm should match our distance."""
    rng = np.random.default_rng(0)
    obs, infos = rollout(env, seed=1, actions=rng.uniform(-1, 1, size=(50, 2)).astype(np.float32))
    for o, info in zip(obs, infos, strict=True):
        assert info["distance"] == pytest.approx(np.linalg.norm(o[8:10]), abs=1e-9)


def test_distance_zero_when_target_on_fingertip(env):
    env.reset(seed=0)
    base = env.unwrapped
    qpos, qvel = base.data.qpos.copy(), base.data.qvel.copy()
    qpos[2:4] = base.get_body_com("fingertip")[:2]  # move target onto fingertip
    base.set_state(qpos, qvel)
    assert fingertip_distance(env) == pytest.approx(0.0, abs=1e-9)


def test_success_flag_consistent_with_final_distance(env, env_cfg):
    rng = np.random.default_rng(1)
    for seed in range(5):
        _, infos = rollout(env, seed=seed, actions=rng.uniform(-1, 1, (50, 2)).astype(np.float32))
        last = infos[-1]
        assert last["final_distance"] == last["distance"]
        assert last["is_success"] == (last["final_distance"] < env_cfg.success_threshold_m)


def test_success_when_arm_held_at_target(env):
    """Target on the fingertip, arm at rest, zero torque. The arm stays put, so it must succeed."""
    env.reset(seed=0)
    base = env.unwrapped
    qpos = base.data.qpos.copy()
    qpos[2:4] = base.get_body_com("fingertip")[:2]
    base.set_state(qpos, np.zeros_like(base.data.qvel))
    info = {}
    done = False
    while not done:
        _, _, terminated, truncated, info = env.step(np.zeros(2, dtype=np.float32))
        done = terminated or truncated
    assert info["is_success"] is True


def test_same_seed_same_trajectory(env_cfg):
    actions = np.random.default_rng(0).uniform(-1, 1, (50, 2)).astype(np.float32)
    e1, e2 = make_env(env_cfg), make_env(env_cfg)
    obs1, _ = rollout(e1, seed=123, actions=actions)
    obs2, _ = rollout(e2, seed=123, actions=actions)
    np.testing.assert_array_equal(obs1, obs2)
    e1.close()
    e2.close()


def test_different_seeds_different_targets(env):
    targets = {tuple(np.round(env.reset(seed=s)[0][4:6], 6)) for s in range(20)}
    assert len(targets) == 20


def test_target_within_reach(env):
    """Targets are sampled within 0.2 m and the arm reaches 0.21 m, so every target is reachable."""
    for s in range(200):
        obs, _ = env.reset(seed=s)
        assert np.linalg.norm(obs[4:6]) < 0.2
