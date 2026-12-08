import numpy as np
import pytest

from rpl.collect_demos import DemoSet, collect_demos, record_episode
from rpl.policies import RandomPolicy, ZeroPolicy


class ObsEchoExpert:
    """Toy expert whose action is a known function of the observation, for checking labels."""

    def __call__(self, obs):
        return np.clip(obs[8:10] * 5.0, -1.0, 1.0).astype(np.float32)


@pytest.fixture
def small_demos(env_cfg):
    return collect_demos(ObsEchoExpert(), env_cfg, seeds=[100, 101, 102])


def test_shapes_and_episode_numbering(small_demos):
    d = small_demos
    assert d.obs.shape == (150, 10)
    assert d.actions.shape == (150, 2)
    assert d.obs.dtype == np.float32 and d.actions.dtype == np.float32
    assert d.n_episodes == 3 and d.n_steps == 150
    assert list(np.bincount(d.episode_index)) == [50, 50, 50]
    assert list(d.episode_seeds) == [100, 101, 102]


def test_actions_are_the_expert_actions_for_the_stored_obs(small_demos):
    expert = ObsEchoExpert()
    expected = np.stack([expert(o) for o in small_demos.obs])
    # The env gives float64 obs and we store float32, so allow rounding error only.
    np.testing.assert_allclose(small_demos.actions, expected, atol=1e-6)


def test_first_obs_is_the_reset_obs(env, small_demos):
    """The stored obs is the one the expert saw before acting, starting with the reset obs."""
    reset_obs, _ = env.reset(seed=101)
    first_row = np.flatnonzero(small_demos.episode_index == 1)[0]
    np.testing.assert_array_equal(small_demos.obs[first_row], reset_obs.astype(np.float32))


def test_same_seeds_same_demos(env_cfg):
    a = collect_demos(ObsEchoExpert(), env_cfg, seeds=[5, 6])
    b = collect_demos(ObsEchoExpert(), env_cfg, seeds=[5, 6])
    np.testing.assert_array_equal(a.obs, b.obs)
    np.testing.assert_array_equal(a.actions, b.actions)


def test_success_flags_match_final_distance(env_cfg):
    d = collect_demos(RandomPolicy(seed=0), env_cfg, seeds=list(range(200, 210)))
    np.testing.assert_array_equal(d.episode_success, d.episode_final_distance < 0.02)


def test_record_episode_with_zero_expert(env):
    obs, act, _, dist = record_episode(env, ZeroPolicy(), seed=0)
    assert obs.shape == (50, 10)
    assert np.all(act == 0)
    assert dist > 0


def test_save_load_round_trip(tmp_path, small_demos):
    small_demos.save(tmp_path / "d" / "demos.npz")
    loaded = DemoSet.load(tmp_path / "d" / "demos.npz")
    for name in DemoSet.__dataclass_fields__:
        np.testing.assert_array_equal(getattr(loaded, name), getattr(small_demos, name))


def test_select_episodes(small_demos):
    sub = small_demos.select_episodes([2, 0])
    assert sub.n_episodes == 2
    assert list(sub.episode_seeds) == [102, 100]
    np.testing.assert_array_equal(sub.obs[:50], small_demos.obs[100:150])
    np.testing.assert_array_equal(sub.obs[50:], small_demos.obs[:50])
    assert list(np.bincount(sub.episode_index)) == [50, 50]


def test_select_episodes_rejects_bad_input(small_demos):
    with pytest.raises(ValueError):
        small_demos.select_episodes([0, 0])
    with pytest.raises(IndexError):
        small_demos.select_episodes([3])


class Ones:
    def __call__(self, obs):
        return np.ones(2, dtype=np.float32)


def test_actor_drives_and_expert_labels(env_cfg):
    labelled = collect_demos(Ones(), env_cfg, seeds=[7], actor=ZeroPolicy())
    zero_run = collect_demos(ZeroPolicy(), env_cfg, seeds=[7])
    # The states are the zero policy's states, the labels are the expert's.
    np.testing.assert_array_equal(labelled.obs, zero_run.obs)
    assert np.all(labelled.actions == 1.0)


def test_mixing_probability_extremes(env_cfg):
    rng = np.random.default_rng(0)
    all_expert = collect_demos(Ones(), env_cfg, [7], actor=ZeroPolicy(), expert_prob=1.0, rng=rng)
    expert_run = collect_demos(Ones(), env_cfg, [7])
    np.testing.assert_array_equal(all_expert.obs, expert_run.obs)


def test_mixing_is_repeatable_and_needs_rng(env_cfg):
    def run():
        rng = np.random.default_rng(3)
        return collect_demos(Ones(), env_cfg, [7, 8], actor=ZeroPolicy(), expert_prob=0.5, rng=rng)

    np.testing.assert_array_equal(run().obs, run().obs)
    with pytest.raises(ValueError):
        collect_demos(Ones(), env_cfg, [7], actor=ZeroPolicy(), expert_prob=0.5)
    with pytest.raises(ValueError):
        collect_demos(Ones(), env_cfg, [7], actor=ZeroPolicy(), expert_prob=1.5)


def test_concat_renumbers_episodes(small_demos):
    both = small_demos.concat(small_demos.select_episodes([0]))
    assert both.n_episodes == 4
    assert list(np.bincount(both.episode_index)) == [50, 50, 50, 50]
    assert list(both.episode_seeds) == [100, 101, 102, 100]
    np.testing.assert_array_equal(both.obs[150:], small_demos.obs[:50])
