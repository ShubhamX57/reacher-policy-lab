import math

import numpy as np
import pytest

from rpl.evaluate import (
    TEST_SEED_START,
    VALIDATION_SEED_START,
    EpisodeResult,
    across_seeds,
    action_smoothness,
    evaluate_and_save,
    evaluate_policy,
    final_test_seeds,
    load_json,
    robustness_score,
    run_episode,
    save_json,
    summarise,
    validation_seeds,
)
from rpl.policies import RandomPolicy, ZeroPolicy


def make_result(seed=0, dist=0.1, success=False, ret=-5.0, smooth=0.0):
    return EpisodeResult(
        seed=seed,
        final_distance=dist,
        success=success,
        episode_return=ret,
        smoothness=smooth,
        length=50,
    )


def test_smoothness_of_constant_actions_is_zero():
    assert action_smoothness(np.ones((50, 2))) == 0.0


def test_smoothness_known_value():
    # Changes are (1, 0) then (0, 2): squared norms 1 and 4, mean 2.5
    actions = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 2.0]])
    assert action_smoothness(actions) == pytest.approx(2.5)


def test_smoothness_short_episode_and_bad_shape():
    assert action_smoothness(np.zeros((1, 2))) == 0.0
    with pytest.raises(ValueError):
        action_smoothness(np.zeros(5))


def test_summarise_known_values():
    results = [
        make_result(dist=0.01, success=True, ret=-1.0, smooth=0.2),
        make_result(dist=0.03, success=False, ret=-3.0, smooth=0.4),
        make_result(dist=0.05, success=False, ret=-5.0, smooth=0.6),
        make_result(dist=0.00, success=True, ret=0.0, smooth=0.0),
    ]
    s = summarise(results)
    assert s["n_episodes"] == 4
    assert s["success_rate"] == pytest.approx(0.5)
    assert s["final_distance_mean"] == pytest.approx(0.0225)
    assert s["final_distance_median"] == pytest.approx(0.02)
    assert s["final_distance_std"] == pytest.approx(np.std([0.01, 0.03, 0.05, 0.0]))
    assert s["return_mean"] == pytest.approx(-2.25)
    assert s["smoothness_mean"] == pytest.approx(0.3)


def test_summarise_empty_raises():
    with pytest.raises(ValueError):
        summarise([])


def test_across_seeds_uses_sample_std():
    out = across_seeds([0.8, 0.9, 1.0])
    assert out["mean"] == pytest.approx(0.9)
    assert out["std"] == pytest.approx(0.1)  # ddof=1; ddof=0 would give 0.0816
    assert (out["min"], out["max"], out["n"]) == (0.8, 1.0, 3)


def test_across_seeds_single_value_has_nan_std():
    out = across_seeds([0.5])
    assert out["mean"] == 0.5
    assert math.isnan(out["std"])


def test_seed_ranges_do_not_overlap():
    check_env_and_training = set(range(0, 100_000))
    val = set(validation_seeds(10_000))
    test = set(final_test_seeds(10_000))
    assert not (val & test)
    assert not (check_env_and_training & val)
    assert not (check_env_and_training & test)
    assert min(val) == VALIDATION_SEED_START
    assert min(test) == TEST_SEED_START


def test_run_episode_is_repeatable(env):
    a = run_episode(env, RandomPolicy(seed=3), seed=TEST_SEED_START)
    b = run_episode(env, RandomPolicy(seed=3), seed=TEST_SEED_START)
    assert a == b
    assert a.length == 50
    assert a.success == (a.final_distance < 0.02)


def test_zero_policy_is_perfectly_smooth(env):
    results = evaluate_policy(env, ZeroPolicy(), final_test_seeds(3))
    assert [r.seed for r in results] == final_test_seeds(3)
    assert all(r.smoothness == 0.0 for r in results)


def test_random_policy_is_much_less_smooth_than_zero(env):
    r = run_episode(env, RandomPolicy(seed=0), seed=TEST_SEED_START)
    # Two independent U(-1, 1) draws per joint: E||a_t - a_(t-1)||^2 = 2 * 2/3 = 4/3
    assert r.smoothness == pytest.approx(4 / 3, rel=0.35)


def test_evaluate_and_save_writes_files(tmp_path, env_cfg):
    summary = evaluate_and_save(ZeroPolicy(), env_cfg, n_episodes=4, out_dir=tmp_path)
    assert load_json(tmp_path / "test_metrics.json") == pytest.approx(summary)
    lines = (tmp_path / "test_episodes.csv").read_text().strip().splitlines()
    assert len(lines) == 1 + 4
    assert lines[0].startswith("seed,final_distance,success")


def test_json_round_trip(tmp_path):
    data = {"a": 1, "b": [1.5, 2.5], "c": {"d": "x"}}
    save_json(data, tmp_path / "sub" / "x.json")
    assert load_json(tmp_path / "sub" / "x.json") == data


def test_expert_gap_is_zero_against_itself(env):
    policy = RandomPolicy(seed=0)
    r = run_episode(env, ZeroPolicy(), seed=TEST_SEED_START, expert=ZeroPolicy())
    assert r.expert_gap == 0.0
    r2 = run_episode(env, policy, seed=TEST_SEED_START)
    assert r2.expert_gap is None


def test_expert_gap_known_value_and_expert_never_acts(env):
    class Ones:
        def __call__(self, obs):
            return np.ones(2, dtype=np.float32)

    with_expert = run_episode(env, ZeroPolicy(), seed=TEST_SEED_START, expert=Ones())
    without = run_episode(env, ZeroPolicy(), seed=TEST_SEED_START)
    # ||0 - (1, 1)||^2 = 2 at every step
    assert with_expert.expert_gap == pytest.approx(2.0)
    # Asking the expert must not change what happens in the episode.
    assert with_expert.final_distance == without.final_distance
    assert summarise([with_expert])["expert_gap_mean"] == pytest.approx(2.0)
    assert "expert_gap_mean" not in summarise([without])


def test_robustness_score_values():
    s = robustness_score(0.9, [0.8, 0.6, 0.1])
    assert s["default_success"] == pytest.approx(0.9)
    assert s["robustness_score"] == pytest.approx(0.5)
    assert s["retained"] == pytest.approx(0.5 / 0.9)
    assert s["worst_success"] == pytest.approx(0.1)


def test_robustness_score_edge_cases():
    assert math.isnan(robustness_score(0.0, [0.0, 0.0])["retained"])
    # A policy that gets better under the shift can retain more than 100%.
    assert robustness_score(0.5, [0.75])["retained"] == pytest.approx(1.5)
    with pytest.raises(ValueError, match="at least one"):
        robustness_score(0.9, [])
    with pytest.raises(ValueError, match="between 0 and 1"):
        robustness_score(90.0, [0.5])
    with pytest.raises(ValueError, match="between 0 and 1"):
        robustness_score(0.9, [-0.1])
