import json

import numpy as np
import pytest

from rpl.benchmark import (
    collect_observations,
    env_steps_per_second,
    evaluation_seconds,
    load_policies,
    median_of,
    policy_call_seconds,
    print_report,
    profile_evaluation,
    run_benchmark,
)
from rpl.evaluate import final_test_seeds, save_json
from rpl.policies import ZeroPolicy


def test_median_of_takes_the_middle_value():
    values = iter([3.0, 1.0, 2.0])
    assert median_of(3, lambda: next(values)) == 2.0


def test_median_of_needs_at_least_one_repeat():
    with pytest.raises(ValueError):
        median_of(0, lambda: 1.0)


def test_env_steps_per_second_is_positive_and_runs_past_episode_end(env):
    # 120 steps is more than two 50 step episodes, so the reset path runs too
    assert env_steps_per_second(env, 120) > 0


def test_env_steps_per_second_rejects_zero_steps(env):
    with pytest.raises(ValueError):
        env_steps_per_second(env, 0)


def test_collect_observations_shape_and_repeatable(env):
    a = collect_observations(env, 60, seed=3)
    b = collect_observations(env, 60, seed=3)
    assert a.shape == (60, 10)
    np.testing.assert_array_equal(a, b)


def test_policy_call_seconds_counts_every_call(env):
    calls = []

    def policy(obs):
        calls.append(obs)
        return np.zeros(2, dtype=np.float32)

    obs = collect_observations(env, 5)
    assert policy_call_seconds(policy, obs) > 0
    assert len(calls) == 6  # one warm-up call plus one per observation


def test_policy_call_seconds_needs_observations():
    with pytest.raises(ValueError):
        policy_call_seconds(ZeroPolicy(), np.zeros((0, 10)))


def test_evaluation_seconds_and_profile(env):
    seeds = final_test_seeds(2)
    assert evaluation_seconds(env, ZeroPolicy(), seeds) > 0
    text = profile_evaluation(env, ZeroPolicy(), seeds, top=10)
    assert "function calls" in text and "step" in text


def test_load_policies_skips_missing_files(tmp_path, capsys):
    policies = load_policies(str(tmp_path / "no_run"), str(tmp_path / "no_policy.pt"))
    assert list(policies) == ["zero"]
    out = capsys.readouterr().out
    assert "no PPO model" in out and "no MLP policy" in out


def test_load_policies_with_nothing_asked_for():
    assert list(load_policies(None, None)) == ["zero"]


def test_run_benchmark_output_is_complete(env_cfg, tmp_path, capsys):
    result = run_benchmark(env_cfg, {"zero": ZeroPolicy()}, n_steps=60, n_episodes=2, repeats=1)
    assert set(result) == {
        "machine",
        "settings",
        "env_steps_per_second",
        "policy_call_microseconds",
        "evaluation_seconds",
    }
    assert set(result["env_steps_per_second"]) == {
        "plain",
        "shift_wrapper_with_noise",
        "domain_randomisation",
    }
    assert all(v > 0 for v in result["env_steps_per_second"].values())
    assert result["policy_call_microseconds"]["zero"] > 0
    assert result["evaluation_seconds"]["zero"] > 0
    assert result["settings"] == {"n_steps": 60, "n_episodes": 2, "repeats": 1}

    save_json(result, tmp_path / "benchmark.json")
    assert json.loads((tmp_path / "benchmark.json").read_text()) == result
    print_report(result)
    assert "plain" in capsys.readouterr().out
