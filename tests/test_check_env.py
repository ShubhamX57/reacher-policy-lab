import numpy as np

from rpl.check_env import run_episodes


def test_run_episodes_summary(env):
    stats = run_episodes(env, lambda _obs: np.zeros(2, dtype=np.float32), n_episodes=3, seed=0)
    assert set(stats) == {
        "success_rate",
        "final_distance_mean",
        "final_distance_std",
        "episode_length_mean",
    }
    assert 0.0 <= stats["success_rate"] <= 1.0
    assert stats["episode_length_mean"] == 50
    assert stats["final_distance_mean"] > 0


def test_check_env_runs_on_the_three_joint_arm(monkeypatch, capsys):
    import sys
    from pathlib import Path

    from rpl.check_env import main

    config = Path(__file__).resolve().parents[1] / "configs" / "env_reacher3.yaml"
    monkeypatch.setattr(sys, "argv", ["check_env", "--config", str(config)])
    main()
    out = capsys.readouterr().out
    assert "rpl/Reacher3-v0" in out and "(13,)" in out
    assert "zero policy" in out and "random policy" in out
