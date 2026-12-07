import csv

import pytest

from rpl.evaluate import load_json, save_json
from rpl.summarise_ppo import plot_learning_curves, summarise_seeds, write_summary_csv


def fake_seed(results_dir, seed, success, dist):
    d = results_dir / f"seed_{seed}"
    save_json(
        {
            "n_episodes": 100,
            "success_rate": success,
            "final_distance_mean": dist,
            "final_distance_std": 0.01,
            "final_distance_median": dist,
            "return_mean": -4.0,
            "smoothness_mean": 0.1,
        },
        d / "test_metrics.json",
    )
    with (d / "learning_curve.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["timesteps", "wall_time_s", "success_rate", "final_distance_mean", "return_mean"]
        )
        for t, s in [(1000, 0.1), (2000, 0.5), (3000, success)]:
            w.writerow([t, 1.0, s, dist * 2, -5.0])


def test_summary_across_seeds(tmp_path):
    fake_seed(tmp_path, 0, 0.80, 0.020)
    fake_seed(tmp_path, 1, 0.90, 0.015)
    fake_seed(tmp_path, 10, 1.00, 0.010)  # checks numeric, not text, sorting of seeds
    summary = summarise_seeds(tmp_path)
    assert summary["seeds"] == [0, 1, 10]
    sr = summary["across_seeds"]["success_rate"]
    assert sr["mean"] == pytest.approx(0.9)
    assert sr["std"] == pytest.approx(0.1)
    assert summary["across_seeds"]["final_distance_mean"]["mean"] == pytest.approx(0.015)


def test_summary_files_and_plot(tmp_path):
    fake_seed(tmp_path, 0, 0.8, 0.02)
    fake_seed(tmp_path, 1, 0.9, 0.01)
    summary = summarise_seeds(tmp_path)
    save_json(summary, tmp_path / "summary.json")
    write_summary_csv(summary, tmp_path / "summary.csv")
    plot_learning_curves(tmp_path, tmp_path / "learning_curves.png")

    assert load_json(tmp_path / "summary.json")["seeds"] == [0, 1]
    rows = (tmp_path / "summary.csv").read_text().strip().splitlines()
    assert [r.split(",")[0] for r in rows] == ["seed", "0", "1", "mean", "std"]
    assert (tmp_path / "learning_curves.png").stat().st_size > 10_000


def test_no_results_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        summarise_seeds(tmp_path)
