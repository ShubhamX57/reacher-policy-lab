import pytest

from rpl.evaluate import load_json, save_json
from rpl.summarise_bc import collect, plot, summarise_counts, write_csv


def fake_run(results_dir, n, seed, success, gap):
    save_json(
        {
            "success_rate": success,
            "final_distance_mean": 0.02,
            "smoothness_mean": 0.001,
            "val_action_error": gap / 2,
            "expert_gap_mean": gap,
            "n_expert_labels": n * 50,
        },
        results_dir / f"n_{n}" / f"seed_{seed}" / "test_metrics.json",
    )


def make_results(tmp_path):
    for seed, (s10, s200) in enumerate([(0.2, 0.9), (0.4, 1.0)]):
        fake_run(tmp_path, 10, seed, s10, 0.01)
        fake_run(tmp_path, 200, seed, s200, 0.0001)
    return collect(tmp_path)


def test_collect_and_summarise(tmp_path):
    results = make_results(tmp_path)
    assert sorted(results) == [10, 200]  # numeric order, not text order
    summary = summarise_counts(results)
    row = summary["by_count"][10]
    assert row["seeds"] == [0, 1]
    assert row["success_rate"]["mean"] == pytest.approx(0.3)
    assert row["n_expert_labels"]["mean"] == 500


def test_files_and_plot(tmp_path):
    results = make_results(tmp_path)
    summary = summarise_counts(results)
    save_json(summary, tmp_path / "summary.json")
    write_csv(summary, tmp_path / "summary.csv")
    plot(results, summary, tmp_path / "bc.png", expert={"success_rate": 0.99})
    lines = (tmp_path / "summary.csv").read_text().strip().splitlines()
    assert len(lines) == 3
    assert lines[0].startswith("demo_episodes,n_seeds,success_rate_mean")
    assert (tmp_path / "bc.png").stat().st_size > 10_000
    assert load_json(tmp_path / "summary.json")["demo_counts"] == [10, 200]


def test_no_results_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        collect(tmp_path)
