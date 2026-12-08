import csv

import pytest

from rpl.evaluate import save_json
from rpl.summarise_dagger import compare, plot_comparison, plot_rounds, write_csv


def fake(results_dir, prefix, n, seed, success, gap):
    save_json(
        {
            "success_rate": success,
            "final_distance_mean": 0.02,
            "expert_gap_mean": gap,
            "val_action_error": gap / 2,
            "smoothness_mean": 0.001,
            "n_expert_labels": n * 50,
        },
        results_dir / f"{prefix}_{n}" / f"seed_{seed}" / "test_metrics.json",
    )


def fake_rounds(results_dir, n, seed, values):
    path = results_dir / f"b_{n}" / f"seed_{seed}" / "rounds.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["round", "rollout_success"])
        w.writerow([0, "nan"])
        for r, v in enumerate(values, start=1):
            w.writerow([r, v])


@pytest.fixture
def dirs(tmp_path):
    bc, dagger = tmp_path / "bc", tmp_path / "dagger"
    for seed in (0, 1):
        fake(bc, "n", 10, seed, 0.3 + 0.1 * seed, 0.007)
        fake(bc, "n", 200, seed, 0.98, 0.00003)  # no DAgger run at 200: not matched
        fake(dagger, "b", 10, seed, 0.5, 0.003)
        fake_rounds(dagger, 10, seed, [0.0, 0.2, 0.4, 0.6])
    return bc, dagger


def test_compare_matches_on_labels(dirs):
    bc, dagger = dirs
    c = compare(bc, dagger)
    assert c["matched_labels"] == [500]
    assert c["bc"][500]["success_rate"]["mean"] == pytest.approx(0.35)
    assert c["dagger"][500]["success_rate"]["mean"] == pytest.approx(0.5)
    assert 10_000 in c["bc"] and 10_000 not in c["dagger"]


def test_outputs(dirs, tmp_path):
    bc, dagger = dirs
    c = compare(bc, dagger)
    write_csv(c, tmp_path / "c.csv")
    rows = (tmp_path / "c.csv").read_text().strip().splitlines()
    assert rows[0].startswith("labels,method,n_seeds,success_rate_mean")
    assert len(rows) == 1 + 3  # bc at 500 and 10000, dagger at 500
    plot_comparison(c, tmp_path / "cmp.png", expert={"success_rate": 0.99})
    plot_rounds(dagger, tmp_path / "rounds.png")
    assert (tmp_path / "cmp.png").stat().st_size > 10_000
    assert (tmp_path / "rounds.png").stat().st_size > 10_000


def test_missing_dagger_results(tmp_path):
    with pytest.raises(FileNotFoundError):
        compare(tmp_path / "bc", tmp_path / "dagger")
