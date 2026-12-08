import math

import pytest

from rpl.randomise import PhysicsShift, RandomisationRanges
from rpl.robustness import Condition, PolicyGroup, RobustnessConfig, write_rows
from rpl.summarise_robustness import (
    changed_fields,
    condition_rows,
    family_field,
    plot_figure,
    read_runs,
    score_table,
    tick_label,
)

CONDITIONS = [
    Condition("default", "default"),
    Condition("heavy_x2", "mass", PhysicsShift(mass_scale=2.0)),
    Condition("heavy_x3", "mass", PhysicsShift(mass_scale=3.0)),
    Condition("noise_0.1", "noise", PhysicsShift(action_noise_std=0.1)),
    Condition("noise_0.3", "noise", PhysicsShift(action_noise_std=0.3)),
    Condition("links", "links_only", PhysicsShift(link_mass_scale=10.0)),
]
RANGES = RandomisationRanges(mass_scale=(0.5, 2.0), action_noise_std=(0.0, 0.1))

# success per condition, in the order of CONDITIONS
SUCCESS = {
    ("a", 0): [1.0, 0.8, 0.4, 0.6, 0.2, 1.0],
    ("a", 1): [0.8, 0.6, 0.2, 0.4, 0.0, 0.8],
    ("b", 0): [0.9, 0.9, 0.9, 0.9, 0.9, 0.9],
}


@pytest.fixture
def setup(tmp_path):
    cfg = RobustnessConfig(
        conditions=CONDITIONS,
        policies=[
            PolicyGroup("a", "Policy A", "ppo", "runs/a", [0, 1]),
            PolicyGroup("b", "Policy B", "mlp", "runs/b", [0]),
            PolicyGroup("c", "Policy C", "mlp", "runs/c", [0]),  # never run
        ],
        score_families=["mass", "noise"],
        episodes=10,
        results_dir=str(tmp_path),
        plots={
            "ab.png": {"title": "A and B", "policies": ["a", "b"], "shade_outside_dr": True},
            "ac.png": {"title": "A and C", "policies": ["a", "c"]},
            "ref.png": {
                "policies": ["b"],
                "reference": {"policy": "a", "seed": 1, "label": "A seed 1"},
            },
        },
    )
    for name in ("a", "b"):
        rows = []
        for (pol, seed), values in SUCCESS.items():
            if pol != name:
                continue
            for cond, sr in zip(CONDITIONS, values, strict=True):
                rows.append(
                    {
                        "policy": pol,
                        "seed": seed,
                        "condition": cond.name,
                        "family": cond.family,
                        "n_episodes": 10,
                        "success_rate": sr,
                        "final_distance_mean": 0.05 * (1 - sr),
                        "return_mean": -5.0,
                        "smoothness_mean": 0.001,
                    }
                )
        write_rows(rows, tmp_path / "runs" / f"{name}.csv")
    return cfg, read_runs(tmp_path)


def test_read_runs(setup):
    _, runs = setup
    assert set(runs) == {"a", "b"}
    assert set(runs["a"]) == {0, 1}
    assert runs["a"][1]["heavy_x3"]["success_rate"] == pytest.approx(0.2)


def test_score_table(setup):
    cfg, runs = setup
    table = score_table(runs, cfg, RANGES)
    assert list(table) == ["a", "b"]  # c has no results and is left out
    a = table["a"]
    # Shifted success for seed 0 is .8 .4 .6 .2, mean .5. For seed 1 it is .6 .2 .4 0, mean .3
    assert a["robustness_score"]["mean"] == pytest.approx(0.4)
    assert a["robustness_score"]["std"] == pytest.approx(math.sqrt(0.02))
    assert a["default_success"]["mean"] == pytest.approx(0.9)
    assert a["worst_success"]["mean"] == pytest.approx(0.1)
    # inside ranges: heavy_x2 and noise_0.1. seed 0: .7, seed 1: .5
    assert a["score_inside_dr_range"]["mean"] == pytest.approx(0.6)
    assert a["score_outside_dr_range"]["mean"] == pytest.approx(0.2)
    b = table["b"]
    assert b["robustness_score"]["mean"] == pytest.approx(0.9)
    assert b["retained"]["mean"] == pytest.approx(1.0)
    assert math.isnan(b["robustness_score"]["std"])  # one seed


def test_links_only_not_in_score(setup):
    cfg, runs = setup
    runs["a"][0]["links"]["success_rate"] = 0.0
    assert score_table(runs, cfg, None)["a"]["robustness_score"]["mean"] == pytest.approx(0.4)


def test_score_without_dr_ranges(setup):
    cfg, runs = setup
    table = score_table(runs, cfg, None)
    assert "score_inside_dr_range" not in table["a"]


def test_condition_rows(setup):
    cfg, runs = setup
    rows = condition_rows(runs, cfg, RANGES)
    assert len(rows) == 2 * len(CONDITIONS)
    row = next(r for r in rows if r["policy"] == "a" and r["condition"] == "heavy_x3")
    assert row["success_mean"] == pytest.approx(0.3)
    assert row["inside_dr_range"] is False
    assert row["n_seeds"] == 2
    default = next(r for r in rows if r["policy"] == "a" and r["condition"] == "default")
    assert default["inside_dr_range"] is True


def test_axis_helpers(setup):
    cfg, _ = setup
    assert changed_fields(PhysicsShift()) == []
    assert changed_fields(PhysicsShift(friction=2.0, damping_scale=3.0)) == [
        "damping_scale",
        "friction",
    ]
    assert family_field(cfg, "mass") == "mass_scale"
    assert tick_label(1.5, "mass_scale") == "x1.5"
    assert tick_label(0.05, "action_noise_std") == "0.05"


def test_family_with_two_settings_rejected():
    cfg = RobustnessConfig(
        conditions=[
            Condition("default", "default"),
            Condition("m", "mixed", PhysicsShift(mass_scale=2.0)),
            Condition("n", "mixed", PhysicsShift(friction=2.0)),
        ],
        policies=[],
        score_families=["mixed"],
    )
    with pytest.raises(ValueError, match="exactly one setting"):
        family_field(cfg, "mixed")


def test_plots(setup, tmp_path, capsys):
    cfg, runs = setup
    assert plot_figure(runs, cfg, cfg.plots["ab.png"], RANGES, tmp_path / "ab.png")
    assert (tmp_path / "ab.png").stat().st_size > 0
    assert plot_figure(runs, cfg, cfg.plots["ref.png"], None, tmp_path / "ref.png")
    # c has no results: the figure is drawn with a only, and says so.
    assert plot_figure(runs, cfg, cfg.plots["ac.png"], RANGES, tmp_path / "ac.png")
    assert (tmp_path / "ac.png").exists()
    assert "no results yet for ['c']" in capsys.readouterr().out
    assert not plot_figure(runs, cfg, {"policies": ["c"]}, None, tmp_path / "c.png")
    assert not (tmp_path / "c.png").exists()
    assert "c.png: skipped" in capsys.readouterr().out


def test_too_many_policies_in_one_plot(setup, tmp_path):
    cfg, runs = setup
    spec = {"policies": ["a", "b", "a", "b"]}
    with pytest.raises(ValueError, match="at most"):
        plot_figure(runs, cfg, spec, None, tmp_path / "x.png")
