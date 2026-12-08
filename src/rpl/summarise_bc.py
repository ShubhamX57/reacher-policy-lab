"""Combine BC results into one table and one plot.

    python -m rpl.summarise_bc --results-dir results/bc --expert-results results/ppo/seed_3

Reads results/bc/n_<N>/seed_<s>/test_metrics.json and writes:
    results/bc/summary.json   every metric, mean and std across seeds, per demo count
    results/bc/summary.csv    one row per demo count
    results/bc/bc_vs_demos.png
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from rpl.evaluate import across_seeds, load_json, save_json  # noqa: E402

METRICS = (
    "success_rate",
    "final_distance_mean",
    "smoothness_mean",
    "val_action_error",
    "expert_gap_mean",
    "n_expert_labels",
)

# Colour-blind checked categorical colours, used in this fixed order.
BLUE = "#257de0"
ORANGE = "#f47230"
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"


def _number(name: str) -> int:
    return int(name.split("_")[1])


def collect(results_dir: Path) -> dict[int, dict[int, dict[str, float]]]:
    """{demo count: {seed: metrics}} for every test_metrics.json found."""
    out: dict[int, dict[int, dict[str, float]]] = {}
    for count_dir in sorted(results_dir.glob("n_*"), key=lambda p: _number(p.name)):
        for seed_dir in sorted(count_dir.glob("seed_*"), key=lambda p: _number(p.name)):
            path = seed_dir / "test_metrics.json"
            if path.exists():
                out.setdefault(_number(count_dir.name), {})[_number(seed_dir.name)] = load_json(
                    path
                )
    if not out:
        raise FileNotFoundError(f"no n_*/seed_*/test_metrics.json files in {results_dir}")
    return out


def summarise_counts(results: dict[int, dict[int, dict[str, float]]]) -> dict[str, object]:
    by_count = {}
    for n, seeds in results.items():
        by_count[n] = {
            "seeds": sorted(seeds),
            **{m: across_seeds([seeds[s][m] for s in seeds]) for m in METRICS},
        }
    return {"demo_counts": sorted(results), "by_count": by_count}


def write_csv(summary: dict[str, object], path: Path) -> None:
    by_count = summary["by_count"]
    assert isinstance(by_count, dict)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = ["demo_episodes", "n_seeds"]
        for m in METRICS:
            header += [f"{m}_mean", f"{m}_std"]
        writer.writerow(header)
        for n, row in by_count.items():
            line = [n, len(row["seeds"])]
            for m in METRICS:
                line += [row[m]["mean"], row[m]["std"]]
            writer.writerow(line)


def _style(ax: plt.Axes, title: str, xlabel: str) -> None:
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID)


def plot(
    results: dict[int, dict[int, dict[str, float]]],
    summary: dict[str, object],
    out_path: Path,
    expert: dict[str, float] | None = None,
) -> None:
    by_count = summary["by_count"]
    assert isinstance(by_count, dict)
    counts = np.array(sorted(by_count))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)

    # Left: success rate against number of demos, each seed as a dot plus mean and std.
    for n in counts:
        vals = [results[n][s]["success_rate"] * 100 for s in results[n]]
        ax1.scatter([n] * len(vals), vals, color=BLUE, alpha=0.35, s=18, linewidths=0)
    means = np.array([by_count[n]["success_rate"]["mean"] * 100 for n in counts])
    stds = np.nan_to_num(np.array([by_count[n]["success_rate"]["std"] * 100 for n in counts]))
    ax1.errorbar(
        counts,
        means,
        yerr=stds,
        color=BLUE,
        linewidth=2,
        marker="o",
        markersize=6,
        capsize=3,
        label="BC, mean and std over seeds",
    )
    if expert is not None:
        ax1.axhline(
            expert["success_rate"] * 100,
            color=MUTED,
            linestyle="--",
            linewidth=1.2,
            label="PPO expert",
        )
    ax1.set_xscale("log")
    ax1.set_xticks(counts, [str(n) for n in counts])
    ax1.set_ylim(0, 105)
    ax1.legend(frameon=False, labelcolor=TEXT, loc="lower right")
    _style(ax1, "Test success rate (%)", "demo episodes (50 expert labels each)")

    # Right: copy error on expert states versus on the states BC visits itself.
    for key, colour, label in [
        ("val_action_error", BLUE, "on expert's states (held-out demos)"),
        ("expert_gap_mean", ORANGE, "on BC's own states (test episodes)"),
    ]:
        m = np.array([by_count[n][key]["mean"] for n in counts])
        ax2.plot(counts, m, color=colour, linewidth=2, marker="o", markersize=6, label=label)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xticks(counts, [str(n) for n in counts])
    ax2.legend(frameon=False, labelcolor=TEXT)
    _style(ax2, "Action error vs expert, mean of ||a - a*||^2", "demo episodes")

    fig.suptitle("Behaviour cloning on Reacher-v5", color=TEXT, x=0.01, ha="left")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarise BC results across seeds.")
    parser.add_argument("--results-dir", default="results/bc")
    parser.add_argument(
        "--expert-results", default="results/ppo/seed_3", help="folder with the expert's scores"
    )
    args = parser.parse_args()
    results_dir = Path(args.results_dir)

    results = collect(results_dir)
    summary = summarise_counts(results)
    expert_path = Path(args.expert_results) / "test_metrics.json"
    expert = load_json(expert_path) if expert_path.exists() else None

    save_json(summary, results_dir / "summary.json")
    write_csv(summary, results_dir / "summary.csv")
    plot(results, summary, results_dir / "bc_vs_demos.png", expert)

    by_count = summary["by_count"]
    assert isinstance(by_count, dict)
    print(
        "demos | labels | success (mean +/- std) | final dist cm | "
        "err expert states | err own states"
    )
    for n, row in by_count.items():
        sr, fd = row["success_rate"], row["final_distance_mean"]
        print(
            f"{n:>5} | {int(row['n_expert_labels']['mean']):>6} | "
            f"{sr['mean'] * 100:5.1f}% +/- {sr['std'] * 100:4.1f} | "
            f"{fd['mean'] * 100:5.2f} +/- {fd['std'] * 100:4.2f} | "
            f"{row['val_action_error']['mean']:.2e} | {row['expert_gap_mean']['mean']:.2e}"
        )
    if expert is not None:
        print(f"expert: success {expert['success_rate'] * 100:.1f}%")
    print(f"wrote {results_dir / 'summary.json'}, summary.csv and bc_vs_demos.png")


if __name__ == "__main__":
    main()
