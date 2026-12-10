"""Combine the per-seed PPO results into one table and one learning-curve plot.

    python -m rpl.summarise_ppo --results-dir results/ppo

Reads only the files that train_ppo.py saved, so the plot and the table can
be rebuilt at any time without retraining. Writes:
    results/ppo/summary.json        mean, std, min and max across seeds
    results/ppo/summary.csv         one row per seed, plus mean and std rows
    results/ppo/learning_curves.png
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

METRICS = ("success_rate", "final_distance_mean", "return_mean", "smoothness_mean")

# Colours from a colour-blind checked palette: one blue for the mean, a pale
# version of it for the single seeds, grey text and a light grid.
MEAN_COLOUR = "#257de0"
SEED_COLOUR = "#a9c9f0"
TEXT_COLOUR = "#191919"
MUTED_COLOUR = "#666666"
GRID_COLOUR = "#e6e6e6"


def seed_dirs(results_dir: Path) -> list[Path]:
    dirs = [p for p in results_dir.glob("seed_*") if p.is_dir()]
    return sorted(dirs, key=lambda p: int(p.name.split("_")[1]))


def read_learning_curve(path: Path) -> dict[str, np.ndarray]:
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path} has no rows")
    return {key: np.array([float(r[key]) for r in rows]) for key in rows[0]}


def summarise_seeds(results_dir: Path) -> dict[str, object]:
    per_seed: dict[int, dict[str, float]] = {}
    for d in seed_dirs(results_dir):
        metrics_path = d / "test_metrics.json"
        if metrics_path.exists():
            per_seed[int(d.name.split("_")[1])] = load_json(metrics_path)
    if not per_seed:
        raise FileNotFoundError(f"no seed_*/test_metrics.json files in {results_dir}")
    across = {m: across_seeds([per_seed[s][m] for s in per_seed]) for m in METRICS}
    return {"seeds": sorted(per_seed), "per_seed": per_seed, "across_seeds": across}


def write_summary_csv(summary: dict[str, object], path: Path) -> None:
    per_seed = summary["per_seed"]
    across = summary["across_seeds"]
    assert isinstance(per_seed, dict) and isinstance(across, dict)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", *METRICS])
        for seed, m in per_seed.items():
            writer.writerow([seed, *(m[k] for k in METRICS)])
        writer.writerow(["mean", *(across[k]["mean"] for k in METRICS)])
        writer.writerow(["std", *(across[k]["std"] for k in METRICS)])


def plot_learning_curves(results_dir: Path, out_path: Path) -> None:
    curves = {}
    for d in seed_dirs(results_dir):
        p = d / "learning_curve.csv"
        if p.exists():
            curves[d.name] = read_learning_curve(p)
    if not curves:
        raise FileNotFoundError(f"no seed_*/learning_curve.csv files in {results_dir}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    panels = [
        ("success_rate", 100.0, "Validation success rate (%)"),
        ("final_distance_mean", 100.0, "Validation final distance (cm)"),
    ]
    for ax, (key, scale, title) in zip(axes, panels, strict=True):
        for i, curve in enumerate(curves.values()):
            ax.plot(
                curve["timesteps"],
                curve[key] * scale,
                color=SEED_COLOUR,
                linewidth=1.2,
                label="single seed" if i == 0 else None,
            )
        # The mean is only drawn where every seed has a point at the same step.
        lengths = {len(c["timesteps"]) for c in curves.values()}
        n = min(lengths)
        steps = next(iter(curves.values()))["timesteps"][:n]
        stacked = np.stack([c[key][:n] for c in curves.values()]) * scale
        ax.plot(
            steps,
            stacked.mean(axis=0),
            color=MEAN_COLOUR,
            linewidth=2.2,
            label=f"mean of {len(curves)} seeds",
        )
        ax.set_title(title, color=TEXT_COLOUR, fontsize=11, loc="left")
        ax.set_xlabel("environment steps", color=MUTED_COLOUR)
        ax.grid(True, color=GRID_COLOUR, linewidth=0.8)
        ax.tick_params(colors=MUTED_COLOUR)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color(GRID_COLOUR)
    axes[0].set_ylim(0, 100)
    axes[1].set_ylim(bottom=0)
    axes[0].legend(frameon=False, labelcolor=TEXT_COLOUR)
    fig.suptitle("PPO on Reacher-v5", color=TEXT_COLOUR, x=0.01, ha="left")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarise PPO results across seeds.")
    parser.add_argument("--results-dir", default="results/ppo")
    args = parser.parse_args()
    results_dir = Path(args.results_dir)

    summary = summarise_seeds(results_dir)
    save_json(summary, results_dir / "summary.json")
    write_summary_csv(summary, results_dir / "summary.csv")
    plot_learning_curves(results_dir, results_dir / "learning_curves.png")

    across = summary["across_seeds"]
    per_seed = summary["per_seed"]
    assert isinstance(across, dict) and isinstance(per_seed, dict)
    print(f"seeds: {summary['seeds']}")
    for seed, m in per_seed.items():
        print(
            f"  seed {seed}: success {m['success_rate'] * 100:5.1f}% | "
            f"final dist {m['final_distance_mean'] * 100:5.2f} cm"
        )
    sr, fd = across["success_rate"], across["final_distance_mean"]
    print(
        f"across seeds: success {sr['mean'] * 100:.1f}% +/- {sr['std'] * 100:.1f} "
        f"(min {sr['min'] * 100:.1f}, max {sr['max'] * 100:.1f}) | "
        f"final dist {fd['mean'] * 100:.2f} +/- {fd['std'] * 100:.2f} cm"
    )
    print(f"wrote {results_dir / 'summary.json'}, summary.csv and learning_curves.png")


if __name__ == "__main__":
    main()
