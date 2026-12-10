"""Compare DAgger with BC at the same number of expert labels.

    python -m rpl.summarise_dagger --bc-results results/bc --dagger-results results/dagger

BC with N demo episodes and DAgger with a budget of N episodes both use
N x 50 expert labels, so they are matched on that. Writes:
    results/dagger/comparison.json
    results/dagger/comparison.csv
    results/dagger/dagger_vs_bc.png
    results/dagger/rounds.png   success of the rollouts collected in each DAgger round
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

BLUE = "#257de0"  # BC
ORANGE = "#f47230"  # DAgger
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
METRICS = (
    "success_rate",
    "final_distance_mean",
    "expert_gap_mean",
    "val_action_error",
    "smoothness_mean",
)


def _num(name: str) -> int:
    return int(name.split("_")[1])


def collect(results_dir: Path, prefix: str) -> dict[int, dict[int, dict[str, float]]]:
    """{labels: {seed: metrics}} from <prefix>_<N>/seed_<s>/test_metrics.json."""
    out: dict[int, dict[int, dict[str, float]]] = {}
    for group in sorted(results_dir.glob(f"{prefix}_*"), key=lambda p: _num(p.name)):
        for seed_dir in sorted(group.glob("seed_*"), key=lambda p: _num(p.name)):
            path = seed_dir / "test_metrics.json"
            if path.exists():
                m = load_json(path)
                out.setdefault(int(m["n_expert_labels"]), {})[_num(seed_dir.name)] = m
    return out


def summarise(runs: dict[int, dict[int, dict[str, float]]]) -> dict[int, dict[str, object]]:
    return {
        labels: {
            "seeds": sorted(seeds),
            **{m: across_seeds([seeds[s][m] for s in seeds]) for m in METRICS},
        }
        for labels, seeds in runs.items()
    }


def compare(bc_dir: Path, dagger_dir: Path) -> dict[str, object]:
    bc = summarise(collect(bc_dir, "n"))
    dagger = summarise(collect(dagger_dir, "b"))
    if not dagger:
        raise FileNotFoundError(f"no DAgger results in {dagger_dir}")
    matched = sorted(set(bc) & set(dagger))
    return {"matched_labels": matched, "bc": bc, "dagger": dagger}


def write_csv(comparison: dict[str, object], path: Path) -> None:
    bc, dagger = comparison["bc"], comparison["dagger"]
    assert isinstance(bc, dict) and isinstance(dagger, dict)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["labels", "method", "n_seeds"] + [f"{m}_{k}" for m in METRICS for k in ("mean", "std")]
        )
        for name, table in (("bc", bc), ("dagger", dagger)):
            for labels, row in sorted(table.items()):
                writer.writerow(
                    [labels, name, len(row["seeds"])]
                    + [row[m][k] for m in METRICS for k in ("mean", "std")]
                )


def _style(ax: plt.Axes, title: str, xlabel: str) -> None:
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=MUTED)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID)


def plot_comparison(
    comparison: dict[str, object], out_path: Path, expert: dict[str, float] | None
) -> None:
    labels = comparison["matched_labels"]
    assert isinstance(labels, list)
    if not labels:
        raise ValueError("no label budgets where both BC and DAgger have results")
    x = np.array(labels)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    for name, colour, offset in (("bc", BLUE, 0.97), ("dagger", ORANGE, 1.03)):
        table = comparison[name]
        assert isinstance(table, dict)
        sr = np.array([table[n]["success_rate"]["mean"] * 100 for n in labels])
        sd = np.nan_to_num(np.array([table[n]["success_rate"]["std"] * 100 for n in labels]))
        ax1.errorbar(
            x * offset,
            sr,
            yerr=sd,
            color=colour,
            linewidth=2,
            marker="o",
            markersize=6,
            capsize=3,
            label="BC" if name == "bc" else "DAgger",
        )
        gap = np.array([table[n]["expert_gap_mean"]["mean"] for n in labels])
        ax2.plot(
            x,
            gap,
            color=colour,
            linewidth=2,
            marker="o",
            markersize=6,
            label="BC" if name == "bc" else "DAgger",
        )
    if expert is not None:
        ax1.axhline(
            expert["success_rate"] * 100,
            color=MUTED,
            linestyle="--",
            linewidth=1.2,
            label="PPO expert",
        )
    for ax in (ax1, ax2):
        ax.set_xscale("log")
        ax.set_xticks(x, [f"{n:,}" for n in labels])
        ax.minorticks_off()
    ax1.set_ylim(0, 105)
    ax2.set_yscale("log")
    ax1.legend(frameon=False, labelcolor=TEXT, loc="lower right")
    ax2.legend(frameon=False, labelcolor=TEXT)
    _style(ax1, "Test success rate (%), mean and std over seeds", "expert labels")
    _style(ax2, "Error on the policy's own states, ||a - a*||^2", "expert labels")
    fig.suptitle("DAgger vs BC at equal expert-label budgets", color=TEXT, x=0.01, ha="left")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def read_rounds(dagger_dir: Path) -> dict[int, list[np.ndarray]]:
    """{budget: [rollout_success per round, one array per seed]} from rounds.csv files."""
    out: dict[int, list[np.ndarray]] = {}
    for group in sorted(dagger_dir.glob("b_*"), key=lambda p: _num(p.name)):
        for seed_dir in sorted(group.glob("seed_*"), key=lambda p: _num(p.name)):
            path = seed_dir / "rounds.csv"
            if path.exists():
                with path.open(encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))
                out.setdefault(_num(group.name), []).append(
                    np.array([float(r["rollout_success"]) for r in rows[1:]])
                )
    return out


def plot_rounds(dagger_dir: Path, out_path: Path) -> None:
    rounds = read_rounds(dagger_dir)
    if not rounds:
        raise FileNotFoundError(f"no rounds.csv files in {dagger_dir}")
    budgets = sorted(rounds)
    fig, axes = plt.subplots(
        1, len(budgets), figsize=(2.6 * len(budgets), 3.2), sharey=True, constrained_layout=True
    )
    axes = np.atleast_1d(axes)
    for ax, b in zip(axes, budgets, strict=True):
        curves = np.stack(rounds[b]) * 100
        r = np.arange(1, curves.shape[1] + 1)
        for c in curves:
            ax.plot(r, c, color=ORANGE, alpha=0.3, linewidth=1)
        ax.plot(r, curves.mean(axis=0), color=ORANGE, linewidth=2, marker="o", markersize=5)
        ax.set_xticks(r)
        ax.set_ylim(0, 105)
        _style(ax, f"budget {b} episodes", "round")
    axes[0].set_ylabel("rollout success (%)", color=MUTED)
    fig.suptitle(
        "DAgger: success of each round's rollouts (learner mixed with expert, "
        "thin lines are single seeds)",
        color=TEXT,
        x=0.01,
        ha="left",
    )
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare DAgger with BC.")
    parser.add_argument("--bc-results", default="results/bc")
    parser.add_argument("--dagger-results", default="results/dagger")
    parser.add_argument("--expert-results", default="results/ppo/seed_3")
    args = parser.parse_args()
    dagger_dir = Path(args.dagger_results)

    comparison = compare(Path(args.bc_results), dagger_dir)
    expert_path = Path(args.expert_results) / "test_metrics.json"
    expert = load_json(expert_path) if expert_path.exists() else None
    save_json(comparison, dagger_dir / "comparison.json")
    write_csv(comparison, dagger_dir / "comparison.csv")
    plot_comparison(comparison, dagger_dir / "dagger_vs_bc.png", expert)
    plot_rounds(dagger_dir, dagger_dir / "rounds.png")

    bc, dagger, matched = comparison["bc"], comparison["dagger"], comparison["matched_labels"]
    assert isinstance(bc, dict) and isinstance(dagger, dict) and isinstance(matched, list)
    print(
        "labels | BC success      | DAgger success  | own-state err BC / DAgger | "
        "own / expert-state err BC / DAgger"
    )
    for n in matched:
        b, d = bc[n], dagger[n]
        bs, ds = b["success_rate"], d["success_rate"]
        bg, dg = b["expert_gap_mean"]["mean"], d["expert_gap_mean"]["mean"]
        bv, dv = b["val_action_error"]["mean"], d["val_action_error"]["mean"]
        print(
            f"{n:>6} | {bs['mean'] * 100:5.1f}% +/- {bs['std'] * 100:4.1f}"
            f" | {ds['mean'] * 100:5.1f}% +/- {ds['std'] * 100:4.1f}"
            f" | {bg:.2e} / {dg:.2e}       | {bg / bv:.2f}x / {dg / dv:.2f}x"
        )
    missing = sorted(set(dagger) - set(bc))
    if missing:
        print(
            f"no BC results at {missing} labels. Run: python -m rpl.bc --counts "
            + " ".join(str(m // 50) for m in missing)
        )
    print(f"wrote {dagger_dir}/comparison.json, comparison.csv, dagger_vs_bc.png and rounds.png")


if __name__ == "__main__":
    main()
