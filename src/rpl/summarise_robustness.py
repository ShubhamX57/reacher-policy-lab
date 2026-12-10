"""Tables and plots for the robustness test.

    python -m rpl.summarise_robustness --config configs/robustness.yaml \
        --dr-config configs/ppo_dr.yaml

Reads results/robustness/runs/*.csv from rpl.robustness and writes:
    results/robustness/summary.csv   success and final distance per policy and condition
    results/robustness/scores.json   robustness score per policy, mean and std over seeds
    results/robustness/scores.csv
    one PNG per entry under `plots` in the config

With --dr-config, each shifted condition is also marked as inside or outside
the ranges PPO + DR was trained on, and the score is split the same way.

The robustness score only uses score_families from the config. The mean success
of every family, scored or not, is saved too, as family_<name>.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import fields
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from rpl.evaluate import across_seeds, robustness_score, save_json  # noqa: E402
from rpl.randomise import PhysicsShift, RandomisationRanges  # noqa: E402
from rpl.robustness import (  # noqa: E402
    Condition,
    RobustnessConfig,
    load_robustness_config,
)

COLOURS = ("#257de0", "#f47230", "#00b894")  # blue, orange, aqua, used in this order
MARKERS = ("o", "s", "^")
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
SHADE = "#f3f3f3"
FIELD_LABELS = {
    "mass_scale": "mass scale (links and armature)",
    "link_mass_scale": "link mass scale",
    "damping_scale": "joint damping scale",
    "friction": "joint friction",
    "action_noise_std": "action noise std",
    "action_delay_steps": "action delay (steps of 20 ms)",
    "obs_noise_std": "observation noise std",
}
FAMILY_TITLES = {
    "mass": "Heavier arm",
    "damping": "More joint damping",
    "friction": "Joint friction",
    "noise": "Action noise",
    "delay": "Action delay",
    "obs_noise": "Observation noise",
}
SCALE_FIELDS = ("mass_scale", "link_mass_scale", "damping_scale")

Runs = dict[str, dict[int, dict[str, dict[str, float]]]]  # policy, seed, condition, metric


def read_runs(results_dir: Path) -> Runs:
    out: Runs = {}
    for path in sorted((results_dir / "runs").glob("*.csv")):
        with path.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                metrics = {
                    k: float(v)
                    for k, v in row.items()
                    if k not in ("policy", "seed", "condition", "family")
                }
                seeds = out.setdefault(row["policy"], {})
                seeds.setdefault(int(row["seed"]), {})[row["condition"]] = metrics
    return out


def missing_conditions(runs: Runs, cfg: RobustnessConfig) -> list[str]:
    """Policy seeds whose results lack a condition from the config, as messages."""
    problems = []
    for policy, seeds in runs.items():
        for seed, conds in sorted(seeds.items()):
            missing = [c.name for c in cfg.conditions if c.name not in conds]
            if missing:
                problems.append(f"{policy} seed {seed} has no results for {missing}")
    return problems


def changed_fields(shift: PhysicsShift) -> list[str]:
    nominal = PhysicsShift()
    return [f.name for f in fields(shift) if getattr(shift, f.name) != getattr(nominal, f.name)]


def family_field(cfg: RobustnessConfig, family: str) -> str:
    """The one PhysicsShift field a family changes. Used for axis labels."""
    names = {n for c in cfg.conditions if c.family == family for n in changed_fields(c.shift)}
    if len(names) != 1:
        raise ValueError(f"family {family!r} should change exactly one setting, got {names}")
    return names.pop()


def tick_label(value: float, field_name: str) -> str:
    return f"x{value:g}" if field_name in SCALE_FIELDS else f"{value:g}"


def in_range(cond: Condition, ranges: RandomisationRanges | None) -> bool | None:
    if ranges is None:
        return None
    return ranges.contains(cond.shift)


def seed_scores(
    seed_runs: dict[str, dict[str, float]],
    cfg: RobustnessConfig,
    ranges: RandomisationRanges | None,
) -> dict[str, float]:
    """Robustness score and friends for one policy seed."""
    default = seed_runs[cfg.default.name]["success_rate"]
    scored = cfg.scored()
    out = robustness_score(default, [seed_runs[c.name]["success_rate"] for c in scored])
    for family in cfg.families():
        conds = [c for c in cfg.conditions if c.family == family]
        out[f"family_{family}"] = float(np.mean([seed_runs[c.name]["success_rate"] for c in conds]))
    if ranges is not None:
        for key, inside in (("score_inside_dr_range", True), ("score_outside_dr_range", False)):
            chosen = [c for c in scored if ranges.contains(c.shift) == inside]
            subset = [seed_runs[c.name]["success_rate"] for c in chosen]
            out[key] = robustness_score(default, subset)["robustness_score"] if subset else math.nan
    return out


def score_table(
    runs: Runs, cfg: RobustnessConfig, ranges: RandomisationRanges | None
) -> dict[str, dict[str, Any]]:
    table: dict[str, dict[str, Any]] = {}
    for group in cfg.policies:
        if group.name not in runs:
            continue
        per_seed = {s: seed_scores(r, cfg, ranges) for s, r in sorted(runs[group.name].items())}
        keys = list(next(iter(per_seed.values())))
        table[group.name] = {
            "label": group.label,
            "seeds": sorted(per_seed),
            **{k: across_seeds([v[k] for v in per_seed.values()]) for k in keys},
        }
    return table


def condition_rows(
    runs: Runs, cfg: RobustnessConfig, ranges: RandomisationRanges | None
) -> list[dict[str, Any]]:
    rows = []
    for group in cfg.policies:
        if group.name not in runs:
            continue
        seeds = runs[group.name]
        for cond in cfg.conditions:
            sr = across_seeds([seeds[s][cond.name]["success_rate"] for s in sorted(seeds)])
            fd = across_seeds([seeds[s][cond.name]["final_distance_mean"] for s in sorted(seeds)])
            inside = in_range(cond, ranges)
            rows.append(
                {
                    "policy": group.name,
                    "condition": cond.name,
                    "family": cond.family,
                    "inside_dr_range": "" if inside is None else inside,
                    "n_seeds": sr["n"],
                    "success_mean": sr["mean"],
                    "success_std": sr["std"],
                    "final_distance_mean": fd["mean"],
                    "final_distance_std": fd["std"],
                }
            )
    return rows


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _style(ax: plt.Axes, title: str, xlabel: str) -> None:
    ax.set_title(title, color=TEXT, fontsize=10, loc="left")
    ax.set_xlabel(xlabel, color=MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED)


def plot_figure(
    runs: Runs,
    cfg: RobustnessConfig,
    spec: dict[str, Any],
    ranges: RandomisationRanges | None,
    out_path: Path,
) -> bool:
    """One panel per family, one line per policy.

    The families come from the plot's `families` entry, or else the scored ones.

    Policies without results are left out (with a message). Colours follow the
    order in the config, not the order of what is available, so a policy keeps
    its colour either way. Returns False if no policy in the figure has results.
    """
    names = list(spec["policies"])
    if len(names) > len(COLOURS):
        raise ValueError(f"at most {len(COLOURS)} policies per figure")
    missing = [n for n in names if n not in runs]
    if len(missing) == len(names):
        print(f"  {out_path.name}: skipped, no results yet for {missing}")
        return False
    if missing:
        print(f"  {out_path.name}: no results yet for {missing}, drawn without them")
    ref: dict[str, Any] = spec.get("reference") or {}
    ref_runs = None
    if ref and ref["policy"] in runs and int(ref["seed"]) in runs[ref["policy"]]:
        ref_runs = runs[ref["policy"]][int(ref["seed"])]

    families = list(spec.get("families") or cfg.score_families)
    fig, axes = plt.subplots(
        1, len(families), figsize=(2.9 * len(families), 3.4), sharey=True, constrained_layout=True
    )
    axes = np.atleast_1d(axes)
    shaded_note_done = False
    for ax, family in zip(axes, families, strict=True):
        field_name = family_field(cfg, family)
        conds = [cfg.default] + [c for c in cfg.conditions if c.family == family]
        x = np.arange(len(conds))
        ticks = [tick_label(getattr(c.shift, field_name), field_name) for c in conds]
        if spec.get("shade_outside_dr") and ranges is not None:
            for i, c in enumerate(conds):
                if not ranges.contains(c.shift):
                    ax.axvspan(i - 0.5, i + 0.5, color=SHADE, zorder=0, linewidth=0)
                    if not shaded_note_done:
                        ax.text(
                            i,
                            3,
                            "outside the PPO + DR\ntraining range",
                            ha="center",
                            va="bottom",
                            fontsize=7.5,
                            color=MUTED,
                        )
                        shaded_note_done = True
        if ref_runs is not None:
            ax.plot(
                x,
                [ref_runs[c.name]["success_rate"] * 100 for c in conds],
                color=MUTED,
                linestyle="--",
                linewidth=1.2,
                marker="o",
                markersize=3,
                label=ref["label"],
            )
        for i, name in enumerate(names):
            if name not in runs:
                continue
            seeds = runs[name]
            vals = np.array([[seeds[s][c.name]["success_rate"] for c in conds] for s in seeds])
            mean = vals.mean(axis=0) * 100
            std = vals.std(axis=0, ddof=1) * 100 if len(vals) > 1 else np.zeros_like(mean)
            ax.errorbar(
                x + (i - (len(names) - 1) / 2) * 0.06,
                mean,
                yerr=std,
                color=COLOURS[i],
                linewidth=2,
                marker=MARKERS[i],
                markersize=6,
                capsize=3,
                label=cfg.policy(name).label,
            )
        ax.set_xticks(x, ticks)
        ax.set_xlim(-0.5, len(conds) - 0.5)
        ax.set_ylim(0, 105)
        _style(ax, FAMILY_TITLES.get(family, family), FIELD_LABELS[field_name])
    axes[0].set_ylabel("test success (%)", color=MUTED)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncol=len(labels),
        frameon=False,
        labelcolor=TEXT,
    )
    title = spec.get("title", "")
    fig.suptitle(
        f"{title}\nLines are the mean over training seeds, bars are one standard deviation",
        color=TEXT,
        x=0.01,
        ha="left",
        fontsize=10.5,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def _pct(stats: dict[str, float]) -> str:
    if math.isnan(stats["std"]):
        return f"{stats['mean'] * 100:5.1f}"
    return f"{stats['mean'] * 100:5.1f} +/- {stats['std'] * 100:4.1f}"


def print_tables(
    scores: dict[str, dict[str, Any]], rows: list[dict[str, Any]], cfg: RobustnessConfig
) -> None:
    has_dr = any("score_inside_dr_range" in s for s in scores.values())
    header = "policy               | default success | robustness score | retained | worst"
    if has_dr:
        header += " | inside DR range | outside DR range"
    print("\nRobustness score (success %, mean +/- std over seeds)")
    print(header)
    for s in scores.values():
        line = (
            f"{s['label']:<20} | {_pct(s['default_success']):>15} | "
            f"{_pct(s['robustness_score']):>16} | {s['retained']['mean'] * 100:7.1f}% | "
            f"{s['worst_success']['mean'] * 100:5.1f}"
        )
        if has_dr:
            line += (
                f" | {_pct(s['score_inside_dr_range']):>15} | "
                f"{_pct(s['score_outside_dr_range']):>16}"
            )
        print(line)

    policies = [n for n in scores]
    print("\nMean success % by family (scored families marked *)")
    print("family           | " + " | ".join(f"{scores[n]['label']:>18}" for n in policies))
    for family in cfg.families():
        mark = "*" if family in cfg.score_families else " "
        cells = [_pct(scores[n][f"family_{family}"]).rjust(18) for n in policies]
        print(f"{family + mark:<16} | " + " | ".join(cells))

    print("\nSuccess % by condition (mean +/- std over seeds)")
    print("condition        | " + " | ".join(f"{scores[n]['label']:>18}" for n in policies))
    by_key = {(r["policy"], r["condition"]): r for r in rows}
    for cond in cfg.conditions:
        cells = []
        for n in policies:
            r = by_key[(n, cond.name)]
            cells.append(_pct({"mean": r["success_mean"], "std": r["success_std"]}).rjust(18))
        print(f"{cond.name:<16} | " + " | ".join(cells))


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarise the robustness test.")
    parser.add_argument("--config", default="configs/robustness.yaml")
    parser.add_argument("--dr-config", help="PPO + DR config, to mark the training ranges")
    args = parser.parse_args()

    _, cfg = load_robustness_config(args.config)
    ranges = None
    if args.dr_config:
        from rpl.train_ppo import load_ppo_config

        ranges = load_ppo_config(args.dr_config)[1].ranges()
    results_dir = Path(cfg.results_dir)
    runs = read_runs(results_dir)
    if not runs:
        raise FileNotFoundError(f"no results in {results_dir / 'runs'}. Run rpl.robustness first.")
    problems = missing_conditions(runs, cfg)
    if problems:
        print("\n".join(problems))
        raise SystemExit(
            "Some results are older than the config. Run python -m rpl.robustness again "
            "for those policies."
        )

    scores = score_table(runs, cfg, ranges)
    rows = condition_rows(runs, cfg, ranges)
    save_json(scores, results_dir / "scores.json")
    score_rows = []
    for name, s in scores.items():
        row: dict[str, Any] = {"policy": name, "label": s["label"], "n_seeds": len(s["seeds"])}
        for key in s:
            if key not in ("label", "seeds"):
                row[f"{key}_mean"] = s[key]["mean"]
                row[f"{key}_std"] = s[key]["std"]
        score_rows.append(row)
    write_csv(score_rows, results_dir / "scores.csv")
    write_csv(rows, results_dir / "summary.csv")
    for filename, spec in cfg.plots.items():
        if plot_figure(runs, cfg, spec, ranges, results_dir / filename):
            print(f"  wrote {results_dir / filename}")
    print_tables(scores, rows, cfg)


if __name__ == "__main__":
    main()
