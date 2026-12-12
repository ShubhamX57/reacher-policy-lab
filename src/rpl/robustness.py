"""Test trained policies under shifted physics.

    python -m rpl.robustness --config configs/robustness.yaml
    python -m rpl.robustness --config configs/robustness.yaml --policies ppo ppo_dr

Each policy seed plays the same test episodes under every condition in the
config. Physics changes and action noise come from rpl.randomise, and the
noise is seeded from the episode seed, so every policy meets exactly the same
noise in the same episode.

Writes one CSV per policy group, results/robustness/runs/<name>.csv, with one
row per (seed, condition). rpl.summarise_robustness turns these into tables
and plots. Running only some groups leaves the files of the others alone.

A group is only tested if every one of its seeds has a trained model file.
If any are missing (for example training stopped halfway, or the optional
wide DR ablation was never run), the group is skipped with a message and the
other groups still run. A half-finished group is never mixed in.
"""

from __future__ import annotations

import argparse
import csv
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from rpl.config import EnvConfig, env_config_from_dict, load_yaml
from rpl.envs import make_env
from rpl.evaluate import Policy, evaluate_policy, final_test_seeds, robustness_score, summarise
from rpl.randomise import PhysicsShift, PhysicsShiftWrapper

DEFAULT_FAMILY = "default"
MODEL_FILES = {"ppo": "model.zip", "mlp": "policy.pt"}
POLICY_KINDS = tuple(MODEL_FILES)
RUN_FIELDS = (
    "policy",
    "seed",
    "condition",
    "family",
    "n_episodes",
    "success_rate",
    "final_distance_mean",
    "return_mean",
    "smoothness_mean",
)


@dataclass(frozen=True)
class Condition:
    name: str
    family: str
    shift: PhysicsShift = PhysicsShift()


@dataclass(frozen=True)
class PolicyGroup:
    name: str
    label: str
    kind: str
    run_dir: str
    seeds: list[int]

    def __post_init__(self) -> None:
        if self.kind not in POLICY_KINDS:
            raise ValueError(f"policy {self.name}: kind must be one of {POLICY_KINDS}")
        if not self.seeds:
            raise ValueError(f"policy {self.name}: needs at least one seed")

    def seed_dir(self, seed: int) -> Path:
        return Path(self.run_dir) / f"seed_{seed}"

    def model_path(self, seed: int) -> Path:
        return self.seed_dir(seed) / MODEL_FILES[self.kind]

    def missing_seeds(self) -> list[int]:
        """Seeds with no trained model file yet.

        Training writes the model file only at the very end, so a seed folder
        on its own (from a run that was stopped) still counts as missing.
        """
        return [s for s in self.seeds if not self.model_path(s).is_file()]


@dataclass(frozen=True)
class RobustnessConfig:
    conditions: list[Condition]
    policies: list[PolicyGroup]
    score_families: list[str]
    episodes: int = 100
    results_dir: str = "results/robustness"
    plots: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.episodes <= 0:
            raise ValueError("episodes must be > 0")
        names = [c.name for c in self.conditions]
        if len(set(names)) != len(names):
            raise ValueError("condition names must be unique")
        defaults = [c for c in self.conditions if c.family == DEFAULT_FAMILY]
        if len(defaults) != 1 or not defaults[0].shift.is_nominal:
            raise ValueError("need exactly one condition in family 'default', with no shift")
        families = {c.family for c in self.conditions}
        if not self.score_families:
            raise ValueError("score_families is empty")
        for fam in self.score_families:
            if fam == DEFAULT_FAMILY or fam not in families:
                raise ValueError(f"score family {fam!r} has no shifted conditions")
        groups = [p.name for p in self.policies]
        if len(set(groups)) != len(groups):
            raise ValueError("policy names must be unique")

    @property
    def default(self) -> Condition:
        return next(c for c in self.conditions if c.family == DEFAULT_FAMILY)

    def scored(self) -> list[Condition]:
        return [c for c in self.conditions if c.family in self.score_families]

    def families(self) -> list[str]:
        """Every family of shifted conditions, in config order."""
        shifted = [c.family for c in self.conditions if c.family != DEFAULT_FAMILY]
        return list(dict.fromkeys(shifted))

    def policy(self, name: str) -> PolicyGroup:
        for p in self.policies:
            if p.name == name:
                return p
        raise KeyError(f"no policy called {name!r} in the config")


def load_robustness_config(path: str | Path) -> tuple[EnvConfig, RobustnessConfig]:
    """Read a robustness config.

    Instead of its own list, a config can say `conditions_from: <other config>`
    to reuse that file's conditions and score_families, so two envs are tested
    under exactly the same shifts.
    """
    raw = load_yaml(path)
    section = dict(raw.get("robustness", {}))
    source = section.pop("conditions_from", None)
    if source is not None:
        if "conditions" in section:
            raise ValueError("give either conditions or conditions_from, not both")
        other = load_yaml(source).get("robustness", {})
        section["conditions"] = other.get("conditions", [])
        section.setdefault("score_families", other.get("score_families", []))
    allowed = set(RobustnessConfig.__dataclass_fields__)
    unknown = set(section) - allowed
    if unknown:
        raise ValueError(f"Unknown robustness config keys: {sorted(unknown)}")
    conditions = []
    for c in section.pop("conditions", []):
        extra = set(c) - {"name", "family", "shift"}
        if extra:
            raise ValueError(f"condition {c.get('name')}: unknown keys {sorted(extra)}")
        shift = PhysicsShift.from_dict(c.get("shift") or {})
        conditions.append(Condition(name=str(c["name"]), family=str(c["family"]), shift=shift))
    policies = [PolicyGroup(**p) for p in section.pop("policies", [])]
    return env_config_from_dict(raw), RobustnessConfig(
        conditions=conditions, policies=policies, **section
    )


def load_policy(group: PolicyGroup, seed: int) -> Policy:
    from rpl.bc import BCPolicy
    from rpl.policies import load_ppo_policy

    path = group.model_path(seed)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Train this seed first, or leave the group out with --policies."
        )
    if group.kind == "ppo":
        return load_ppo_policy(path.parent)
    return BCPolicy.load(path)


def evaluate_conditions(
    policy: Policy, env_cfg: EnvConfig, conditions: list[Condition], seeds: list[int]
) -> dict[str, dict[str, float]]:
    """Summary metrics for each condition, keyed by condition name."""
    env = PhysicsShiftWrapper(make_env(env_cfg))
    out = {}
    try:
        for cond in conditions:
            env.set_shift(cond.shift)
            out[cond.name] = summarise(evaluate_policy(env, policy, seeds))
    finally:
        env.close()
    return out


def run_group(
    group: PolicyGroup, env_cfg: EnvConfig, cfg: RobustnessConfig
) -> list[dict[str, Any]]:
    seeds = final_test_seeds(cfg.episodes)
    rows: list[dict[str, Any]] = []
    for seed in group.seeds:
        start = time.perf_counter()
        metrics = evaluate_conditions(load_policy(group, seed), env_cfg, cfg.conditions, seeds)
        for cond in cfg.conditions:
            m = metrics[cond.name]
            rows.append(
                {
                    "policy": group.name,
                    "seed": seed,
                    "condition": cond.name,
                    "family": cond.family,
                    **{k: m[k] for k in RUN_FIELDS[4:]},
                }
            )
        score = robustness_score(
            metrics[cfg.default.name]["success_rate"],
            [metrics[c.name]["success_rate"] for c in cfg.scored()],
        )
        print(
            f"  {group.name} seed {seed}: default success "
            f"{score['default_success'] * 100:5.1f}% | robustness score "
            f"{score['robustness_score'] * 100:5.1f}% | worst "
            f"{score['worst_success'] * 100:5.1f}% ({time.perf_counter() - start:.0f} s)"
        )
    return rows


def write_rows(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RUN_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Test policies under shifted physics.")
    parser.add_argument("--config", default="configs/robustness.yaml")
    parser.add_argument("--policies", nargs="+", help="only these policy groups (by name)")
    args = parser.parse_args()

    torch.set_num_threads(1)
    env_cfg, cfg = load_robustness_config(args.config)
    groups = [cfg.policy(n) for n in args.policies] if args.policies else cfg.policies
    skipped = []
    for group in groups:
        missing = group.missing_seeds()
        if missing:
            where = group.run_dir
            print(f"{group.label}: skipped, no trained model for seeds {missing} in {where}")
            skipped.append(group.name)
            continue
        print(f"{group.label}: {len(group.seeds)} seeds x {len(cfg.conditions)} conditions")
        rows = run_group(group, env_cfg, cfg)
        path = Path(cfg.results_dir) / "runs" / f"{group.name}.csv"
        write_rows(rows, path)
        print(f"  wrote {path}")
    if skipped:
        print(
            f"\nSkipped {', '.join(skipped)}. Train the missing seeds, then run "
            f"python -m rpl.robustness --policies {' '.join(skipped)}"
        )
        if args.policies:
            raise SystemExit(1)  # these groups were asked for by name, so this is a failure


if __name__ == "__main__":
    main()
