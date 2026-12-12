import csv
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from rpl.bc import MLP, BCPolicy
from rpl.envs import make_env
from rpl.evaluate import evaluate_policy, summarise
from rpl.policies import ZeroPolicy
from rpl.randomise import PhysicsShift
from rpl.robustness import (
    RUN_FIELDS,
    Condition,
    PolicyGroup,
    RobustnessConfig,
    evaluate_conditions,
    load_policy,
    load_robustness_config,
    run_group,
    write_rows,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def small_config(tmp_path: Path, run_dir: Path, seeds=(0, 1)) -> RobustnessConfig:
    return RobustnessConfig(
        conditions=[
            Condition("default", "default"),
            Condition("heavy", "mass", PhysicsShift(mass_scale=3.0)),
            Condition("noisy", "noise", PhysicsShift(action_noise_std=0.3)),
            Condition("links", "links_only", PhysicsShift(link_mass_scale=10.0)),
        ],
        policies=[
            PolicyGroup("mlp", "Tiny MLP", "mlp", str(run_dir), list(seeds)),
        ],
        score_families=["mass", "noise"],
        episodes=3,
        results_dir=str(tmp_path / "results"),
    )


def save_tiny_mlp(folder: Path, seed: int) -> None:
    torch.manual_seed(seed)
    net = MLP(10, 2, [8])
    BCPolicy(net, np.zeros(10), np.ones(10), [8]).save(folder / "policy.pt")


def write_yaml(tmp_path: Path, section: dict) -> Path:
    p = tmp_path / "rob.yaml"
    p.write_text(yaml.safe_dump({"robustness": section}))
    return p


def test_repo_robustness_config_loads():
    env_cfg, cfg = load_robustness_config(REPO_ROOT / "configs" / "robustness.yaml")
    assert cfg.default.name == "default"
    assert cfg.episodes == 100
    scored = cfg.scored()
    assert len(scored) == 12
    assert all(c.family in ("mass", "damping", "friction", "noise") for c in scored)
    assert "links_only_x10" not in [c.name for c in scored]
    assert cfg.families() == [
        "mass",
        "damping",
        "friction",
        "noise",
        "links_only",
        "delay",
        "obs_noise",
    ]
    delays = [c.shift.action_delay_steps for c in cfg.conditions if c.family == "delay"]
    assert delays == [2, 3, 5]
    assert [p.name for p in cfg.policies] == [
        "ppo",
        "ppo_dr",
        "ppo_dr_wide",
        "ppo_dr_hist",
        "bc_100",
        "dagger_100",
    ]
    for spec in cfg.plots.values():
        assert len(spec["policies"]) <= 3
        for name in spec["policies"]:
            cfg.policy(name)


@pytest.mark.parametrize("dr_config", ["ppo_dr.yaml", "ppo_dr_wide.yaml"])
def test_new_shifts_are_outside_both_dr_ranges(dr_config):
    from rpl.train_ppo import load_ppo_config

    _, cfg = load_robustness_config(REPO_ROOT / "configs" / "robustness.yaml")
    ranges = load_ppo_config(REPO_ROOT / "configs" / dr_config)[1].ranges()
    assert ranges is not None
    for c in cfg.conditions:
        if c.family in ("delay", "obs_noise"):
            assert not ranges.contains(c.shift)


@pytest.mark.parametrize(
    "dr_config, expected",
    [("ppo_dr.yaml", [True, False, False]), ("ppo_dr_wide.yaml", [True, True, False])],
)
def test_repo_levels_against_dr_ranges(dr_config, expected):
    """Main DR covers only mild levels, wide DR covers mild and medium, nothing covers strong."""
    from rpl.train_ppo import load_ppo_config

    _, cfg = load_robustness_config(REPO_ROOT / "configs" / "robustness.yaml")
    ranges = load_ppo_config(REPO_ROOT / "configs" / dr_config)[1].ranges()
    assert ranges is not None
    for family in cfg.score_families:
        levels = [c for c in cfg.conditions if c.family == family]
        assert [ranges.contains(c.shift) for c in levels] == expected


@pytest.mark.parametrize(
    "section, message",
    [
        (
            {"conditions": [{"name": "a", "family": "mass"}], "score_families": ["mass"]},
            "exactly one condition in family 'default'",
        ),
        (
            {
                "conditions": [
                    {"name": "a", "family": "default", "shift": {"friction": 1.0}},
                    {"name": "b", "family": "mass", "shift": {"mass_scale": 2.0}},
                ],
                "score_families": ["mass"],
            },
            "exactly one condition in family 'default'",
        ),
        (
            {
                "conditions": [
                    {"name": "a", "family": "default"},
                    {"name": "a", "family": "mass", "shift": {"mass_scale": 2.0}},
                ],
                "score_families": ["mass"],
            },
            "unique",
        ),
        (
            {
                "conditions": [
                    {"name": "a", "family": "default"},
                    {"name": "b", "family": "mass", "shift": {"mass_scale": 2.0}},
                ],
                "score_families": ["gravity"],
            },
            "no shifted conditions",
        ),
        (
            {
                "conditions": [{"name": "a", "family": "default", "level": 1}],
                "score_families": ["mass"],
            },
            "unknown keys",
        ),
        ({"episode": 10}, "Unknown robustness config keys"),
    ],
)
def test_bad_robustness_config_rejected(tmp_path, section, message):
    with pytest.raises(ValueError, match=message):
        load_robustness_config(write_yaml(tmp_path, section))


def test_bad_policy_kind_rejected():
    with pytest.raises(ValueError, match="kind"):
        PolicyGroup("x", "X", "sb3", "runs/x", [0])


def test_default_condition_matches_plain_evaluation(env_cfg):
    seeds = [1_000_000, 1_000_001]
    conds = [Condition("default", "default"), Condition("heavy", "mass", PhysicsShift(3.0))]
    got = evaluate_conditions(ZeroPolicy(), env_cfg, conds, seeds)
    env = make_env(env_cfg)
    plain = summarise(evaluate_policy(env, ZeroPolicy(), seeds))
    env.close()
    assert got["default"] == plain
    assert set(got) == {"default", "heavy"}


def test_conditions_do_not_leak_into_each_other(env_cfg):
    """The default condition must give the same result before and after a shift."""
    seeds = [1_000_000, 1_000_001]
    d = Condition("default", "default")
    noisy = Condition("noisy", "noise", PhysicsShift(action_noise_std=0.3))
    heavy = Condition("heavy", "mass", PhysicsShift(mass_scale=3.0))
    first = evaluate_conditions(ZeroPolicy(), env_cfg, [d, noisy, heavy], seeds)
    second = evaluate_conditions(ZeroPolicy(), env_cfg, [heavy, noisy, d], seeds)
    for name in ("default", "noisy", "heavy"):
        assert first[name] == second[name]


def test_missing_model_gives_clear_error(tmp_path):
    group = PolicyGroup("ppo_dr", "PPO + DR", "ppo", str(tmp_path / "nothing"), [0])
    with pytest.raises(FileNotFoundError, match="--policies"):
        load_policy(group, 0)
    # A seed folder from a run that was stopped, with no model.zip in it.
    (tmp_path / "nothing" / "seed_0").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="model.zip not found"):
        load_policy(group, 0)


def test_missing_seeds(tmp_path):
    group = PolicyGroup("g", "G", "mlp", str(tmp_path), [0, 1, 2])
    assert group.missing_seeds() == [0, 1, 2]
    save_tiny_mlp(tmp_path / "seed_0", 0)
    (tmp_path / "seed_1").mkdir()  # stopped run: folder but no policy.pt
    assert group.missing_seeds() == [1, 2]
    save_tiny_mlp(tmp_path / "seed_1", 1)
    save_tiny_mlp(tmp_path / "seed_2", 2)
    assert group.missing_seeds() == []


def write_main_config(tmp_path: Path) -> Path:
    for seed in (0, 1):
        save_tiny_mlp(tmp_path / "full" / f"seed_{seed}", seed)
    save_tiny_mlp(tmp_path / "half" / "seed_0", 0)
    (tmp_path / "half" / "seed_1").mkdir(parents=True)
    section = {
        "episodes": 2,
        "results_dir": str(tmp_path / "results"),
        "score_families": ["noise"],
        "conditions": [
            {"name": "default", "family": "default"},
            {"name": "noisy", "family": "noise", "shift": {"action_noise_std": 0.2}},
        ],
        "policies": [
            {
                "name": "half",
                "label": "Half",
                "kind": "mlp",
                "run_dir": str(tmp_path / "half"),
                "seeds": [0, 1],
            },
            {
                "name": "full",
                "label": "Full",
                "kind": "mlp",
                "run_dir": str(tmp_path / "full"),
                "seeds": [0, 1],
            },
        ],
    }
    return write_yaml(tmp_path, section)


def test_main_skips_half_trained_group_and_keeps_going(tmp_path, monkeypatch, capsys):
    from rpl import robustness

    path = write_main_config(tmp_path)
    monkeypatch.setattr("sys.argv", ["robustness", "--config", str(path)])
    robustness.main()
    out = capsys.readouterr().out
    assert "Half: skipped, no trained model for seeds [1]" in out
    assert "--policies half" in out
    assert (tmp_path / "results" / "runs" / "full.csv").exists()
    assert not (tmp_path / "results" / "runs" / "half.csv").exists()


def test_main_fails_when_named_group_is_missing(tmp_path, monkeypatch):
    from rpl import robustness

    path = write_main_config(tmp_path)
    monkeypatch.setattr("sys.argv", ["robustness", "--config", str(path), "--policies", "half"])
    with pytest.raises(SystemExit):
        robustness.main()


def test_run_group_rows(tmp_path, env_cfg, capsys):
    run_dir = tmp_path / "runs"
    for seed in (0, 1):
        save_tiny_mlp(run_dir / f"seed_{seed}", seed)
    cfg = small_config(tmp_path, run_dir)
    rows = run_group(cfg.policies[0], env_cfg, cfg)
    assert len(rows) == 2 * len(cfg.conditions)
    assert {r["seed"] for r in rows} == {0, 1}
    assert {r["condition"] for r in rows} == {"default", "heavy", "noisy", "links"}
    assert all(r["n_episodes"] == 3 for r in rows)
    assert "robustness score" in capsys.readouterr().out

    path = tmp_path / "out" / "mlp.csv"
    write_rows(rows, path)
    with path.open() as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames) == RUN_FIELDS
        assert len(list(reader)) == len(rows)


def test_conditions_can_come_from_another_config(tmp_path, monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    env_cfg, cfg = load_robustness_config(REPO_ROOT / "configs" / "robustness_reacher3.yaml")
    _, main_cfg = load_robustness_config(REPO_ROOT / "configs" / "robustness.yaml")
    assert env_cfg.env_id == "rpl/Reacher3-v0"
    assert cfg.conditions == main_cfg.conditions
    assert cfg.score_families == main_cfg.score_families
    assert [p.name for p in cfg.policies] == ["ppo_reacher3"]


def test_conditions_and_conditions_from_together_rejected(tmp_path):
    section = {
        "conditions_from": str(REPO_ROOT / "configs" / "robustness.yaml"),
        "conditions": [{"name": "default", "family": "default"}],
    }
    with pytest.raises(ValueError, match="not both"):
        load_robustness_config(write_yaml(tmp_path, section))
