import gymnasium as gym
import mujoco
import numpy as np
import pytest

from rpl.envs import make_env
from rpl.randomise import (
    DomainRandomisationWrapper,
    PhysicsShift,
    PhysicsShiftWrapper,
    RandomisationRanges,
)

ARM_BODIES = ("body0", "body1", "fingertip")
ARM_JOINTS = ("joint0", "joint1")


class RecordActions(gym.Wrapper):
    """Remembers the actions that actually reach the env."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self.seen: list[np.ndarray] = []

    def step(self, action):
        self.seen.append(np.array(action, copy=True))
        return self.env.step(action)


def body_ids(model, names):
    return [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in names]


def arm_dofs(model):
    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in ARM_JOINTS]
    return [int(model.jnt_dofadr[j]) for j in ids]


def other_dofs(model):
    return [d for d in range(model.nv) if d not in arm_dofs(model)]


def play(env, seed, actions):
    obs, _ = env.reset(seed=seed)
    out = [obs]
    for a in actions:
        obs, *_ = env.step(a)
        out.append(obs)
    return np.array(out)


FIXED_ACTIONS = [np.array([0.8, -0.5], dtype=np.float32)] * 20


def test_bad_shift_values_rejected():
    for bad in (
        {"mass_scale": 0.0},
        {"link_mass_scale": -1.0},
        {"damping_scale": 0.0},
        {"friction": -0.1},
        {"action_noise_std": -0.1},
        {"obs_noise_std": -0.1},
        {"action_delay_steps": -1},
        {"action_delay_steps": 1.5},
        {"action_delay_steps": True},
    ):
        with pytest.raises(ValueError):
            PhysicsShift(**bad)
    assert PhysicsShift().is_nominal
    assert not PhysicsShift(friction=1.0).is_nominal


def test_ranges_validation():
    with pytest.raises(ValueError, match="above high"):
        RandomisationRanges(mass_scale=(2.0, 1.0))
    with pytest.raises(ValueError):
        RandomisationRanges(mass_scale=(0.0, 1.0))
    with pytest.raises(ValueError, match="Unknown randomisation keys"):
        RandomisationRanges.from_dict({"gravity": [0, 1]})
    r = RandomisationRanges.from_dict({"mass_scale": [0.5, 2], "friction": [0, 3]})
    assert r.mass_scale == (0.5, 2.0)
    assert r.damping_scale == (1.0, 1.0)


def test_samples_stay_in_range_and_repeat():
    r = RandomisationRanges(mass_scale=(0.7, 2.0), damping_scale=(0.5, 8.0), friction=(0.0, 8.0))
    rng = np.random.default_rng(0)
    samples = [r.sample(rng) for _ in range(200)]
    assert all(r.contains(s) for s in samples)
    masses = np.array([s.mass_scale for s in samples])
    assert masses.min() < 0.9 and masses.max() > 1.8  # really spread over the range
    assert all(s.action_noise_std == 0.0 for s in samples)  # switched off stays off
    assert r.sample(np.random.default_rng(3)) == r.sample(np.random.default_rng(3))


def test_contains():
    r = RandomisationRanges(mass_scale=(0.7, 2.0), friction=(0.0, 8.0))
    assert r.contains(PhysicsShift())
    assert r.contains(PhysicsShift(mass_scale=2.0, friction=8.0))
    assert not r.contains(PhysicsShift(mass_scale=3.0))
    assert not r.contains(PhysicsShift(damping_scale=2.0))


def test_mass_shift_scales_arm_and_armature_only(env_cfg):
    env = PhysicsShiftWrapper(make_env(env_cfg))
    model = env.unwrapped.model
    mass0 = model.body_mass.copy()
    inertia0 = model.body_inertia.copy()
    armature0 = model.dof_armature.copy()
    env.set_shift(PhysicsShift(mass_scale=2.0))
    arm = body_ids(model, ARM_BODIES)
    rest = [b for b in range(model.nbody) if b not in arm]
    np.testing.assert_allclose(model.body_mass[arm], 2 * mass0[arm])
    np.testing.assert_allclose(model.body_inertia[arm], 2 * inertia0[arm])
    np.testing.assert_allclose(model.body_mass[rest], mass0[rest])
    np.testing.assert_allclose(model.dof_armature[arm_dofs(model)], 2 * armature0[arm_dofs(model)])
    np.testing.assert_allclose(model.dof_armature[other_dofs(model)], armature0[other_dofs(model)])
    env.close()


def test_link_mass_shift_leaves_armature(env_cfg):
    env = PhysicsShiftWrapper(make_env(env_cfg))
    model = env.unwrapped.model
    armature0 = model.dof_armature.copy()
    mass0 = model.body_mass.copy()
    env.set_shift(PhysicsShift(link_mass_scale=3.0))
    arm = body_ids(model, ARM_BODIES)
    np.testing.assert_allclose(model.body_mass[arm], 3 * mass0[arm])
    np.testing.assert_array_equal(model.dof_armature, armature0)
    env.close()


def test_damping_and_friction_on_arm_joints_only(env_cfg):
    env = PhysicsShiftWrapper(make_env(env_cfg))
    model = env.unwrapped.model
    damping0 = model.dof_damping.copy()
    friction0 = model.dof_frictionloss.copy()
    env.set_shift(PhysicsShift(damping_scale=4.0, friction=2.5))
    arm, rest = arm_dofs(model), other_dofs(model)
    np.testing.assert_allclose(model.dof_damping[arm], 4 * damping0[arm])
    np.testing.assert_allclose(model.dof_frictionloss[arm], friction0[arm] + 2.5)
    np.testing.assert_array_equal(model.dof_damping[rest], damping0[rest])
    np.testing.assert_array_equal(model.dof_frictionloss[rest], friction0[rest])
    env.close()


def test_shifts_do_not_stack(env_cfg):
    env = PhysicsShiftWrapper(make_env(env_cfg))
    model = env.unwrapped.model
    mass0 = model.body_mass.copy()
    env.set_shift(PhysicsShift(mass_scale=2.0))
    env.set_shift(PhysicsShift(mass_scale=2.0))
    arm = body_ids(model, ARM_BODIES)
    np.testing.assert_allclose(model.body_mass[arm], 2 * mass0[arm])
    env.set_shift(PhysicsShift())
    np.testing.assert_array_equal(model.body_mass, mass0)
    env.close()


def test_default_shift_changes_nothing(env_cfg):
    plain = make_env(env_cfg)
    wrapped = PhysicsShiftWrapper(make_env(env_cfg))
    np.testing.assert_array_equal(play(plain, 5, FIXED_ACTIONS), play(wrapped, 5, FIXED_ACTIONS))
    plain.close()
    wrapped.close()


def test_heavier_arm_moves_differently(env_cfg):
    plain = PhysicsShiftWrapper(make_env(env_cfg))
    heavy = PhysicsShiftWrapper(make_env(env_cfg), PhysicsShift(mass_scale=3.0))
    a = play(plain, 5, FIXED_ACTIONS)
    b = play(heavy, 5, FIXED_ACTIONS)
    np.testing.assert_array_equal(a[0], b[0])  # same start
    # obs[6:8] are the joint speeds. A heavier arm speeds up more slowly.
    assert np.abs(b[1, 6:8]).sum() < np.abs(a[1, 6:8]).sum()
    plain.close()
    heavy.close()


def test_friction_slows_the_arm(env_cfg):
    plain = PhysicsShiftWrapper(make_env(env_cfg))
    sticky = PhysicsShiftWrapper(make_env(env_cfg), PhysicsShift(friction=10.0))
    small = [np.array([0.02, 0.02], dtype=np.float32)] * 10
    a, b = play(plain, 2, small), play(sticky, 2, small)
    assert np.abs(b[-1, 6:8]).sum() < np.abs(a[-1, 6:8]).sum()
    plain.close()
    sticky.close()


def test_action_noise_is_seeded_and_clipped(env_cfg):
    rec = RecordActions(make_env(env_cfg))
    env = PhysicsShiftWrapper(rec, PhysicsShift(action_noise_std=5.0))
    play(env, 11, FIXED_ACTIONS)
    first = np.array(rec.seen)
    rec.seen.clear()
    play(env, 11, FIXED_ACTIONS)
    again = np.array(rec.seen)
    rec.seen.clear()
    play(env, 12, FIXED_ACTIONS)
    other = np.array(rec.seen)
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)
    assert first.min() >= -1.0 and first.max() <= 1.0
    assert np.any(np.abs(first) == 1.0)  # with std 5 many actions hit the limits
    assert not np.allclose(first, FIXED_ACTIONS[0])
    env.close()


def test_no_noise_passes_action_through(env_cfg):
    rec = RecordActions(make_env(env_cfg))
    env = PhysicsShiftWrapper(rec)
    env.reset(seed=0)
    action = np.array([0.3, -0.7])
    env.step(action)
    assert rec.seen[0].dtype == action.dtype
    np.testing.assert_array_equal(rec.seen[0], action)
    env.close()


def test_reset_reports_physics(env_cfg):
    env = PhysicsShiftWrapper(make_env(env_cfg), PhysicsShift(damping_scale=2.0))
    _, info = env.reset(seed=0)
    assert info["physics"]["damping_scale"] == 2.0
    assert "distance" in info  # the success wrapper underneath still works
    env.close()


def test_domain_randomisation_new_physics_each_episode(env_cfg):
    ranges = RandomisationRanges(mass_scale=(0.7, 2.0), damping_scale=(0.5, 8.0))
    env = DomainRandomisationWrapper(make_env(env_cfg), ranges)
    model = env.unwrapped.model
    arm = body_ids(model, ARM_BODIES)
    shifts, masses = [], []
    for _ in range(5):
        _, info = env.reset()
        shifts.append(PhysicsShift(**info["physics"]))
        masses.append(model.body_mass[arm[0]])
    assert len({s.mass_scale for s in shifts}) == 5
    assert all(ranges.contains(s) for s in shifts)
    assert len(set(masses)) == 5  # the model really changed
    env.close()


def test_domain_randomisation_repeats_with_seed(env_cfg):
    ranges = RandomisationRanges(friction=(0.0, 8.0), action_noise_std=(0.0, 0.1))
    a = DomainRandomisationWrapper(make_env(env_cfg), ranges)
    b = DomainRandomisationWrapper(make_env(env_cfg), ranges)
    _, info_a = a.reset(seed=42)
    _, info_b = b.reset(seed=42)
    assert info_a["physics"] == info_b["physics"]
    np.testing.assert_array_equal(play(a, 42, FIXED_ACTIONS), play(b, 42, FIXED_ACTIONS))
    _, info_c = a.reset(seed=43)
    assert info_c["physics"] != info_a["physics"]
    a.close()
    b.close()


def test_wrapper_needs_reacher():
    env = gym.make("InvertedPendulum-v5")
    with pytest.raises(ValueError, match="does not look like Reacher"):
        PhysicsShiftWrapper(env)
    env.close()


def test_delay_is_stored_as_a_whole_number():
    shift = PhysicsShift(action_delay_steps=2.0)
    assert shift.action_delay_steps == 2 and isinstance(shift.action_delay_steps, int)


def test_shift_from_dict():
    shift = PhysicsShift.from_dict({"damping_scale": 4, "action_delay_steps": 3})
    assert shift.damping_scale == 4.0 and isinstance(shift.damping_scale, float)
    assert shift.action_delay_steps == 3
    with pytest.raises(ValueError, match="Unknown shift keys"):
        PhysicsShift.from_dict({"gravity": 2.0})


def test_delay_ranges_sample_whole_numbers():
    r = RandomisationRanges.from_dict({"action_delay_steps": [0, 3]})
    assert r.action_delay_steps == (0, 3)
    rng = np.random.default_rng(0)
    delays = [r.sample(rng).action_delay_steps for _ in range(200)]
    assert set(delays) == {0, 1, 2, 3}
    assert all(isinstance(d, int) for d in delays)
    assert r.contains(PhysicsShift(action_delay_steps=3))
    assert not r.contains(PhysicsShift(action_delay_steps=4))


def test_switched_off_fields_do_not_change_the_samples():
    """The fields added later are off by default, so older DR configs sample exactly as before."""
    r = RandomisationRanges(
        mass_scale=(0.7, 1.5),
        damping_scale=(0.5, 4.0),
        friction=(0.0, 4.0),
        action_noise_std=(0.0, 0.05),
    )
    rng = np.random.default_rng(5)
    expected = [rng.uniform(0.7, 1.5), rng.uniform(0.5, 4.0), rng.uniform(0.0, 4.0)]
    expected.append(rng.uniform(0.0, 0.05))
    s = r.sample(np.random.default_rng(5))
    got = [s.mass_scale, s.damping_scale, s.friction, s.action_noise_std]
    assert got == expected
    assert s.action_delay_steps == 0 and s.obs_noise_std == 0.0


@pytest.mark.parametrize("delay", [1, 3])
def test_delay_applies_each_action_late(env_cfg, delay):
    rng = np.random.default_rng(0)
    actions = [rng.uniform(-1, 1, size=2).astype(np.float32) for _ in range(12)]
    rec = RecordActions(make_env(env_cfg))
    env = PhysicsShiftWrapper(rec, PhysicsShift(action_delay_steps=delay))
    delayed = play(env, 4, actions)
    zero = np.zeros(2, dtype=np.float32)
    late = [zero] * delay + actions[: len(actions) - delay]
    np.testing.assert_array_equal(np.array(rec.seen), np.array(late))
    plain = make_env(env_cfg)
    np.testing.assert_array_equal(delayed, play(plain, 4, late))
    env.close()
    plain.close()


def test_delay_starts_again_at_each_reset(env_cfg):
    rec = RecordActions(make_env(env_cfg))
    env = PhysicsShiftWrapper(rec, PhysicsShift(action_delay_steps=2))
    play(env, 0, FIXED_ACTIONS[:5])
    rec.seen.clear()
    play(env, 1, FIXED_ACTIONS[:3])
    np.testing.assert_array_equal(rec.seen[0], np.zeros(2))
    np.testing.assert_array_equal(rec.seen[1], np.zeros(2))
    np.testing.assert_array_equal(rec.seen[2], FIXED_ACTIONS[0])
    env.close()


def test_obs_noise_changes_what_the_policy_sees_only(env_cfg):
    std = 0.05
    noisy = PhysicsShiftWrapper(make_env(env_cfg), PhysicsShift(obs_noise_std=std))
    plain = make_env(env_cfg)
    seen = play(noisy, 7, FIXED_ACTIONS)
    true = play(plain, 7, FIXED_ACTIONS)
    diff = seen - true
    assert seen.dtype == true.dtype
    assert 0.6 * std < diff.std() < 1.4 * std
    # The arm itself moves exactly as without noise
    np.testing.assert_array_equal(noisy.unwrapped.data.qpos, plain.unwrapped.data.qpos)
    # Same seed, same noise. Another seed, other noise.
    np.testing.assert_array_equal(play(noisy, 7, FIXED_ACTIONS), seen)
    other = play(noisy, 8, FIXED_ACTIONS) - play(plain, 8, FIXED_ACTIONS)
    assert not np.allclose(other, diff)
    noisy.close()
    plain.close()


def test_final_distance_ignores_obs_noise(env_cfg):
    noisy = PhysicsShiftWrapper(make_env(env_cfg), PhysicsShift(obs_noise_std=0.08))
    plain = make_env(env_cfg)
    for env in (noisy, plain):
        env.reset(seed=3)
    for a in FIXED_ACTIONS:
        *_, info_noisy = noisy.step(a)
        *_, info_plain = plain.step(a)
    assert info_noisy["distance"] == info_plain["distance"]
    noisy.close()
    plain.close()


def test_obs_noise_leaves_action_noise_alone(env_cfg):
    """Each noise has its own random stream, so switching one on does not move the other."""
    rec_a = RecordActions(make_env(env_cfg))
    rec_b = RecordActions(make_env(env_cfg))
    a = PhysicsShiftWrapper(rec_a, PhysicsShift(action_noise_std=0.1))
    b = PhysicsShiftWrapper(rec_b, PhysicsShift(action_noise_std=0.1, obs_noise_std=0.05))
    play(a, 9, FIXED_ACTIONS)
    play(b, 9, FIXED_ACTIONS)
    np.testing.assert_array_equal(np.array(rec_a.seen), np.array(rec_b.seen))
    a.close()
    b.close()


def test_domain_randomisation_can_sample_delay_and_obs_noise(env_cfg):
    ranges = RandomisationRanges(action_delay_steps=(0, 2), obs_noise_std=(0.0, 0.02))
    env = DomainRandomisationWrapper(make_env(env_cfg), ranges)
    seen = set()
    for seed in range(20):
        _, info = env.reset(seed=seed)
        shift = PhysicsShift(**info["physics"])
        assert ranges.contains(shift)
        assert len(env.pending) == shift.action_delay_steps
        seen.add(shift.action_delay_steps)
    assert seen == {0, 1, 2}
    env.close()
