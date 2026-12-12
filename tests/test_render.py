import os
import sys
from dataclasses import replace

import gymnasium as gym
import numpy as np
import pytest
from PIL import Image

import rpl.render as render
from rpl.envs import make_env
from rpl.evaluate import run_episode
from rpl.policies import RandomPolicy, ZeroPolicy
from rpl.render import (
    CAPTION_HEIGHT,
    add_caption,
    episode_images,
    load_any_policy,
    record_episode,
    write_gif,
)


class FakeRender(gym.Wrapper):
    """Stands in for MuJoCo's renderer, which needs OpenGL. Each frame is the step count."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self.steps = 0

    def reset(self, **kwargs):
        self.steps = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        self.steps += 1
        return self.env.step(action)

    def render(self):
        return np.full((16, 16, 3), self.steps, dtype=np.uint8)


def test_record_episode_keeps_every_second_frame(env_cfg):
    env = FakeRender(make_env(env_cfg))
    frames, info = record_episode(env, ZeroPolicy(), seed=0, every=2)
    # the start, then steps 2, 4, ..., 50
    assert [int(f[0, 0, 0]) for f in frames] == [0] + list(range(2, 51, 2))
    assert "is_success" in info
    env.close()


def test_record_episode_always_keeps_the_last_frame(env_cfg):
    env = FakeRender(make_env(env_cfg))
    frames, _ = record_episode(env, ZeroPolicy(), seed=0, every=3)
    assert int(frames[-1][0, 0, 0]) == 50
    env.close()


def test_record_episode_plays_like_evaluation(env_cfg):
    env = FakeRender(make_env(env_cfg))
    policy = RandomPolicy(seed=1)
    _, info = record_episode(env, policy, seed=1_000_000)
    result = run_episode(env, RandomPolicy(seed=1), seed=1_000_000)
    assert info["final_distance"] == result.final_distance
    env.close()


def test_record_episode_rejects_bad_every(env_cfg):
    with pytest.raises(ValueError):
        record_episode(make_env(env_cfg), ZeroPolicy(), seed=0, every=0)


def test_caption_adds_a_strip_under_the_frame():
    out = add_caption(np.zeros((40, 30, 3), dtype=np.uint8), "title", "status")
    assert out.size == (30, 40 + CAPTION_HEIGHT)
    pixels = np.asarray(out)
    assert pixels[:40].max() == 0  # the frame itself is untouched
    assert pixels[40:].min() < 255  # some text was drawn on the white strip


def test_episode_images_hold_the_last_frame():
    frames = [np.zeros((8, 8, 3), dtype=np.uint8)] * 4
    info = {"is_success": True, "final_distance": 0.012}
    images, durations = episode_images(frames, info, "t", "episode 1 of 1", frame_ms=40)
    assert len(images) == 4
    assert durations == [40, 40, 40, 1000]


def test_write_gif_round_trip(tmp_path):
    images = [Image.new("RGB", (10, 10), (v, v, v)) for v in (0, 120, 240)]
    path = tmp_path / "sub" / "a.gif"
    write_gif(images, [40, 40, 500], path)
    gif = Image.open(path)
    assert gif.n_frames == 3
    assert gif.info["loop"] == 0
    with pytest.raises(ValueError):
        write_gif(images, [40], path)


def test_load_any_policy():
    assert isinstance(load_any_policy("zero", None, None), ZeroPolicy)
    assert isinstance(load_any_policy("random", None, None), RandomPolicy)
    with pytest.raises(ValueError, match="--model"):
        load_any_policy("mlp", None, None)
    with pytest.raises(ValueError, match="--run-dir"):
        load_any_policy("ppo", None, None)


def test_main_writes_a_gif(tmp_path, monkeypatch, capsys):
    def fake_make_env(cfg, **kwargs):
        assert kwargs["render_mode"] == "rgb_array"
        assert kwargs["default_camera_config"] == render.CAMERA
        return FakeRender(make_env(cfg))

    monkeypatch.setattr(render, "make_env", fake_make_env)
    out = tmp_path / "zero.gif"
    argv = ["render", "--policy", "zero", "--condition", "friction_4", "--episodes", "2"]
    monkeypatch.setattr(sys, "argv", argv + ["--out", str(out)])
    render.main()
    assert Image.open(out).n_frames == 2 * 26
    printed = capsys.readouterr().out
    assert "episode 2: missed" in printed and "wrote" in printed


def test_main_rejects_unknown_condition(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["render", "--policy", "zero", "--condition", "gravity_x2"])
    with pytest.raises(SystemExit):
        render.main()


@pytest.mark.skipif(
    not os.environ.get("MUJOCO_GL"),
    reason="only runs when MUJOCO_GL is set, because real rendering needs OpenGL",
)
@pytest.mark.parametrize("env_id", ["Reacher-v5", "rpl/Reacher3-v0"])
def test_real_render_gives_an_image(env_cfg, env_id):
    env = make_env(replace(env_cfg, env_id=env_id), render_mode="rgb_array", width=64, height=64)
    env.reset(seed=0)
    frame = env.render()
    assert frame.shape == (64, 64, 3) and frame.dtype == np.uint8 and frame.std() > 0
    env.close()
