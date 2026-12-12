"""Record a GIF of a policy playing Reacher, for the README.

    python -m rpl.render --policy ppo --run-dir runs/ppo/seed_3
    python -m rpl.render --policy ppo --run-dir runs/ppo_dr/seed_0 --condition mass_x2
    python -m rpl.render --policy mlp --model runs/dagger/b_100/seed_0/policy.pt

It plays the first few test episodes (the same seeds rpl.evaluate uses) under
one condition from configs/robustness.yaml, and writes one GIF with a caption
under each frame. The last frame of each episode stays up for a second and says
whether the episode was a success.

The arm runs at 50 steps per second. By default every second step is kept and
the GIF plays at 25 frames per second, so it shows real time.

Rendering needs OpenGL. On a Mac it works as it is. On Linux without a screen,
set MUJOCO_GL=osmesa (or egl) before running this.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rpl.envs import action_dim, make_env
from rpl.evaluate import Policy, final_test_seeds
from rpl.randomise import PhysicsShiftWrapper
from rpl.robustness import load_robustness_config

CAPTION_HEIGHT = 38
STEPS_PER_SECOND = 50
# Looking straight down at the arm's base. At this distance the picture is about
# 0.5 m across, a bit more than the arm's reach of 0.21 m on each side.
CAMERA = {"distance": 0.6, "elevation": -90.0, "azimuth": 90.0, "lookat": [0.0, 0.0, 0.0]}
TEXT = (25, 25, 25)
GOOD = (0, 140, 100)
BAD = (200, 70, 30)


def record_episode(
    env: gym.Env, policy: Policy, seed: int, every: int = 2
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Play one episode like rpl.evaluate does and keep every `every`-th frame.

    The first and the last frame are always kept. Returns the frames and the
    info dict of the last step.
    """
    if every < 1:
        raise ValueError("every must be >= 1")
    reset = getattr(policy, "reset", None)
    if callable(reset):
        reset()
    obs, _ = env.reset(seed=seed)
    frames = [np.asarray(env.render())]
    info: dict[str, Any] = {}
    steps = 0
    done = False
    while not done:
        action = np.asarray(policy(obs), dtype=np.float32)
        obs, _, terminated, truncated, info = env.step(action)
        steps += 1
        done = terminated or truncated
        if done or steps % every == 0:
            frames.append(np.asarray(env.render()))
    return frames, info


def add_caption(
    frame: np.ndarray, title: str, status: str, colour: tuple[int, int, int] = TEXT
) -> Image.Image:
    """The frame with a white strip under it: the title, and a status line below."""
    image = Image.fromarray(np.asarray(frame, dtype=np.uint8))
    out = Image.new("RGB", (image.width, image.height + CAPTION_HEIGHT), "white")
    out.paste(image, (0, 0))
    font = ImageFont.load_default(size=13)
    draw = ImageDraw.Draw(out)
    draw.text((6, image.height + 3), title, fill=TEXT, font=font)
    draw.text((6, image.height + 20), status, fill=colour, font=font)
    return out


def write_gif(images: Sequence[Image.Image], durations_ms: Sequence[int], path: Path) -> None:
    if not images or len(images) != len(durations_ms):
        raise ValueError("need one duration per image, and at least one image")
    path.parent.mkdir(parents=True, exist_ok=True)
    first, *rest = images
    first.save(
        path,
        save_all=True,
        append_images=rest,
        duration=list(durations_ms),
        loop=0,
        optimize=True,
    )


def episode_images(
    frames: list[np.ndarray],
    info: dict[str, Any],
    title: str,
    episode: str,
    frame_ms: int,
    hold_ms: int = 1000,
) -> tuple[list[Image.Image], list[int]]:
    """Caption every frame. The last one says how the episode ended and is held longer."""
    images = [add_caption(f, title, episode) for f in frames[:-1]]
    ok = bool(info.get("is_success"))
    dist_cm = float(info.get("final_distance", float("nan"))) * 100
    result = f"{episode}: {'success' if ok else 'missed'}, {dist_cm:.1f} cm off"
    images.append(add_caption(frames[-1], title, result, GOOD if ok else BAD))
    return images, [frame_ms] * (len(frames) - 1) + [hold_ms]


def load_any_policy(
    kind: str, run_dir: str | None, model: str | None, n_actions: int = 2
) -> Policy:
    from rpl.policies import RandomPolicy, ZeroPolicy

    if kind == "ppo":
        from rpl.policies import load_ppo_policy

        if not run_dir:
            raise ValueError("--run-dir is needed for --policy ppo")
        return load_ppo_policy(run_dir)
    if kind == "mlp":
        from rpl.bc import BCPolicy

        if not model:
            raise ValueError("--model is needed for --policy mlp")
        return BCPolicy.load(model)
    if kind == "zero":
        return ZeroPolicy(n_actions)
    if kind == "random":
        return RandomPolicy(seed=0, action_dim=n_actions)
    raise ValueError(f"unknown policy kind {kind!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Record a GIF of a policy.")
    parser.add_argument("--policy", choices=["ppo", "mlp", "zero", "random"], default="ppo")
    parser.add_argument("--run-dir", default="runs/ppo/seed_3", help="PPO run folder")
    parser.add_argument("--model", help="policy.pt from BC or DAgger (for --policy mlp)")
    parser.add_argument("--label", help="name shown in the caption")
    parser.add_argument("--condition", default="default", help="a condition name from the config")
    parser.add_argument("--config", default="configs/robustness.yaml")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--size", type=int, default=240, help="frame width and height in pixels")
    parser.add_argument("--every", type=int, default=2, help="keep every n-th step")
    parser.add_argument("--out", help="GIF path (default results/gifs/<label>_<condition>.gif)")
    args = parser.parse_args()

    env_cfg, cfg = load_robustness_config(args.config)
    conditions = {c.name: c for c in cfg.conditions}
    if args.condition not in conditions:
        parser.error(f"no condition {args.condition!r}. Choose from {sorted(conditions)}")
    policy = load_any_policy(args.policy, args.run_dir, args.model, action_dim(env_cfg))
    label = args.label or args.policy
    default_name = f"{label}_{args.condition}".lower().replace(" ", "_")
    out = Path(args.out or f"results/gifs/{default_name}.gif")

    env = make_env(
        env_cfg,
        render_mode="rgb_array",
        width=args.size,
        height=args.size,
        default_camera_config=CAMERA,
    )
    env = PhysicsShiftWrapper(env, conditions[args.condition].shift)
    frame_ms = round(1000 * args.every / STEPS_PER_SECOND)
    images: list[Image.Image] = []
    durations: list[int] = []
    try:
        for i, seed in enumerate(final_test_seeds(args.episodes)):
            frames, info = record_episode(env, policy, seed, args.every)
            title = f"{label}, {args.condition}"
            episode = f"episode {i + 1} of {args.episodes}"
            ep_images, ep_ms = episode_images(frames, info, title, episode, frame_ms)
            images += ep_images
            durations += ep_ms
            print(f"  episode {i + 1}: {'success' if info['is_success'] else 'missed'}")
    finally:
        env.close()
    write_gif(images, durations, out)
    print(f"wrote {out} ({len(images)} frames, {out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
