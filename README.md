# reacher-policy-lab

[![CI](https://github.com/ShubhamX57/reacher-policy-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/ShubhamX57/reacher-policy-lab/actions/workflows/ci.yml)

I'm using the simulated 2-joint MuJoCo arm `Reacher-v5` from Gymnasium to compare
three ways of getting a policy: reinforcement learning (PPO), behaviour cloning, and
DAgger. Then I check how each one copes when the physics changes.

> Work in progress. Done so far: environment, success definition, shared evaluation and the
> PPO expert. Every number below comes from a run I actually did.

## Task and success definition

- Environment: Gymnasium `Reacher-v5` (MuJoCo). 2 joint torques in [-1, 1], 10-D observation,
  50 steps per episode, a new random target each episode.
- **Success:** the fingertip is less than **2 cm** from the target (x-y distance) at the
  **final step** of the episode. Passing near the target mid-episode does not count.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

On Linux without a GPU, install CPU PyTorch first to avoid large CUDA downloads:
`pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu`

## Run

```bash
pytest                                   # fast tests (slow ones skipped)
ruff check . && ruff format --check .    # lint
python -m rpl.check_env                  # environment sanity check + trivial baselines
```

### PPO expert

```bash
python -m rpl.train_ppo --config configs/ppo.yaml          # all 5 seeds
python -m rpl.train_ppo --config configs/ppo.yaml --seeds 0  # one seed
python -m rpl.summarise_ppo --results-dir results/ppo      # table + learning curves
```

Each seed trains for 2,949,120 environment steps (about 3M), with the learning rate falling
linearly to 0. Trained models go to `runs/` (not in git).
Scores, learning curves and run details go to `results/ppo/`.

## How evaluation works

All policies are scored by `src/rpl/evaluate.py` with the same metrics:

- **success rate**: share of episodes that end with the fingertip under 2 cm from the target
- **final distance**: fingertip to target distance at the last step
- **return**: sum of the environment reward
- **smoothness**: mean squared change between consecutive actions (lower is smoother)

The test episodes use their own seed range (1,000,000 onwards). Learning curves use a
different range (500,000 onwards), so the test episodes are never seen while training or
choosing settings. Spread across training seeds is the sample standard deviation.

## Layout

```
configs/        YAML configs (every run = config + seed)
src/rpl/        package code
tests/          pytest tests (slow ones marked @pytest.mark.slow)
results/        small result files (CSV/JSON) and plots
```

## Results

### PPO expert (5 training seeds, 100 test episodes each)

| Seed | Test success | Final distance (cm) |
| --- | --- | --- |
| 0 | 100% | 0.57 |
| 1 | 93% | 0.90 |
| 2 | 93% | 0.78 |
| 3 | 99% | 0.51 |
| 4 | 98% | 0.55 |
| **Mean ± std** | **96.6% ± 3.4** | **0.66 ± 0.17** |

Std is the sample standard deviation across the 5 seeds. Lowest seed 93%, highest 100%.
Each seed took about 7 minutes on a MacBook CPU (Apple Silicon).

### Baselines on the same 100 test episodes

| Policy | Test success | Final distance (cm) | Return | Smoothness |
| --- | --- | --- | --- | --- |
| Zero torque | 0% | 23.59 | -11.79 | 0 |
| Random actions | 0% | 18.76 | -43.33 | 1.33 |
| PPO seed 3 (expert used in later stages) | 99% | 0.51 | -3.78 | 0.0002 |

Smoothness is the mean squared change between consecutive actions. For uniform random
actions in [-1, 1] the expected value is 4/3, and the measured 1.33 matches that. Seed 3 was
chosen as the expert on validation results only (best final validation distance), not on
the test scores above. Reloading it from disk gives exactly the same test score as at the
end of training.

![PPO learning curves](results/ppo/learning_curves.png)

**How the PPO settings were chosen.** A first pilot run (seed 0, 1M steps, constant learning
rate 0.0003) was still improving when it stopped, and its validation success dropped from
68% to 28% for a while in the middle of training. Its test score was 79%. I switched to 3M
steps with the learning rate falling linearly to 0. That decision was based on the
validation curve. The pilot's test number was printed too, but it wasn't used to pick
anything. All results above are from the new settings.

## Limitations and failure cases

This section grows with each stage. So far:

- Five training seeds is a small sample. The spread (93% to 100%) gives a rough idea of how
  much PPO varies, not a precise one.
- Validation points use 50 episodes, so each point on the learning curve is noisy by several
  percentage points. Seed 1 dropped from 96% to 84% on validation in the last 900k steps,
  even with the decaying learning rate.
- Same config and seed give the same network on the same machine (there is a test for
  this). Training on a different CPU or library build may give slightly different numbers.
- This is a simulated arm with perfect, noise-free observations. Nothing here has been run
  on real hardware.
