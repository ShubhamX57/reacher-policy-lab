# reacher-policy-lab

[![CI](https://github.com/ShubhamX57/reacher-policy-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/ShubhamX57/reacher-policy-lab/actions/workflows/ci.yml)

I'm using the simulated 2-joint MuJoCo arm `Reacher-v5` from Gymnasium to compare
three ways of getting a policy: reinforcement learning (PPO), behaviour cloning, and
DAgger. Then I check how each one copes when the physics changes.

> Work in progress. So far there's the environment, the success definition, tests and CI.
> Results go in only after I've actually run them.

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

None yet.

## Limitations and failure cases

Will be written once there are real results to talk about.
