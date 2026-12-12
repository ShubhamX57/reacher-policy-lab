# reacher-policy-lab

[![CI](https://github.com/ShubhamX57/reacher-policy-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/ShubhamX57/reacher-policy-lab/actions/workflows/ci.yml)

I'm using the simulated 2-joint MuJoCo arm `Reacher-v5` from Gymnasium to compare
three ways of getting a policy: reinforcement learning (PPO), behaviour cloning, and
DAgger. Then I check how each one copes when the physics changes.

Every number on this page comes from a run I actually did, with 5 training seeds per
method and the same 100 test episodes for every policy. It is all in simulation.

I also built a second arm of my own, with 3 joints, written from scratch in MuJoCo XML,
and ran the same PPO and robustness pipeline on it.

![The PPO expert reaching for three targets](results/gifs/ppo_expert_default.gif)

## Results at a glance

- **PPO expert:** 96.6% ± 3.4 test success, 0.66 cm mean final distance.
- **Behaviour cloning** needs about 50 demo episodes to pass 90% (92.4%). With 10 it gets
  31.8%.
- **DAgger vs BC at the same number of expert labels:** BC is better up to 1,000 labels and
  they are level at 2,500 and 5,000. But under shifted physics at 5,000 labels, DAgger is
  clearly more robust: 51.5% against 42.6% mean success over 12 shifted conditions.
- **Domain randomisation** made PPO much better under extra damping and friction (friction
  12: 53.0% against 27.8%) but cost 12 points on default physics, so overall robustness was
  level (58.6% against 56.9%). Too-wide ranges broke training (42.8% on default physics).
- **Action delay and sensor noise** were added later as two more shifts. Here the imitation
  policies held up better than plain PPO. Under observation noise DAgger averaged 58.5% and
  PPO 43.3%.
- **Giving the DR policy a short memory** (its last 4 observations and actions) did not
  help. It did worse on default physics (73.2% against 84.4%) and under shift (48.0% against
  58.6%), most of all with a heavier arm and with action noise, the shifts it was meant to
  help with.
- **Speed:** a profile showed that SB3's `predict` spent most of each call on setup work.
  Calling the PPO network directly gives exactly the same actions in 23 µs instead of 57 µs
  on my MacBook.

## Task and success definition

- Environment: Gymnasium `Reacher-v5` (MuJoCo). 2 joint torques in [-1, 1], 10-D observation,
  50 steps per episode, a new random target each episode.
- **Success:** the fingertip is less than **2 cm** from the target (x-y distance) at the
  **final step** of the episode. Passing near the target mid-episode does not count.
- A second environment, `rpl/Reacher3-v0`, is a 3-joint arm I wrote myself. It has the
  same 50-step episodes and the same success rule. See
  [A 3-joint arm of my own](#a-3-joint-arm-of-my-own).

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
mypy                                     # type check (settings in pyproject.toml)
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

### Behaviour cloning

```bash
python -m rpl.collect_demos --config configs/bc.yaml   # 1000 + 50 expert episodes into data/
python -m rpl.bc --config configs/bc.yaml              # 4 demo counts x 5 seeds
python -m rpl.summarise_bc --results-dir results/bc    # table + plot
```

BC is written from scratch in `src/rpl/bc.py`: an MLP (2 hidden layers of 128, tanh output)
trained with squared error on the expert's actions. Each seed picks its own random subset
of the 1000 recorded demo episodes. Every run gets the same 20,000 gradient steps, so
larger datasets don't also get more compute. Input scaling is fitted on the chosen demos
only.

### DAgger

```bash
python -m rpl.dagger --config configs/dagger.yaml               # 5 budgets x 5 seeds
python -m rpl.dagger --config configs/dagger_no_mixing.yaml     # ablation: no expert mixing
python -m rpl.summarise_dagger                                  # compare with BC
python -m rpl.summarise_dagger --dagger-results results/dagger_no_mixing
```

DAgger is written from scratch in `src/rpl/dagger.py` and reuses the BC network and
training code. Round 0 trains BC on a fifth of the label budget. In each of the next 4
rounds the current policy plays a fifth of the budget in episodes, the expert labels
every state it visits, and the policy is retrained from scratch on all labels so far.
As in the original paper, the policy that plays in round r is a mix: the expert acts
with probability 0.5^r and the learner otherwise. This setting was not tuned.

**Fair comparison with BC.** A DAgger budget of B episodes means B x 50 expert labels,
the same as BC with B demo episodes. Both use the same network, gradient steps, expert
and test episodes. Two real differences: DAgger trains 5 times per run, and it needs to
run the learner in the environment and query the expert while it does, which BC does not.

### Robustness and domain randomisation

```bash
python -m rpl.train_ppo --config configs/ppo_dr.yaml        # PPO + DR, 5 seeds
python -m rpl.train_ppo --config configs/ppo_dr_wide.yaml   # optional ablation, wider ranges
python -m rpl.train_ppo --config configs/ppo_dr_history.yaml   # PPO + DR with a short memory
python -m rpl.robustness --config configs/robustness.yaml   # every policy, every condition
python -m rpl.summarise_robustness --dr-config configs/ppo_dr.yaml
```

After adding a condition to `configs/robustness.yaml`, run `rpl.robustness` again for every
policy. The conditions that were already there come out exactly the same, because the
policies, the seeds and the noise streams have not changed. `rpl.summarise_robustness`
stops with a message if some results are older than the config.

`src/rpl/randomise.py` changes the simulator's physics without touching Gymnasium's code.
It edits the MuJoCo model in place and always starts from the default values, so shifts
never stack up. Delay and noise are done in the wrapper around the env. Six kinds of shift
are tested, each at a mild, medium and strong level:

| Shift | What changes | Mild | Medium | Strong |
|---|---|---|---|---|
| Heavier arm | mass and inertia of both links and the fingertip, and the joint armature | x1.5 | x2 | x3 |
| More damping | viscous damping of both joints (default 1.0) | x4 | x8 | x16 |
| Joint friction | dry friction (MuJoCo `frictionloss`, default 0) | 4 | 8 | 12 |
| Action noise | Gaussian noise added to every action, then clipped to [-1, 1] | 0.05 | 0.1 | 0.2 |
| Action delay | each action reaches the arm this many steps late (1 step = 20 ms) | 2 | 3 | 5 |
| Observation noise | Gaussian noise on every entry of the observation the policy sees | 0.03 | 0.05 | 0.08 |

Why the armature is in "heavier arm": in Reacher's model the joint armature (the motor's
own rotor inertia) is 1.0, while the links' inertia is around 0.00004. Scaling only the
link masses would change almost nothing. There is a check condition that does exactly
that, 10 times heavier links with the armature left alone, and it is not counted in the
score.

The levels were picked before any of the compared policies were tested, using a practice
PPO policy and validation seeds. The aim was that mild hurts a little and strong hurts a
lot. Every policy then plays the same 100 test episodes under every condition. Both kinds
of noise are seeded from the episode seed, so all policies meet the same noise.

The robustness score uses the first four shifts only (12 conditions). Action delay and
observation noise were added later and are reported on their own, so the score stays
comparable with the first results. They test two things a real controller meets that the
first four do not: a slow loop between deciding and acting, and noisy sensing. With a
delay, the first actions of an episode are zero until the real ones arrive. Observation
noise uses one std for every entry. Positions are in metres, so 0.03 already means 3 cm
of noise on the fingertip to target vector, more than the 2 cm success radius. Success is
still judged on the true positions. Neither shift is in the DR training ranges.

**Domain randomisation (DR).** PPO + DR uses exactly the PPO settings, but each training
episode gets new physics drawn uniformly from these ranges: mass x0.7 to x1.5, damping
x0.5 to x4, friction 0 to 4, action noise 0 to 0.05. The policy is not told which physics
it got. The ranges cover the mild level only, so medium and strong show what happens beyond
the training ranges. Validation and test episodes during training use the default physics,
so its learning curve and test score mean the same as for plain PPO.

I first tried wider ranges that also covered the medium level (`configs/ppo_dr_wide.yaml`).
On a practice run, judged on validation seeds, training was much slower and the policy did
badly even with default physics, so I narrowed the ranges before the real runs. The wide
config is kept as an ablation, and the full 5-seed run in the results confirms the problem.

**DR with a short memory.** The DR policy only sees the current observation, so it cannot
tell a heavy arm from a light one. It has to find one way of moving that is good enough for
all of them. `configs/ppo_dr_history.yaml` is the same DR run, except that the policy gets
its last 4 observations and the 4 actions it took (`obs_history: 4`, 80 ms). From that it
could in principle notice how the arm is responding and adjust. In the first results plain
DR did no better than PPO with a heavier arm or action noise, so those are the shifts to
watch. The memory is built by `src/rpl/history.py`, the same code in the training env and
inside `PPOPolicy` at test time, and a test checks that both give exactly the same input.

**BC and DAgger under shift.** The robustness test also covers BC with 100 demos and DAgger
with a budget of 100 episodes (5,000 expert labels each). At that budget both came close to
the expert on default physics (96.8% and 97.4%, expert 99%), so any difference under shift
is not just a difference in skill.
Both were trained only on default physics. The question is whether DAgger, which has seen
the learner's own mistakes and the expert's corrections, holds up better than BC.

### Benchmark

```bash
python -m rpl.benchmark              # speed of the simulator, the policies and evaluation
python -m rpl.benchmark --profile    # also writes a cProfile report of one PPO evaluation
```

This times three things and writes them to `results/benchmark/benchmark.json`:

- env steps per second with random actions, for the plain env, the shift wrapper with
  action noise on, and the domain randomisation wrapper. This shows what the wrappers cost.
- microseconds for one action from the zero policy, the PPO expert (`runs/ppo/seed_3`) and
  an MLP from BC (`runs/bc/n_100/seed_0`). Reacher runs at 50 Hz, so a controller has 20 ms
  per step.
- seconds to play the 100 test episodes with each policy.

PPO is timed twice. A profile of the first version showed that SB3's `model.predict` spent
most of each call on setup work, such as putting every layer into eval mode again, rather
than on the network itself. `PPOPolicy` now calls the actor network directly and clips the
result the same way. The actions are exactly the same (a test checks this), so no earlier
result changes. The `ppo_via_predict` row is the old way, kept for comparison.

Each number is the median of 3 repeats, with torch on one thread as in training. The
numbers depend on the machine, so the file also records the platform and library versions.
`profile.txt` is left out of git, because it is full of file paths from your own machine.

### GIF of a policy

```bash
python -m rpl.render --run-dir runs/ppo/seed_3 --label "PPO expert"
python -m rpl.render --run-dir runs/ppo/seed_3 --label "PPO expert" --condition friction_12
python -m rpl.render --policy mlp --model runs/dagger/b_100/seed_0/policy.pt --label DAgger
```

This plays the first 3 test episodes under one condition from `configs/robustness.yaml`
and writes a GIF to `results/gifs/`. The caption under each frame names the policy and
the condition, and the last frame of each episode says whether it was a success. It shows
real time (every second step at 25 frames per second). On Linux without a screen, set
`MUJOCO_GL=osmesa` or `MUJOCO_GL=egl` first.

### A 3-joint arm of my own

```bash
python -m rpl.check_env --config configs/env_reacher3.yaml
python -m rpl.train_ppo --config configs/ppo_reacher3.yaml
python -m rpl.summarise_ppo --results-dir results/ppo_reacher3
python -m rpl.robustness --config configs/robustness_reacher3.yaml
python -m rpl.summarise_robustness --config configs/robustness_reacher3.yaml
python -m rpl.render --config configs/robustness_reacher3.yaml --run-dir runs/ppo_reacher3/seed_0 --label "PPO 3-joint arm" --out results/gifs/ppo_reacher3_default.gif
```

`Reacher-v5` comes with Gymnasium, so I also wanted an environment I had built myself.
`rpl/Reacher3-v0` is a planar arm with 3 joints, written from scratch in MuJoCo XML
(`src/rpl/assets/reacher3.xml`), with a Gymnasium env class around it
(`src/rpl/reacher3.py`). Importing `rpl.envs` registers it, so `gymnasium.make` and every
script here can use it through the `env_id` in a config. The task is the same as before:
get the fingertip within 2 cm of a random target by the last of 50 steps. What is
different:

- Three joints for a target on a flat table, so the arm is redundant. Most targets can be
  reached in many different poses, and the policy has to settle on one.
- The links are 8, 7 and 6 cm, so with the fingertip the arm reaches 22 cm, about as far
  as the 2-joint arm. The motors get weaker towards the tip (gear 200, 150 and 100), like
  an arm whose shoulder carries more load than its wrist.
- Targets are spread evenly over a ring from 5 to 20 cm around the base. The inner limit
  keeps them out of the base, where the arm would have to fold up on itself.
- 3 torques in [-1, 1] and 13 observations: cos and sin of each joint angle, the target's
  position, the joint velocities, and fingertip minus target.
- The reward has the same form as in `Reacher-v5`: minus the distance to the target, minus
  the sum of squared torques.

Joint armature and damping are 1, as in `Reacher-v5`, and the bodies and joints are named
the same way (`body0`, `joint0`, and so on, then `fingertip`). So the shift wrappers in
`rpl.randomise` work on both arms without changes, and a shift such as "damping x8" scales
the same values on both. The robustness config takes its conditions straight from
`configs/robustness.yaml`, so both arms face exactly the same 20 conditions.

PPO uses the same settings as on `Reacher-v5`, except that it trains for twice as long
(5,898,240 steps, about 6M). In two practice runs with the 3M steps used for `Reacher-v5`,
validation success ended at 84% and 72%. With 6M steps the same two seeds both ended at
94%, so I doubled the budget. I made this choice on validation seeds only.

`tests/test_reacher3.py` runs Gymnasium's own env checker on it, and checks that the
straight arm really reaches 22 cm, that targets cover the whole ring, that the observation
is laid out as described above, that the shifts change the arm and leave the target
alone, and that a tiny PPO run trains end to end.

## How evaluation works

All policies are scored by `src/rpl/evaluate.py` with the same metrics:

- **success rate**: share of episodes that end with the fingertip under 2 cm from the target
- **final distance**: fingertip to target distance at the last step
- **return**: sum of the environment reward
- **smoothness**: mean squared change between consecutive actions (lower is smoother)
- **expert gap** (imitation only): mean of ||a - a\*||^2 over the states the policy visits
  itself, where a\* is what the expert would have done there. The expert is only asked,
  it never acts. Comparing this with the error on the expert's own states shows
  distribution shift.
- **robustness score**: mean success rate over the 12 shifted conditions of the first four
  shifts (4 shifts x 3 levels). I also report the share of default-physics success that is kept, and the
  worst condition. The score is the plain mean and not that share, because a policy that
  is bad everywhere would keep a large share of very little.

The test episodes use their own seed range (1,000,000 onwards). Learning curves use a
different range (500,000 onwards), so the test episodes are never seen while training or
choosing settings. Expert demos use seeds 10,000 to 10,999 (training) and 20,000 to 20,049
(held out). Spread across training seeds is the sample standard deviation.

## Layout

```
configs/        YAML configs (every run = config + seed)
src/rpl/        package code
src/rpl/assets/ MuJoCo XML for the 3-joint arm
tests/          pytest tests (slow ones marked @pytest.mark.slow)
results/        small result files (CSV/JSON), plots and GIFs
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

### Behaviour cloning (5 seeds per demo count, 100 test episodes each)

| Demo episodes | Expert labels | Test success | Final distance (cm) | Error on expert's states | Error on BC's own states | Ratio |
| --- | --- | --- | --- | --- | --- | --- |
| 5 | 250 | 11.4% ± 2.7 | 10.83 ± 0.94 | 7.23e-3 | 1.51e-2 | 2.1x |
| 10 | 500 | 31.8% ± 4.9 | 6.34 ± 1.49 | 3.35e-3 | 7.15e-3 | 2.1x |
| 20 | 1,000 | 67.2% ± 5.6 | 2.03 ± 0.38 | 6.72e-4 | 1.79e-3 | 2.7x |
| 50 | 2,500 | 92.4% ± 2.2 | 0.95 ± 0.10 | 2.11e-4 | 3.72e-4 | 1.8x |
| 100 | 5,000 | 96.8% ± 1.8 | 0.67 ± 0.04 | 6.09e-5 | 1.13e-4 | 1.9x |
| 200 | 10,000 | 98.4% ± 0.5 | 0.56 ± 0.05 | 1.55e-5 | 2.55e-5 | 1.6x |
| 1000 | 50,000 | 99.0% ± 0.0 | 0.53 ± 0.02 | 7.14e-6 | 8.51e-6 | 1.2x |
| PPO expert | | 99% | 0.51 | | | |

Errors are the mean of ||a - a\*||^2, averaged over the 5 seeds. "Expert's states" are
50 held-out demo episodes. "BC's own states" are the states BC reached itself in the test
episodes, labelled by asking the expert. The demos came from the seed 3 expert, which
scored 97.6% on the 1000 training demo episodes and 100% on the 50 held-out ones.

![BC against number of demos](results/bc/bc_vs_demos.png)

**What this shows.** On this task BC needs surprisingly little data. With 50 demo
episodes it already gets 92% success, and with 200 or more it matches the expert. The
weak point is the small-data end: with 10 demos it only reaches 32%, ends 6.3 cm from the
target on average, and the seeds range from 24% to 37%.

Distribution shift is there, but it is small. With 5 to 100 demos, BC's error on the
states it visits itself is about 1.8 to 2.7 times its error on the expert's states (up to
3.5x for single seeds). That gap shrinks to 1.2x with 1000 demos, because the demos then cover almost
every state BC is likely to reach. Two likely reasons the effect is mild here: episodes
are only 50 steps, so errors have little time to build up, and the expert is
deterministic and smooth, which makes it easy to fit.

### DAgger vs BC at equal expert-label budgets (5 seeds each, 100 test episodes)

| Expert labels | BC success | DAgger success | DAgger minus BC | BC error on own states | DAgger error on own states |
| --- | --- | --- | --- | --- | --- |
| 250 | 11.4% ± 2.7 | 1.4% ± 0.9 | -10.0 | 1.51e-2 | 2.96e-2 |
| 500 | 31.8% ± 4.9 | 13.8% ± 11.0 | -18.0 | 7.15e-3 | 9.60e-3 |
| 1,000 | 67.2% ± 5.6 | 52.8% ± 6.1 | -14.4 | 1.79e-3 | 2.67e-3 |
| 2,500 | 92.4% ± 2.2 | 88.4% ± 6.9 | -4.0 | 3.72e-4 | 2.69e-4 |
| 5,000 | 96.8% ± 1.8 | 97.4% ± 0.5 | +0.6 | 1.13e-4 | 6.83e-5 |

Without the expert mixing (ablation, same seeds): 3.8% ± 2.9 at 500 labels and
86.4% ± 5.5 at 2,500 labels.

![DAgger vs BC](results/dagger/dagger_vs_bc.png)

**What this shows.** On this task DAgger did not beat BC at the same number of expert
labels. Up to 1,000 labels BC is clearly better: the gaps of 10 to 18 points are 3 to 8
times their standard errors. At 2,500 and 5,000 labels the two are level within noise.

What DAgger does do, once its policy is reasonable, is the thing it is designed for: at
2,500 and 5,000 labels its error on the states it visits itself is 28% and 40% lower than
BC's. At 5,000 labels its seeds were also closer together (97 to 98%, against 94 to 98%
for BC), though at 2,500 labels it was the other way round. At small budgets it does
worse on both counts.

A cleaner way to see distribution shift is to divide each policy's error on its own states
by its error on the 50 held-out expert demos. A ratio of 1 means the policy is as accurate
on the states it actually visits as on the expert's states.

| Expert labels | 250 | 500 | 1,000 | 2,500 | 5,000 |
| --- | --- | --- | --- | --- | --- |
| BC, own states / expert states | 2.09x | 2.13x | 2.66x | 1.76x | 1.86x |
| DAgger, own states / expert states | 1.19x | 1.56x | 1.95x | 1.20x | 0.92x |

DAgger's ratio is lower at every budget, even where its success rate is lower. So DAgger
does close the gap between the expert's states and its own, which is what it is built to
do. At small budgets that is not enough, because its error is higher than BC's on both
kinds of state to begin with.

Why I think DAgger loses at small budgets here:

1. DAgger spends only a fifth of its budget on clean expert episodes. With 250 to 1,000
   labels its first policy is trained on 1 to 4 episodes and is poor. Its rollouts rarely
   reach the target (0% in every round at 250 labels), so most of the expert labels it
   collects describe an arm swinging far from the target. Success only depends on
   ending close to it, so those labels help little.
2. BC's distribution shift on this task is mild (about 2x, see above), so there is not
   much for DAgger to fix. Episodes are 50 steps and the expert is smooth.
3. The expert mixing matters a lot when the learner is weak. Without it DAgger got 3.8%
   at 500 labels instead of 13.8%.

DAgger also costs more: 5 trainings per run (about 25 s against 5 s for BC on my laptop),
and it needs the expert available to answer questions while the learner runs.

### Robustness under shifted physics (5 seeds per policy, 100 test episodes per condition)

Every policy played the same 100 test episodes under every condition. The default-physics
numbers match the earlier sections exactly, as they should. After the delay and noise
conditions were added I ran every policy again, and all 70 numbers in the table below came
out exactly the same.

PPO + DR on default physics: 84.4% ± 4.3 test success (seeds: 88, 81, 79, 85, 89%) and
1.19 cm mean final distance, against 96.6% ± 3.4 and 0.66 cm for plain PPO. PPO + wide DR
reached only 42.8% ± 12.3 (seeds: 59, 32, 29, 46, 48%). Each DR seed took about 8 minutes
to train, against 7 for plain PPO.

| Policy | Default physics | Robustness score | Mild levels | Medium and strong levels | Worst condition |
| --- | --- | --- | --- | --- | --- |
| PPO | 96.6% ± 3.4 | 56.9% ± 5.7 | 89.6% ± 6.7 | 40.5% ± 5.8 | 13.0% |
| PPO + DR | 84.4% ± 4.3 | 58.6% ± 4.5 | 83.8% ± 4.3 | 46.1% ± 5.2 | 14.8% |
| PPO + wide DR | 42.8% ± 12.3 | 31.1% ± 5.6 | 48.7% ± 7.9 | 22.3% ± 4.7 | 4.0% |
| PPO + DR + history | 73.2% ± 4.3 | 48.0% ± 3.2 | 72.6% ± 5.2 | 35.8% ± 2.5 | 9.6% |
| BC, 100 demos | 96.8% ± 1.8 | 42.6% ± 2.0 | 79.3% ± 2.9 | 24.2% ± 1.9 | 2.4% |
| DAgger, 100 episodes | 97.4% ± 0.5 | 51.5% ± 1.2 | 87.0% ± 3.4 | 33.8% ± 1.0 | 7.0% |

The mild levels are the ones inside the PPO + DR training ranges. "Worst condition" is the
mean over seeds of each seed's lowest success rate. PPO + DR + history has its own section
below.

Success rate (%) in each condition, mean ± std over 5 seeds:

| Shift | PPO | PPO + DR | PPO + wide DR | BC | DAgger |
| --- | --- | --- | --- | --- | --- |
| none (default physics) | 96.6 ± 3.4 | 84.4 ± 4.3 | 42.8 ± 12.3 | 96.8 ± 1.8 | 97.4 ± 0.5 |
| heavier arm x1.5 (mild) | 82.6 ± 9.5 | 70.4 ± 8.3 | 34.0 ± 8.9 | 84.0 ± 1.4 | 84.8 ± 2.5 |
| heavier arm x2 (medium) | 53.6 ± 10.5 | 47.6 ± 8.8 | 22.8 ± 9.5 | 61.4 ± 2.1 | 64.6 ± 0.9 |
| heavier arm x3 (strong) | 18.4 ± 3.3 | 17.0 ± 6.0 | 4.4 ± 1.9 | 15.2 ± 2.9 | 18.6 ± 2.3 |
| damping x4 (mild) | 92.8 ± 3.7 | 95.2 ± 2.8 | 68.6 ± 7.7 | 73.8 ± 4.9 | 84.6 ± 3.6 |
| damping x8 (medium) | 61.6 ± 10.8 | 76.2 ± 3.6 | 44.8 ± 5.8 | 28.0 ± 8.2 | 47.8 ± 0.8 |
| damping x16 (strong) | 14.0 ± 4.1 | 25.0 ± 5.0 | 17.6 ± 3.0 | 5.0 ± 1.4 | 7.4 ± 2.5 |
| friction 4 (mild) | 94.4 ± 5.9 | 91.6 ± 5.1 | 56.0 ± 10.2 | 85.2 ± 0.4 | 91.4 ± 5.9 |
| friction 8 (medium) | 69.4 ± 7.2 | 78.4 ± 8.4 | 36.0 ± 11.2 | 34.0 ± 7.3 | 53.4 ± 4.6 |
| friction 12 (strong) | 27.8 ± 12.2 | 53.0 ± 9.2 | 20.6 ± 9.6 | 2.8 ± 3.0 | 12.6 ± 3.9 |
| action noise 0.05 (mild) | 88.8 ± 9.1 | 77.8 ± 6.3 | 36.2 ± 9.0 | 74.0 ± 6.4 | 87.0 ± 2.5 |
| action noise 0.1 (medium) | 61.2 ± 8.5 | 54.6 ± 7.8 | 24.6 ± 4.8 | 36.0 ± 2.2 | 48.6 ± 4.4 |
| action noise 0.2 (strong) | 18.0 ± 5.3 | 16.8 ± 4.4 | 8.0 ± 2.2 | 11.6 ± 1.8 | 17.2 ± 1.5 |
| links only x10 (check, not scored) | 96.6 ± 3.4 | 84.4 ± 4.3 | 43.0 ± 12.7 | 96.8 ± 1.8 | 97.4 ± 0.5 |

![PPO with and without DR](results/robustness/robustness_dr.png)

![BC and DAgger under shifted physics](results/robustness/robustness_imitation.png)

**Domain randomisation traded one thing for another.** PPO + DR's robustness score (58.6%)
is level with plain PPO's (56.9%) within noise.

- **Where DR helped:** more damping and more friction, mostly beyond the ranges it was
  trained on. With friction 12 (three times the most it saw in training) success went from
  27.8% to 53.0%. With damping x8 and x16 it was 15 and 11 points better. These gaps are
  about 3 to 4 times their standard errors.
- **What DR cost:** 12 points on default physics, the condition that matters most if the
  simulator is right.
- **Where DR made no difference:** a heavier arm and action noise. DR was worse at the mild
  levels of both, even though they were inside its training ranges, but it lost about the
  same amount as plain PPO did. Both drop 14 points from default to a 1.5 times heavier
  arm. So DR did not make the policy less sensitive to these shifts. It only started lower.

My guess at why, which I have not tested: damping and friction both resist motion, so a
policy that has met them in training learns to push harder, and that carries over to bigger
values. A heavier arm needs a different correction (more torque early, braking earlier),
and noise cannot be predicted from a single observation, so randomising them gives the
policy nothing it can use.

**Too much randomisation broke training.** With the wide ranges PPO reached only 42.8% on
default physics, with a big spread between seeds (29% to 59%), and a robustness score of
31.1%, about half of plain PPO's. It beat plain PPO in just one condition, damping x16
(17.6% against 14.0%, within noise). Its validation curves stayed low and noisy for the
whole run, so this is a training failure, not a policy that is robust but slow. I did not
dig into the cause. Two likely factors are that many sampled episodes are much harder (for
example friction 8, damping x8 and noise 0.1 all at once), which makes the learning signal
noisier, and that the policy cannot tell which physics it is in.

**DAgger is clearly more robust than BC at the same budget.** At 5,000 expert labels the two
are level on default physics (97.4% and 96.8%). Under shift, DAgger scores 51.5% ± 1.2
against 42.6% ± 2.0 for BC, about 8 standard errors apart, and its mean success is higher in
all 12 shifted conditions. The gaps are largest at the medium levels of damping, friction
and noise (13 to 20 points) and small for a heavier arm (1 to 3 points).

This fits the Stage 4 finding that DAgger's error on its own states is much closer to its
error on the expert's states. Shifted physics pushes the arm off the path the expert would
take. DAgger was trained on states off that path, each labelled with the expert's
correction, and BC was not. This was the hypothesis I set out to test, and it held. It is
the main result in DAgger's favour in this project: on default physics it does not beat BC,
but it holds up better when the physics changes.

**The copies are less robust than the expert they copy.** The expert (PPO seed 3, a single
run) scores 61.2% under shift, with 99% on default physics. BC and DAgger match it on
default physics but score 42.6% and 51.5% under shift. Matching an expert on the training
conditions does not mean matching its robustness.

**The "share kept" view is misleading.** It would rank PPO + wide DR highest (75% of its
default success kept, against 59% for plain PPO), simply because it starts so low. That is
why the robustness score is the plain mean over shifted conditions.

**The armature check works.** Links 10 times heavier, with the armature left alone, give
the default-physics result for every policy, to within one episode out of 500.

![The PPO expert with friction 12, stopping short of the target](results/gifs/ppo_expert_friction_12.gif)

### Action delay and observation noise (added later, not in the robustness score)

Same 100 test episodes, same seeds. Success rate (%), mean ± std over 5 seeds:

| Shift | PPO | PPO + DR | PPO + wide DR | BC | DAgger |
| --- | --- | --- | --- | --- | --- |
| none | 96.6 ± 3.4 | 84.4 ± 4.3 | 42.8 ± 12.3 | 96.8 ± 1.8 | 97.4 ± 0.5 |
| delay 2 steps, 40 ms (mild) | 79.8 ± 15.5 | 66.8 ± 7.9 | 32.0 ± 14.4 | 79.8 ± 6.4 | 90.2 ± 2.8 |
| delay 3 steps, 60 ms (medium) | 49.2 ± 20.6 | 43.6 ± 10.3 | 22.6 ± 9.2 | 42.0 ± 6.4 | 62.2 ± 5.0 |
| delay 5 steps, 100 ms (strong) | 7.2 ± 7.8 | 11.8 ± 4.7 | 4.8 ± 3.3 | 7.0 ± 3.7 | 10.0 ± 1.2 |
| observation noise 0.03 (mild) | 78.8 ± 6.2 | 73.4 ± 8.1 | 37.4 ± 6.7 | 86.0 ± 3.4 | 90.0 ± 2.0 |
| observation noise 0.05 (medium) | 40.8 ± 4.3 | 49.0 ± 9.2 | 25.4 ± 4.8 | 50.8 ± 10.1 | 59.8 ± 10.6 |
| observation noise 0.08 (strong) | 10.2 ± 3.4 | 18.4 ± 8.5 | 9.8 ± 1.8 | 22.4 ± 6.8 | 25.6 ± 6.9 |
| **mean over delay levels** | 45.4 ± 13.5 | 40.7 ± 4.0 | 19.8 ± 8.6 | 42.9 ± 4.3 | 54.1 ± 2.4 |
| **mean over noise levels** | 43.3 ± 3.3 | 46.9 ± 6.3 | 24.2 ± 3.1 | 53.1 ± 6.5 | 58.5 ± 5.3 |

![PPO with and without DR, under delay and observation noise](results/robustness/robustness_dr_new_shifts.png)

![BC and DAgger under delay and observation noise](results/robustness/robustness_imitation_new_shifts.png)

**Here the imitation policies did better than plain PPO.** With the first four shifts, BC
and DAgger were less robust than PPO. With these two it went the other way:

- **Observation noise:** DAgger averaged 58.5% and BC 53.1%, against 43.3% for PPO. Both
  gaps are clear (about 5 and 3 standard errors). DAgger and BC are close to each other.
- **Delay:** DAgger averaged 54.1% against 42.9% for BC, a clear gap (about 5 standard
  errors). It was also higher than PPO on average (45.4%), but PPO's seeds varied so much
  under delay (delay 3: 49.2% ± 20.6) that this is not a clear difference.

I have not tested why. One guess is that the BC and DAgger networks, which were trained to
copy the expert's actions with a squared-error loss, react more gently to small changes in
their input than the PPO network does. Then noise in the observation would move their
actions less. DAgger's lead over BC under delay fits the same story as before: a delayed
arm drifts off the expert's path, and DAgger was trained on states off that path.

**DR did not help with delay or noise.** Neither was in its training ranges, and PPO + DR
was level with plain PPO on both (40.7% against 45.4% for delay, 46.9% against 43.3% for
observation noise, both within noise). Wide DR was bad here too.

### PPO + DR with a short memory (5 seeds)

Same DR training as PPO + DR, but the policy sees its last 4 observations and the 4 actions
it took. Test success on default physics was 73.2% ± 4.3 (seeds: 76, 79, 68, 71, 72%) and
the mean final distance 1.60 cm, against 84.4% and 1.19 cm without the memory. Each seed
took about 8 minutes, the same as plain DR.

| Shift family (mean over 3 levels) | PPO | PPO + DR | PPO + DR + history |
| --- | --- | --- | --- |
| none (default physics) | 96.6 ± 3.4 | 84.4 ± 4.3 | 73.2 ± 4.3 |
| heavier arm | 51.5 ± 7.2 | 45.0 ± 5.7 | 29.1 ± 2.6 |
| more damping | 56.1 ± 5.4 | 65.5 ± 3.1 | 56.5 ± 5.2 |
| joint friction | 63.9 ± 6.0 | 74.3 ± 5.8 | 70.0 ± 5.5 |
| action noise | 56.0 ± 7.4 | 49.7 ± 5.9 | 36.6 ± 1.8 |
| action delay | 45.4 ± 13.5 | 40.7 ± 4.0 | 28.7 ± 7.0 |
| observation noise | 43.3 ± 3.3 | 46.9 ± 6.3 | 42.0 ± 2.1 |
| **robustness score (first four shifts)** | 56.9 ± 5.7 | 58.6 ± 4.5 | 48.0 ± 3.2 |

![PPO + DR with and without a memory](results/robustness/robustness_history.png)

![PPO + DR with and without a memory, under delay and observation noise](results/robustness/robustness_history_new_shifts.png)

**The memory did not help, and my hypothesis did not hold.** I expected it to help most with
a heavier arm and with action noise. Those were exactly where it did worst compared with
plain DR: 29.1% against 45.0% for a heavier arm and 36.6% against 49.7% for action noise,
both clear gaps (about 6 and 5 standard errors). It was also worse under delay and with more
damping. With friction and observation noise it was close to plain DR. Its only better
result was the strongest observation noise (25.0% against 18.4%).

Part of this is that it simply learned less in the same 3M steps. Its last validation
points (80, 78, 58, 82 and 64%) were lower than plain DR's, and most seeds were still rising
at the end (seed 0 went from 62% to 80% over the last 400k steps). But it also lost a slightly bigger share of
its own default success under shift (66% kept, against 69%), so lower skill is not the
whole story. My guess, which I have not tested: with 48 inputs instead of 10 the network can
pick up on how the arm usually responds in training, and a heavier arm or noisy actions
make that response look unlike anything it has seen. I tried one history length (4) and
did not tune it, so this says little about memory in general. It does show that adding
more input is not a free win.

### Benchmark (MacBook, Apple Silicon, Python 3.12, one torch thread)

| What | Env steps per second |
| --- | --- |
| plain env | 30,630 |
| with the shift wrapper and action noise on | 28,253 (8% slower) |
| with the domain randomisation wrapper | 25,139 (18% slower) |

| Policy | One action (µs) | 100 test episodes (s) |
| --- | --- | --- |
| zero (just the simulator) | 0.2 | 0.10 |
| PPO, calling the network directly | 22.7 | 0.25 |
| PPO, through SB3's `predict` | 57.3 | 0.44 |
| MLP from BC | 18.9 | 0.22 |

Calling the PPO network directly is 2.5 times faster per action and makes a full test
evaluation 1.8 times faster, with exactly the same actions. Either way, one action takes
well under 0.1 ms, against the 20 ms a 50 Hz controller has per step. The full robustness
test (20 conditions, 2,000 episodes) took about 5 seconds per policy seed.

## Limitations and failure cases

This section grows with each stage. So far:

- Five training seeds is a small sample. The spread (93% to 100%) gives a rough idea of how
  much PPO varies, not a precise one.
- Validation points use 50 episodes, so each point on the learning curve is noisy by several
  percentage points. Seed 1 dropped from 96% to 84% on validation in the last 900k steps,
  even with the decaying learning rate.
- Same config and seed give the same network on the same machine (there is a test for
  this). Training on a different CPU or library build may give slightly different numbers.
- BC with 10 demo episodes is the clearest failure so far: 32% success and large spread
  between seeds. Compounding error is real but mild on this short, easy task, so this
  project is not a strong demonstration of BC breaking down. It shows where it starts to.
- DAgger's result depends on design choices I did not tune: 5 rounds, an equal split of
  the budget across rounds, and mixing with probability 0.5^r. A different split, for
  example more expert demos in round 0, might change the small-budget result. I did not
  try other settings after seeing the test scores, to avoid tuning on the test set.
- With 5 seeds, differences of a few points (DAgger vs BC at 2,500 and 5,000 labels) are
  not meaningful.
- The shift levels and the DR ranges were chosen with practice runs on validation seeds.
  Other levels or ranges would give other numbers, and the DR ranges were narrowed once
  after a practice run, which is a small amount of tuning.
- The robustness test changes one thing at a time. Real differences between a simulator
  and a real arm come all at once, and include things not modelled here, such as backlash.
  Delay and sensor noise are modelled only in a simple way: a fixed delay, and the same
  Gaussian noise on every observation entry.
- PPO + DR used the same 3M steps as plain PPO. Its validation curves were still noisy and
  some were still rising at the end (seed 1 went from 52% to 84% over the last 900k steps),
  so longer training might close some of the 12-point gap on default physics. I did not
  try it.
- BC and DAgger were tested under shift at one budget only (5,000 labels), and the expert's
  own robustness score comes from a single seed.
- The main DR policy only sees the current observation, with no memory of earlier steps, so
  it cannot really tell which physics it is in. It has to learn one behaviour that works
  well enough across all of them. The version with a 4-step memory is one small try at
  this. It did worse, but I tried only one history length, with the same 3M training steps,
  and its learning curves were still rising, so this is not a fair test of memory in
  general.
- The benchmark numbers come from one laptop. They show relative costs, not speeds anyone
  else will get.
- The 3-joint arm is my own design and is not a model of any real arm. The link lengths,
  gears and target ring were picked so the task is about the same size as `Reacher-v5`,
  then checked with practice runs on validation seeds. Its links have different masses and
  inertias from the 2-joint arm, so the same shift (for example mass x2) is not exactly the
  same difficulty on both.
- This is a simulated arm. Training always used perfect, noise-free observations, and
  sensor noise is only tested as a shift. Nothing here has been run on real hardware.
