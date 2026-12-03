# Reinforcement learning extension (work in progress)

Goal: find out whether reinforcement learning can improve on the behavior cloning results in this repo, and how robust the learned policies are when the physics changes. Everything is evaluated on the **same 300 held-out seeds and failure categories** as the main results (expert 59 %, clean BC 48 %, noise-injected BC 67 %).

## What's here

| File | Purpose |
|---|---|
| [`pick_gym_env.py`](pick_gym_env.py) | Gymnasium wrapper around `envs/panda_env.py`. Same 14-D observation and 4-D action as the BC experiments. Dense staged reward: reach (`1 - tanh(10 d)`), grasp (both fingers touch the cube, +0.5), lift (up to +2.0 by cube height). |
| [`domain_randomization.py`](domain_randomization.py) | Per-episode randomization of cube mass and friction, arm position-controller gains, joint damping, plus observation and action noise. Presets `none`, `train` and `test_wide` (wider than training, for out-of-distribution tests). |
| [`train_sac.py`](train_sac.py) | Soft Actor-Critic (Stable-Baselines3, PyTorch). Options: expert demos in the replay buffer, BC warm start of the actor, critic warm-up with a frozen actor, training under domain randomization. Validation on seeds 500-549, best checkpoint saved. |
| [`evaluate_rl.py`](evaluate_rl.py) | Evaluates SAC, BC or the expert on the 300 held-out seeds, with or without domain randomization. The randomized physics for a seed is the same for every policy, so results are directly comparable. |
| [`test_rl.py`](test_rl.py) | pytest suite (6 tests). |

## Checks so far

- With `dr=none` the wrapper reproduces `eval/results_expert_300.csv` **seed for seed** (177/300, 0 mismatches), so the RL environment is the same task as the BC experiments.
- Changing the cube mass without recomputing MuJoCo's derived constants made the contacts blow up (NaN warnings at the cube's free joint). `DomainRandomizer` now calls `mj_setConst` after every change; 100 expert episodes per preset run without instability warnings.
- Scripted expert on the first 100 test seeds: 62 % nominal, 51 % with `train` randomization, 36 % with `test_wide`. The randomization is strong enough to matter.

## Status

| # | Experiment | Status |
|---|---|---|
| 1 | Gym env, reward, domain randomization, evaluation, tests | **Done** |
| 2 | SAC + expert demos + BC warm start | **Running into a known problem.** After the BC warm start the actor lifts the cube in 34 % of validation episodes. Once SAC starts updating the actor, it drops to 0 % within 10k steps, both without and with a 20k-step critic warm-up (short smoke runs, 30-40k steps, one seed). The untrained critic pulls the actor away from the demonstrated behaviour faster than the critic can learn. |
| 3 | Fix for 2 | Next. Options: a BC term in the actor loss (as in TD3+BC), sampling half of each batch from demos (as in RLPD), a longer critic warm-up, a lower actor learning rate. |
| 4 | SAC from scratch, long run (300k+ steps) | To do. Needs a few hours of CPU time. |
| 5 | Robustness: SAC vs BC vs expert under `test_wide` | To do. Harness ready. |
| 6 | Teleoperated demonstrations | Keyboard teleoperation is in [`teleop/`](../teleop/). Next: record demos and compare BC on teleop data with BC on expert data. |

## Usage

```bash
pip install mujoco==3.14.0 torch gymnasium stable-baselines3 pytest
pytest rl/test_rl.py

# train (about 60 env steps/s with updates on a 2-core CPU)
python rl/train_sac.py --name sac_scratch --timesteps 300000
python rl/train_sac.py --name sac_demos_bc --demo-episodes 100 --bc-epochs 30 --actor-freeze-steps 20000
python rl/train_sac.py --name sac_dr --dr train --demo-episodes 100 --timesteps 300000

# evaluate on the 300 held-out seeds
python rl/evaluate_rl.py --policy sac --model models/sac_scratch_best.zip --name sac_scratch_300
python rl/evaluate_rl.py --policy bc --model models/bc_noisy.pt --dr test_wide --name bc_noisy_drwide
python rl/evaluate_rl.py --policy expert --dr test_wide --name expert_drwide
```
