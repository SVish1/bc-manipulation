# VLA evaluation harness (work in progress)

Goal: compare vision-language-action models against the state-based policies in this repo, on the **same 300 held-out seeds and failure categories** as the main results (expert 59 %, clean BC 48 %, noise-injected BC 67 %).

## What's here

| File | Purpose |
|---|---|
| [`policies.py`](policies.py) | One interface for every policy: `reset(instruction)`, `act(obs)`. Includes `ExpertPolicy`, `BCPolicy`, and `VLAPolicy`, which maps a VLA's 7-D end-effector action `[dx, dy, dz, droll, dpitch, dyaw, grip]` onto the env's `[dx, dy, dz, grip]` and handles action chunking, de-normalization and gripper convention. |
| [`evaluate.py`](evaluate.py) | Harness: success rate and failure categories, plus latency (ms per policy call, ms per camera frame, effective control rate), instruction-phrasing sweeps and visual-robustness sweeps (dim/bright light, blue cube, camera shifted 2 cm). |
| [`results/`](results/) | Per-episode CSVs. |

The environment now has a fixed camera (`front_cam` in [`envs/assets/pick_scene.xml`](../envs/assets/pick_scene.xml)) and `PandaPickEnv.render()` returns 224×224 RGB frames. Visual perturbations only touch rendering fields, so physics is unchanged.

A VLA receives only `obs["image"]` and `obs["proprio"]` (joints, gripper, hand position). It never sees the ground-truth cube position that the state-based policies use, so it has to locate the cube from pixels.

## Status

| # | Experiment | Status |
|---|---|---|
| 1 | Expert and BC through the new interface | **Done.** Reproduces 177/300, 145/300, 202/300, with identical outcomes on every seed (`results/results_*_300.csv` vs `eval/results_*_300.csv`). |
| – | Adapter self-test: the expert wrapped as a fake 7-D VLA (`--policy oracle`) | **Done.** Matches the expert on all 300 seeds, so the 7-D → 4-D mapping and the de-normalization are correct. |
| 2 | Zero-shot pretrained VLA (e.g. Octo-small) | Next. Needs a GPU and a `predict(obs, instruction)` wrapper per model. Check the model card for action normalization and gripper convention. |
| 3 | Fine-tune SmolVLA on demos re-collected with images | Data collection is ready: `python expert/collect_demos.py --noise 0.1 --images --out data/demos_noisy_images.h5` (about 1 MB per episode, gitignored). Still to do: convert to the LeRobot dataset format, then train on a GPU. |
| 4 | Latency and robustness sweeps | Harness ready: `--instructions all --visual all`. |

Measured on a CPU-only laptop: BC MLP ≈ 0.1 ms per step, while rendering one camera frame ≈ 22 ms (software OpenGL). So for image-based policies, the camera pipeline alone limits the control rate to about 45 Hz here, before the model runs at all.

## Usage

```bash
python vla/evaluate.py --policy expert --n 300 --name expert_300
python vla/evaluate.py --policy bc --model models/bc_noisy.pt --n 300 --name bc_noisy_300
python vla/evaluate.py --policy oracle --n 300 --name oracle_check        # adapter self-test
python vla/evaluate.py --policy <vla> --model <ckpt> --instructions all --visual all --name vla_sweep
```

To add a model, write a wrapper with `predict(obs, instruction) -> (H, 7)` and register it in `make_policy()` in `evaluate.py`.
