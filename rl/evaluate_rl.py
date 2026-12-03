"""Evaluate SAC, BC or the scripted expert on the 300 held-out seeds, optionally under
domain randomization. Uses the same failure categories as eval/evaluate.py and
vla/evaluate.py, so all numbers in the repo are comparable.

The randomized physics for a given seed is identical for every policy (the draw is
seeded by the episode seed), so policies are compared on exactly the same conditions.

  python rl/evaluate_rl.py --policy sac --model models/sac_demos_best.zip --name sac_demos_300
  python rl/evaluate_rl.py --policy bc --model models/bc_noisy.pt --dr test_wide --name bc_noisy_drwide
  python rl/evaluate_rl.py --policy expert --dr test_wide --name expert_drwide
"""
import sys, argparse, csv, collections
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path += [str(ROOT / "rl"), str(ROOT / "vla"), str(ROOT / "expert")]
from pick_gym_env import PandaPickGym
from domain_randomization import PRESETS


def categorize(success, min_xy, min_hz, closed, moved, cube_z):
    """Same rules as eval/evaluate.py and vla/evaluate.py."""
    if success:              return "success"
    if min_xy > 0.02:        return "never_reached_cube"
    if min_hz > 0.14:        return "did_not_descend"
    if closed == 0:          return "never_closed_gripper"
    if moved > 0.03:         return "cube_knocked"
    if cube_z < 0.05:        return "grasp_failed"
    return "other"


def make_policy(kind, path):
    if kind == "sac":
        from stable_baselines3 import SAC
        m = SAC.load(path, device="cpu")
        return lambda obs: m.predict(obs, deterministic=True)[0], lambda: None
    if kind == "bc":
        from policies import BCPolicy
        bc = BCPolicy(path)
        return lambda obs: bc.act({"state": obs}), lambda: None
    if kind == "expert":
        from scripted_expert import ScriptedExpert
        ex = ScriptedExpert()
        return ex.act, ex.reset
    raise SystemExit(f"unknown policy {kind!r}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", required=True, choices=["sac", "bc", "expert"])
    p.add_argument("--model")
    p.add_argument("--dr", default="none", choices=list(PRESETS))
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--name", required=True)
    args = p.parse_args()

    act, reset_policy = make_policy(args.policy, args.model)
    env = PandaPickGym(dr=args.dr, terminate_on_success=True)
    rows = []
    for i in range(args.n):
        seed = 1000 + i
        obs, info = env.reset(seed=seed)
        reset_policy()
        s = env.sim._obs()                       # noise-free state for the failure signals
        start = s[11:14].copy()
        min_xy, min_hz, closed = 9.0, 9.0, 0
        for t in range(env.sim.max_steps):
            a = act(obs)
            min_xy = min(min_xy, np.linalg.norm(s[8:10] - s[11:13]))
            min_hz = min(min_hz, s[10])
            closed += int(a[3] < 0)
            obs, _, term, trunc, step_info = env.step(a)
            s = env.sim._obs()
            if term or trunc:
                break
        success = step_info["is_success"]
        moved = np.linalg.norm(s[11:13] - start[:2])
        rows.append([seed, start[0], start[1], int(success),
                     categorize(success, min_xy, min_hz, closed, moved, s[13]), t + 1, s[13],
                     *[info["dr"].get(k, 1.0) for k in ("cube_mass", "cube_friction", "arm_kp", "joint_damping")]])

    out = ROOT / "rl" / "results" / f"results_{args.name}.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "cube_x", "cube_y", "success", "category", "steps", "final_cube_z",
                    "mass_scale", "friction_scale", "kp_scale", "damping_scale"])
        w.writerows(rows)

    ok = np.array([r[3] for r in rows])
    print(f"\n{args.name} (dr={args.dr}): {ok.sum()}/{len(rows)} success ({100 * ok.mean():.0f}%)")
    for k, v in collections.Counter(r[4] for r in rows).most_common():
        print(f"  {k:22s} {v}")
    print("saved", out)


if __name__ == "__main__":
    main()
