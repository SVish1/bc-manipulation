"""Evaluation harness shared by the expert, the BC policies and VLAs.

Same held-out seeds (1000+) and failure categories as eval/evaluate.py, plus
  * latency: ms per policy call, ms per camera render, effective control rate
  * instruction robustness: one run per phrasing (language-conditioned policies only)
  * visual robustness: lighting, cube colour, camera shift (image-based policies only)

Examples
  python vla/evaluate.py --policy expert --n 300 --name expert_300
  python vla/evaluate.py --policy bc --model models/bc_noisy.pt --n 300 --name bc_noisy_300
  python vla/evaluate.py --policy oracle --n 300 --name oracle_check   # adapter self-test
  python vla/evaluate.py --policy <your-vla> --instructions all --visual all --name vla_sweep
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import sys, argparse, csv, collections, time, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path += [str(ROOT / "envs"), str(ROOT / "vla")]
from panda_env import PandaPickEnv
from policies import ExpertPolicy, BCPolicy, OraclePolicy, PROPRIO_DIM

INSTRUCTIONS = ["pick up the cube", "lift the block", "grab the cube and raise it"]
VISUALS = {                      # kwargs for PandaPickEnv.set_visuals
    "nominal":    {},
    "dim_light":  {"light_scale": 0.5},
    "bright":     {"light_scale": 1.5},
    "blue_cube":  {"cube_rgba": [0.2, 0.3, 0.9, 1]},
    "cam_shift":  {"cam_offset": [0.0, 0.02, 0.0]},   # 2 cm sideways
}


def make_policy(args):
    if args.policy == "expert":
        return ExpertPolicy()
    if args.policy == "bc":
        return BCPolicy(args.model)
    if args.policy == "oracle":
        return OraclePolicy(chunk_exec=args.chunk_exec)
    # Add real VLAs here, e.g.
    #   if args.policy == "smolvla": return VLAPolicy(SmolVLAWrapper(args.model), ...)
    raise SystemExit(f"unknown policy {args.policy!r}")


def categorize(success, min_xy, min_hz, closed, moved, cube_z):
    """Identical rules to eval/evaluate.py so numbers stay comparable."""
    if success:              return "success"
    if min_xy > 0.02:        return "never_reached_cube"
    if min_hz > 0.14:        return "did_not_descend"
    if closed == 0:          return "never_closed_gripper"
    if moved > 0.03:         return "cube_knocked"
    if cube_z < 0.05:        return "grasp_failed"
    return "other"


def run_episode(env, policy, seed, instruction, render):
    s = env.reset(seed=seed)
    policy.reset(instruction)
    start = s[11:14].copy()
    min_xy, min_hz, closed = 9.0, 9.0, 0
    t_act, t_render = [], []
    for t in range(env.max_steps):
        obs = {"state": s, "proprio": s[:PROPRIO_DIM]}
        if render:
            t0 = time.perf_counter(); obs["image"] = env.render(); t_render.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); a = policy.act(obs); t_act.append(time.perf_counter() - t0)
        min_xy = min(min_xy, np.linalg.norm(s[8:10] - s[11:13]))
        min_hz = min(min_hz, s[10])
        closed += int(a[3] < 0)
        s, success, timeout = env.step(a)
        if success or timeout: break
    moved = np.linalg.norm(s[11:13] - start[:2])
    cat = categorize(success, min_xy, min_hz, closed, moved, s[13])
    return dict(seed=seed, cube_x=start[0], cube_y=start[1], success=int(success), category=cat,
                steps=t + 1, final_cube_z=s[13], act_ms=1e3 * np.mean(t_act),
                render_ms=1e3 * np.mean(t_render) if t_render else 0.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", required=True, help="expert | bc | oracle | <your vla>")
    p.add_argument("--model", help="checkpoint path (bc / vla)")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--seed0", type=int, default=1000, help="first held-out seed")
    p.add_argument("--name", required=True)
    p.add_argument("--chunk-exec", type=int, default=1, help="actions executed per model call")
    p.add_argument("--instructions", nargs="+", default=[INSTRUCTIONS[0]],
                   help='phrasings to sweep, or "all"')
    p.add_argument("--visual", nargs="+", default=["nominal"],
                   help=f'subset of {list(VISUALS)}, or "all"')
    args = p.parse_args()
    instructions = INSTRUCTIONS if args.instructions == ["all"] else args.instructions
    visuals = list(VISUALS) if args.visual == ["all"] else args.visual

    env, policy = PandaPickEnv(), make_policy(args)
    # Sweeps that cannot change the outcome would just repeat identical episodes.
    if not policy.uses_language and len(instructions) > 1:
        print(f"note: {args.policy} ignores language; running only {instructions[0]!r}")
        instructions = instructions[:1]
    if not policy.needs_image and visuals != ["nominal"]:
        print(f"note: {args.policy} does not use the camera; running only 'nominal'")
        visuals = ["nominal"]

    rows = []
    for vis in visuals:
        env.set_visuals(**VISUALS[vis])
        for instr in instructions:
            for i in range(args.n):
                r = run_episode(env, policy, args.seed0 + i, instr, policy.needs_image)
                rows.append({"visual": vis, "instruction": instr, **r})
    env.set_visuals(); env.close()

    out = ROOT / f"vla/results/results_{args.name}.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    print(f"\n{args.name}  ({args.policy}, {args.n} seeds from {args.seed0})")
    print(f"{'visual':10s} {'instruction':28s} {'success':>12s}")
    for (vis, instr), grp in collections.OrderedDict(
            ((k, [r for r in rows if (r['visual'], r['instruction']) == k])
             for k in dict.fromkeys((r["visual"], r["instruction"]) for r in rows))).items():
        ok = sum(r["success"] for r in grp)
        print(f"{vis:10s} {instr:28s} {ok:4d}/{len(grp):<4d} {100 * ok / len(grp):3.0f}%")
    print("failure categories (all conditions):")
    for k, v in collections.Counter(r["category"] for r in rows).most_common():
        print(f"  {k:22s} {v}")

    act = np.array([r["act_ms"] for r in rows]); ren = np.array([r["render_ms"] for r in rows])
    per_step = act.mean() + ren.mean()
    print(f"latency: policy {act.mean():.2f} ms/step (p95 {np.percentile(act, 95):.2f})"
          + (f", render {ren.mean():.2f} ms/step" if policy.needs_image else "")
          + f"  ->  max control rate {1e3 / per_step:.0f} Hz (compute only)")
    if getattr(policy, "latency_ms", None):
        lm = np.array(policy.latency_ms)
        print(f"model calls: {len(lm)}, {lm.mean():.1f} ms each (p95 {np.percentile(lm, 95):.1f}), "
              f"chunk_exec={policy.chunk_exec}; requested rotation ignored: mean "
              f"{np.mean(policy.rot_ignored):.3f} rad; translation clipped on {policy.xyz_clipped} steps")
    print("saved", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
