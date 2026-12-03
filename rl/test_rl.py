"""pytest rl/test_rl.py"""
import sys, csv
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path += [str(ROOT / "rl"), str(ROOT / "expert")]
from pick_gym_env import PandaPickGym
from scripted_expert import ScriptedExpert


def run_expert(env, seed):
    ex = ScriptedExpert(); ex.reset()
    obs, _ = env.reset(seed=seed)
    total = 0.0
    for _ in range(env.sim.max_steps):
        obs, r, term, trunc, info = env.step(ex.act(obs))
        total += r
        if term or trunc:
            break
    return info, total


def test_gymnasium_api():
    from gymnasium.utils.env_checker import check_env
    check_env(PandaPickGym(), skip_render_check=True)


def test_nominal_wrapper_matches_expert_results():
    """With dr='none' the wrapper must reproduce eval/results_expert_300.csv seed for seed."""
    ref = {int(r["seed"]): int(r["success"]) for r in csv.DictReader(open(ROOT / "eval/results_expert_300.csv"))}
    env = PandaPickGym(terminate_on_success=True)
    for seed in range(1000, 1030):
        info, _ = run_expert(env, seed)
        assert int(info["is_success"]) == ref[seed], seed


def test_reward_bounds_and_lift_dominates():
    env = PandaPickGym()
    successes, failures = [], []
    for seed in range(1000, 1020):
        info, ret = run_expert(env, seed)
        (successes if info["ever_success"] else failures).append(ret)
    assert successes and failures
    assert min(successes) > max(failures) * 0.8       # lifting earns clearly more than not lifting
    assert max(successes) <= 3.5 * env.sim.max_steps


@pytest.mark.parametrize("dr", ["train", "test_wide"])
def test_randomization_is_restored_and_reproducible(dr):
    env = PandaPickGym(dr=dr)
    nominal = PandaPickGym()
    m0, m = nominal.sim.model, env.sim.model
    _, i1 = env.reset(seed=42)
    _, i2 = env.reset(seed=42)
    assert i1["dr"] == i2["dr"]                       # same seed -> same physics
    assert i1["dr"]["cube_mass"] != 1.0
    env.dr.restore()
    for f in ["body_mass", "geom_friction", "actuator_gainprm", "actuator_biasprm", "dof_damping",
              "dof_invweight0", "body_invweight0"]:
        np.testing.assert_allclose(getattr(m, f), getattr(m0, f), err_msg=f)


def test_randomized_physics_stays_stable():
    import mujoco
    env = PandaPickGym(dr="test_wide")
    for seed in range(1000, 1010):
        run_expert(env, seed)
        assert env.sim.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number == 0
