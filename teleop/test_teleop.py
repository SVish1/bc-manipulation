"""Headless test of the teleop logic: replay a key sequence that picks up the cube and
check that the saved file has the format bc/train.py expects. pytest teleop/test_teleop.py"""
import sys
from pathlib import Path
import numpy as np
import h5py

ROOT = Path(__file__).resolve().parents[1]
sys.path += [str(ROOT / "teleop"), str(ROOT / "envs")]
from teleop_keyboard import (TeleopSession, KEY_UP, KEY_DOWN, KEY_LEFT, KEY_RIGHT,
                             KEY_PAGE_DOWN, KEY_PAGE_UP, KEY_ENTER, KEY_DELETE)
from panda_env import PandaPickEnv

GRASP_Z = 0.115  # hand height that puts the fingertips around the cube (from the scripted expert)


def drive_to(session, target, tol=0.006, max_steps=400):
    """Act like a person: press the arrow key for the largest remaining error, one press at a time."""
    for _ in range(max_steps):
        err = np.asarray(target) - session.obs[8:11]
        if np.abs(err).max() < tol:
            return True
        i = int(np.argmax(np.abs(err)))
        key = [(KEY_UP, KEY_DOWN), (KEY_LEFT, KEY_RIGHT), (KEY_PAGE_UP, KEY_PAGE_DOWN)][i][0 if err[i] > 0 else 1]
        session.speed = float(np.clip(abs(err[i]) / 0.02, 0.15, 0.5))   # slow down near the target
        session.on_key(key)
        session.hold = 1                                   # one step per press for fine control
        if session.step():
            return False
    return False


def scripted_pick(session):
    cube = session.obs[11:14].copy()
    if not (drive_to(session, [cube[0], cube[1], 0.25]) and drive_to(session, [cube[0], cube[1], GRASP_Z])):
        session.on_key(KEY_DELETE); session.step()         # give up on this one, like a person would
        return False
    session.speed = 0.5
    session.on_key(KEY_ENTER)                              # close
    for _ in range(20):
        session.step()
    n_kept = len(session.kept)
    for _ in range(100):
        session.on_key(KEY_PAGE_UP)
        if session.step():
            break
    return len(session.kept) > n_kept


def test_key_mapping_and_discard():
    s = TeleopSession(PandaPickEnv())
    s.on_key(KEY_UP)
    assert np.allclose(s.current_action(), [0.5, 0, 0, 1])
    s.on_key(KEY_ENTER)
    assert s.current_action()[3] == -1
    s.step()
    s.on_key(KEY_DELETE)
    assert s.step() and s.discarded == 1 and not s.kept


def test_teleop_episode_is_kept_and_trainable(tmp_path):
    s = TeleopSession(PandaPickEnv())
    successes = sum(scripted_pick(s) for _ in range(5))
    assert successes >= 2, successes
    out = tmp_path / "teleop.h5"
    s.save(out)
    with h5py.File(out) as f:
        assert f.attrs["n_episodes"] == len(s.kept)
        ep = f["ep_0000"]
        assert ep["obs"].shape[1] == 14 and ep["actions"].shape[1] == 4
        assert ep["obs"].shape[0] == ep["actions"].shape[0]
        assert ep["obs"][:, 13].max() > 0.05           # cube rising at the end of a kept episode
