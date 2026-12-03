"""Collect demonstrations by keyboard teleoperation in the MuJoCo viewer.

You drive the Panda's hand in Cartesian space; every step is recorded as
(observation, action) in the same HDF5 format as expert/collect_demos.py, so the
episodes can be used directly with bc/train.py:

    python teleop/teleop_keyboard.py --out data/demos_teleop.h5 --episodes 30
    python bc/train.py --data data/demos_teleop.h5 --out models/bc_teleop.pt
    python eval/evaluate.py --model models/bc_teleop.pt --n 300 --name bc_teleop_300

Keys (click the viewer window first):
    Arrow Up / Down      move hand +x / -x (away from / towards the robot base)
    Arrow Left / Right   move hand +y / -y
    Page Up / Page Down  move hand up / down
    Enter                toggle gripper (open <-> close)
    Delete               discard the current episode and start a new one
    Esc                  quit (episodes already kept are saved)

Each key press moves the hand for a few control steps, so holding a key (key repeat)
gives smooth motion. An episode is kept automatically when the cube is lifted above
10 cm (the same success rule as everywhere else in the repo); it is dropped on
timeout or Delete. Space and Backspace are left alone because the viewer uses them.
"""
import sys, time, argparse
from pathlib import Path
import numpy as np
import h5py

ROOT = Path(__file__).resolve().parents[1]
sys.path += [str(ROOT / "envs")]
from panda_env import PandaPickEnv

# GLFW key codes, as passed to the viewer's key_callback
KEY_RIGHT, KEY_LEFT, KEY_DOWN, KEY_UP = 262, 263, 264, 265
KEY_PAGE_UP, KEY_PAGE_DOWN = 266, 267
KEY_ENTER, KEY_DELETE, KEY_ESCAPE = 257, 261, 256

MOVE_KEYS = {
    KEY_UP: np.array([1.0, 0.0, 0.0]),
    KEY_DOWN: np.array([-1.0, 0.0, 0.0]),
    KEY_LEFT: np.array([0.0, 1.0, 0.0]),
    KEY_RIGHT: np.array([0.0, -1.0, 0.0]),
    KEY_PAGE_UP: np.array([0.0, 0.0, 1.0]),
    KEY_PAGE_DOWN: np.array([0.0, 0.0, -1.0]),
}


class TeleopSession:
    """Keyboard state -> env actions -> recorded episodes. Independent of the viewer,
    so the logic can be tested headless (see teleop/test_teleop.py)."""

    def __init__(self, env, speed=0.5, hold_steps=3, seed0=20_000):
        self.env, self.speed, self.hold_steps = env, speed, hold_steps
        self.seed = seed0                 # teleop seeds are disjoint from expert (0-299) and test (1000+) seeds
        self.kept, self.discarded = [], 0
        self.quit = False
        self.new_episode()

    # ---- episodes -------------------------------------------------------------
    def new_episode(self):
        self.obs = self.env.reset(seed=self.seed)
        self.seed += 1
        self.O, self.A = [], []
        self.direction, self.hold = np.zeros(3), 0
        self.grip = 1.0                   # open
        self.pending_reset = False

    def _finish(self, success):
        if success and self.O:
            self.kept.append((np.array(self.O, dtype=np.float32), np.array(self.A, dtype=np.float32)))
            print(f"  kept episode {len(self.kept)} ({len(self.O)} steps)", flush=True)
        else:
            self.discarded += 1
            print("  episode discarded", flush=True)
        self.new_episode()

    # ---- input ------------------------------------------------------------------
    def on_key(self, key):
        if key in MOVE_KEYS:
            self.direction, self.hold = MOVE_KEYS[key], self.hold_steps
        elif key == KEY_ENTER:
            self.grip = -self.grip
        elif key == KEY_DELETE:
            self.pending_reset = True
        elif key == KEY_ESCAPE:
            self.quit = True

    def current_action(self):
        move = self.direction * self.speed if self.hold > 0 else np.zeros(3)
        return np.array([*move, self.grip], dtype=np.float32)

    # ---- control step -------------------------------------------------------------
    def step(self):
        """One control step: record (obs, action), advance the sim. Returns True if an episode ended."""
        if self.pending_reset:
            self._finish(success=False)
            return True
        a = self.current_action()
        self.O.append(self.obs.copy()); self.A.append(a)
        self.obs, success, timeout = self.env.step(a)
        self.hold = max(0, self.hold - 1)
        if success or timeout:
            self._finish(success)
            return True
        return False

    def save(self, path):
        with h5py.File(path, "w") as f:
            for i, (O, A) in enumerate(self.kept):
                g = f.create_group(f"ep_{i:04d}")
                g["obs"], g["actions"] = O, A
            f.attrs["n_episodes"] = len(self.kept)
            f.attrs["source"] = "keyboard teleoperation"
            f.attrs["instruction"] = "pick up the cube"
        print(f"saved {len(self.kept)} episodes ({self.discarded} discarded) -> {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ROOT / "data/demos_teleop.h5"))
    p.add_argument("--episodes", type=int, default=30, help="stop after this many kept episodes")
    p.add_argument("--speed", type=float, default=0.5, help="fraction of the 2 cm max step per key press")
    p.add_argument("--hz", type=float, default=20.0, help="control steps per wall-clock second")
    p.add_argument("--max-steps", type=int, default=600, help="steps before an episode times out")
    args = p.parse_args()

    import mujoco.viewer
    env = PandaPickEnv(max_steps=args.max_steps)
    session = TeleopSession(env, speed=args.speed)
    print(__doc__.split("Keys")[1].split("Each key")[0])
    with mujoco.viewer.launch_passive(env.model, env.data, key_callback=session.on_key) as viewer:
        dt = 1.0 / args.hz
        while viewer.is_running() and not session.quit and len(session.kept) < args.episodes:
            t0 = time.perf_counter()
            session.step()
            viewer.sync()
            time.sleep(max(0.0, dt - (time.perf_counter() - t0)))
    session.save(args.out)


if __name__ == "__main__":
    main()
