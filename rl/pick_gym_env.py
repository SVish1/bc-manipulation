"""Gymnasium wrapper around envs/panda_env.py for reinforcement learning.

Observation and action spaces are the same as in the BC experiments (14-D state,
4-D action [dx, dy, dz, grip]), so RL, BC and the scripted expert can be compared
on identical held-out seeds.

Dense staged reward (per step, max 3.5):
  reach  1 - tanh(10 * d)        d = distance from the fingertip centre to the cube
  grasp  0.5                     both fingers touch the cube
  lift   2.0 * clip((z - 0.02) / 0.08, 0, 1)   cube height above the table
Episodes run for the full horizon during training (no termination on success), so
the agent is rewarded for holding the cube up rather than for ending the episode.
`info["is_success"]` uses the same rule as the rest of the repo (cube above 10 cm).
"""
import sys
from pathlib import Path
import numpy as np
import gymnasium as gym
from gymnasium import spaces

ROOT = Path(__file__).resolve().parents[1]
sys.path += [str(ROOT / "envs"), str(ROOT / "rl")]
from panda_env import PandaPickEnv
from domain_randomization import DomainRandomizer, PRESETS, DRConfig

CUBE_REST_Z = 0.02


class PandaPickGym(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, dr="none", max_steps=300, terminate_on_success=False):
        self.sim = PandaPickEnv(max_steps=max_steps)
        cfg = PRESETS[dr] if isinstance(dr, str) else dr
        assert isinstance(cfg, DRConfig)
        self.cfg = cfg
        self.dr = DomainRandomizer(self.sim.model, self.sim.data, cfg)
        self.terminate_on_success = terminate_on_success
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(14,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)

        m = self.sim.model
        self.cube_geom = m.geom("cube_geom").id
        self.left_body, self.right_body = m.body("left_finger").id, m.body("right_finger").id
        self.finger_geoms = {
            "left": {g for g in range(m.ngeom) if m.geom_bodyid[g] == self.left_body and m.geom_contype[g]},
            "right": {g for g in range(m.ngeom) if m.geom_bodyid[g] == self.right_body and m.geom_contype[g]},
        }

    # ---- helpers -------------------------------------------------------------
    def fingertip_center(self):
        d = self.sim.data
        return 0.5 * (d.xpos[self.left_body] + d.xpos[self.right_body])

    def cube_pos(self):
        a = self.sim.cube_adr
        return self.sim.data.qpos[a:a + 3].copy()

    def is_grasped(self):
        touch = {"left": False, "right": False}
        d = self.sim.data
        for i in range(d.ncon):
            c = d.contact[i]
            pair = {c.geom1, c.geom2}
            if self.cube_geom not in pair:
                continue
            other = (pair - {self.cube_geom}).pop() if len(pair) == 2 else None
            for side, geoms in self.finger_geoms.items():
                if other in geoms:
                    touch[side] = True
        return touch["left"] and touch["right"]

    def compute_reward(self):
        d = np.linalg.norm(self.fingertip_center() - self.cube_pos())
        grasped = self.is_grasped()
        z = self.cube_pos()[2]
        r_reach = 1.0 - np.tanh(10.0 * d)
        r_grasp = 0.5 * grasped
        r_lift = 2.0 * np.clip((z - CUBE_REST_Z) / 0.08, 0.0, 1.0)
        return float(r_reach + r_grasp + r_lift), dict(reach_dist=d, grasped=grasped,
                                                        r_reach=r_reach, r_grasp=r_grasp, r_lift=r_lift)

    def _noisy(self, obs):
        if self.cfg.obs_noise > 0:
            obs = obs + self.np_random.normal(0, self.cfg.obs_noise, obs.shape).astype(np.float32)
        return obs.astype(np.float32)

    # ---- gym API ---------------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        # episode seed: the caller's seed (so seed 1000 gives the same cube as eval/evaluate.py),
        # otherwise a fresh one from the env's RNG
        ep_seed = seed if seed is not None else int(self.np_random.integers(2**31 - 1))
        if self.cfg.is_nominal:
            self.dr.restore()
            params = {}
        else:
            params = self.dr.sample(np.random.default_rng(ep_seed + 7_919))  # same draw for every policy
        obs = self.sim.reset(seed=ep_seed, cube_xy=options.get("cube_xy"))
        self._ever_success = False
        return self._noisy(obs), {"dr": params, "episode_seed": ep_seed}

    def step(self, action):
        a = np.asarray(action, dtype=np.float32).copy()
        if self.cfg.action_noise > 0:
            a[:3] += self.np_random.normal(0, self.cfg.action_noise, 3)
        obs, success, timeout = self.sim.step(a)
        self._ever_success |= bool(success)
        reward, parts = self.compute_reward()
        terminated = bool(success) and self.terminate_on_success
        info = dict(parts, is_success=bool(success), ever_success=self._ever_success)
        return self._noisy(obs), reward, terminated, bool(timeout) and not terminated, info

    def close(self):
        self.sim.close()
