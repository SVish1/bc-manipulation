"""Domain randomization for the Panda pick task.

Each episode samples new physics parameters (cube mass and friction, arm
position-controller gains, joint damping) plus observation and action noise.
`restore()` puts the nominal model back, so the same MjModel can be shared by
randomized and nominal runs.

Presets
  none       nominal physics, no noise (same as the BC experiments)
  train      ranges used during RL training
  test_wide  wider ranges than training, for an out-of-distribution robustness test
"""
from dataclasses import dataclass
import mujoco
import numpy as np


@dataclass(frozen=True)
class DRConfig:
    cube_mass: tuple = (1.0, 1.0)      # scale on the nominal 50 g
    cube_friction: tuple = (1.0, 1.0)  # scale on the cube's sliding friction
    arm_kp: tuple = (1.0, 1.0)         # scale on the 7 arm actuators' position gain (kv scaled with it)
    joint_damping: tuple = (1.0, 1.0)  # scale on joint damping
    obs_noise: float = 0.0             # std of Gaussian noise added to every observation entry
    action_noise: float = 0.0          # std of Gaussian noise added to the Cartesian action

    @property
    def is_nominal(self):
        return self == PRESETS["none"]


PRESETS = {
    "none": DRConfig(),
    "train": DRConfig(cube_mass=(0.5, 2.0), cube_friction=(0.6, 1.4), arm_kp=(0.8, 1.2),
                      joint_damping=(0.5, 2.0), obs_noise=0.003, action_noise=0.05),
    "test_wide": DRConfig(cube_mass=(0.3, 3.0), cube_friction=(0.4, 1.8), arm_kp=(0.7, 1.3),
                          joint_damping=(0.3, 3.0), obs_noise=0.006, action_noise=0.1),
}


class DomainRandomizer:
    N_ARM = 7

    def __init__(self, model, data, cfg: DRConfig):
        self.model, self.data, self.cfg = model, data, cfg
        self.cube_body = model.body("cube").id
        self.cube_geom = model.geom("cube_geom").id
        self._nominal = dict(
            mass=model.body_mass[self.cube_body].copy(),
            inertia=model.body_inertia[self.cube_body].copy(),
            friction=model.geom_friction[self.cube_geom].copy(),
            gain=model.actuator_gainprm[: self.N_ARM, 0].copy(),
            bias=model.actuator_biasprm[: self.N_ARM, :3].copy(),
            damping=model.dof_damping.copy(),
        )
        self.current = {}

    def restore(self):
        m, n = self.model, self._nominal
        m.body_mass[self.cube_body] = n["mass"]
        m.body_inertia[self.cube_body] = n["inertia"]
        m.geom_friction[self.cube_geom] = n["friction"]
        m.actuator_gainprm[: self.N_ARM, 0] = n["gain"]
        m.actuator_biasprm[: self.N_ARM, :3] = n["bias"]
        m.dof_damping[:] = n["damping"]
        self._recompute_constants()
        self.current = {}

    def _recompute_constants(self):
        # Mass changes must be followed by mj_setConst: the constraint solver scales contact
        # softness with precomputed inverse weights (body_invweight0, dof_invweight0).
        # Skipping this makes the cube contacts unstable (NaN warnings at the cube DOFs).
        mujoco.mj_setConst(self.model, self.data)

    def sample(self, rng):
        """Draw new parameters and write them into the model. Call before env reset."""
        self.restore()
        c, m, n = self.cfg, self.model, self._nominal
        u = lambda lo_hi: float(rng.uniform(*lo_hi))
        s_mass, s_fric, s_kp, s_damp = u(c.cube_mass), u(c.cube_friction), u(c.arm_kp), u(c.joint_damping)
        m.body_mass[self.cube_body] = n["mass"] * s_mass
        m.body_inertia[self.cube_body] = n["inertia"] * s_mass          # same shape, scaled density
        m.geom_friction[self.cube_geom, 0] = n["friction"][0] * s_fric
        m.actuator_gainprm[: self.N_ARM, 0] = n["gain"] * s_kp          # kp
        m.actuator_biasprm[: self.N_ARM, 1] = n["bias"][:, 1] * s_kp    # -kp
        m.actuator_biasprm[: self.N_ARM, 2] = n["bias"][:, 2] * np.sqrt(s_kp)  # -kv, keeps damping ratio
        m.dof_damping[:] = n["damping"] * s_damp
        self._recompute_constants()
        self.current = dict(cube_mass=s_mass, cube_friction=s_fric, arm_kp=s_kp, joint_damping=s_damp)
        return self.current
