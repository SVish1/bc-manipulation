import numpy as np, mujoco
from pathlib import Path

XML = Path(__file__).resolve().parent / "assets/pick_scene.xml"
HOME = np.array([0, -0.785, 0, -2.356, 0, 1.571, -0.785])

class PandaPickEnv:
    def __init__(self, max_steps=300):
        self.model = mujoco.MjModel.from_xml_path(str(XML))
        self.data = mujoco.MjData(self.model)
        self.hand = self.model.body("hand").id
        self.cube_adr = self.model.joint("cube_joint").qposadr[0]
        self.max_steps, self.n_sub = max_steps, 10
        self.rng = np.random.default_rng()
        self._renderer = None
        # remember the nominal look of the scene so visual perturbations can be undone
        self.cam_id = self.model.camera("front_cam").id
        self.light_id = self.model.light("top_light").id
        self.cube_geom = self.model.geom("cube_geom").id
        self._nominal = dict(cam_pos=self.model.cam_pos[self.cam_id].copy(),
                             light=self.model.light_diffuse[self.light_id].copy(),
                             cube_rgba=self.model.geom_rgba[self.cube_geom].copy())

    def render(self, size=224):
        """RGB image (size x size x 3, uint8) from the fixed front camera. Needs an
        OpenGL backend: set MUJOCO_GL=egl (headless) or osmesa before importing mujoco."""
        if self._renderer is None or self._renderer.height != size:
            self._renderer = mujoco.Renderer(self.model, height=size, width=size)
        self._renderer.update_scene(self.data, camera=self.cam_id)
        return self._renderer.render()

    def close(self):
        """Free the GL context now; letting the interpreter do it at exit makes EGL complain."""
        if self._renderer is not None:
            self._renderer.close(); self._renderer = None

    def set_visuals(self, light_scale=1.0, cube_rgba=None, cam_offset=(0, 0, 0)):
        """Rendering-only perturbations for robustness tests. These change model
        fields that the physics never reads, so dynamics stay bit-identical."""
        n = self._nominal
        self.model.light_diffuse[self.light_id] = n["light"] * light_scale
        self.model.geom_rgba[self.cube_geom] = n["cube_rgba"] if cube_rgba is None else cube_rgba
        self.model.cam_pos[self.cam_id] = n["cam_pos"] + np.asarray(cam_offset)

    def reset(self, seed=None, cube_xy=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:7] = HOME
        self.data.ctrl[:7] = HOME
        self.q_des = HOME.copy()
        self.data.ctrl[7] = 255                      # gripper open
        if cube_xy is None:
            cube_xy = self.rng.uniform([0.4, -0.2], [0.6, 0.2])
        a = self.cube_adr
        self.data.qpos[a:a+3] = [cube_xy[0], cube_xy[1], 0.02]
        self.data.qpos[a+3:a+7] = [1, 0, 0, 0]
        mujoco.mj_forward(self.model, self.data)
        for _ in range(50):                           # let things settle
            mujoco.mj_step(self.model, self.data)
        self.t = 0
        return self._obs()

    def _obs(self):
        d = self.data
        cube = d.qpos[self.cube_adr:self.cube_adr+3]
        return np.concatenate([d.qpos[:7], d.qpos[7:8], d.xpos[self.hand], cube]).astype(np.float32)

    def step(self, action):
        """action = [dx, dy, dz, grip]; dx in [-1,1] -> up to 2 cm per step; grip>0 = open."""
        dx = np.clip(action[:3], -1, 1) * 0.02
        jp = np.zeros((3, self.model.nv)); jr = np.zeros((3, self.model.nv))
        mujoco.mj_jacBody(self.model, self.data, jp, jr, self.hand)
        J = np.vstack([jp, jr])[:, :7]
        twist = np.concatenate([dx, np.zeros(3)])     # hold orientation
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), twist)
        q = self.data.qpos[:7]
        self.q_des = np.clip(self.q_des + dq, q - 0.3, q + 0.3)   # persistent target, limited windup
        self.data.ctrl[:7] = self.q_des
        self.data.ctrl[7] = 255 if action[3] > 0 else 0
        for _ in range(self.n_sub):
            mujoco.mj_step(self.model, self.data)
        self.t += 1
        obs = self._obs()
        success = obs[-1] > 0.10                      # cube lifted 8 cm
        return obs, success, self.t >= self.max_steps