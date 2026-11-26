"""One interface for every policy evaluated in this repo.

Every policy implements
    reset(instruction)  -- called at the start of each episode
    act(obs) -> np.ndarray([dx, dy, dz, grip])  in the env's action space
where obs is a dict:
    obs["state"]    14-D env observation (joints 7, finger 1, hand xyz 3, cube xyz 3)
    obs["proprio"]  first 11 dims of state: robot only, no privileged cube position
    obs["image"]    224x224x3 uint8 front-camera frame (only if policy.needs_image)

Class attributes tell the harness what to compute and which sweeps make sense:
    needs_image   render a camera frame every step
    uses_language instruction phrasing can change behaviour
"""
import sys, time, numpy as np, torch, torch.nn as nn
torch.set_num_threads(1)   # tiny MLPs: one thread is fastest and keeps latency numbers honest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path += [str(ROOT / "envs"), str(ROOT / "expert")]
from scripted_expert import ScriptedExpert

PROPRIO_DIM = 11


class ExpertPolicy:
    needs_image, uses_language = False, False

    def __init__(self):
        self.expert = ScriptedExpert()

    def reset(self, instruction=None):
        self.expert.reset()

    def act(self, obs):
        return self.expert.act(obs["state"])


class BCPolicy:
    """State-based MLP trained with bc/train.py."""
    needs_image, uses_language = False, False

    def __init__(self, path):
        ck = torch.load(path, weights_only=False)          # checkpoint holds numpy stats
        self.mean, self.std = ck["mean"], ck["std"]
        d = len(self.mean)
        self.model = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                                   nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 4), nn.Tanh())
        self.model.load_state_dict(ck["model"]); self.model.eval()

    def reset(self, instruction=None):
        pass

    def act(self, obs):
        x = torch.tensor(((obs["state"] - self.mean) / self.std).astype(np.float32))
        with torch.no_grad():
            return self.model(x).numpy()


class VLAPolicy:
    """Wraps a vision-language-action model and maps its 7-D end-effector action
    [dx, dy, dz, droll, dpitch, dyaw, grip] onto the env's [dx, dy, dz, grip].

    `model` is a thin per-model wrapper with
        predict(obs, instruction) -> (H, 7) array, one row per future step
    It should read only obs["image"] and obs["proprio"]; obs["state"] contains the
    ground-truth cube position, which a pixels-based policy must not see.

    action_stats   {"mean": (7,), "std": (7,)} if predict() returns normalized
                   actions; None if it already returns metres / radians.
    chunk_exec     how many actions of each predicted chunk to execute before
                   querying the model again (1 = closed loop every step).
    step_m         metres that one env action unit corresponds to (env: 2 cm).
    grip_open_high True if a high gripper value means "open" for this model.
                   CHECK THE MODEL CARD: conventions differ between datasets.
    """
    needs_image, uses_language = True, True

    def __init__(self, model, action_stats=None, chunk_exec=4, step_m=0.02,
                 grip_open_high=True, grip_threshold=0.5):
        self.model, self.stats = model, action_stats
        self.chunk_exec, self.step_m = chunk_exec, step_m
        self.grip_open_high, self.grip_threshold = grip_open_high, grip_threshold
        self.latency_ms = []        # one entry per model call (not per env step)
        self.rot_ignored = []       # |rotation| the model asked for, which the env drops
        self.xyz_clipped = 0        # steps where the requested translation exceeded 2 cm

    def reset(self, instruction):
        self.instruction, self.queue = instruction, []

    def act(self, obs):
        if not self.queue:                                     # action chunking
            t0 = time.perf_counter()
            chunk = np.asarray(self.model.predict(obs, self.instruction), dtype=np.float64)
            self.latency_ms.append(1e3 * (time.perf_counter() - t0))
            self.queue = list(chunk.reshape(-1, 7)[: self.chunk_exec])
        a7 = self.queue.pop(0)
        if self.stats is not None:
            a7 = a7 * self.stats["std"] + self.stats["mean"]  # -> metres, radians
        self.rot_ignored.append(float(np.linalg.norm(a7[3:6])))
        xyz = a7[:3] / self.step_m                             # metres -> env units
        self.xyz_clipped += int(np.abs(xyz).max() > 1)
        is_high = a7[6] > self.grip_threshold
        grip = 1.0 if is_high == self.grip_open_high else -1.0  # env: >0 open, <0 close
        return np.array([*np.clip(xyz, -1, 1), grip], dtype=np.float32)


class OracleChunkModel:
    """Test double for VLAPolicy, NOT a learned model. It turns the scripted expert
    into a fake VLA: 7-D actions in metres, normalized with fixed stats, emitted as
    chunks of `horizon` copies of the current action. It reads privileged state, so
    it only checks the adapter maths: with chunk_exec=1 it must reproduce the expert
    seed for seed. A chunk is the current action repeated, not a predicted future, so
    chunk_exec>1 overshoots and says nothing about how real action chunking performs."""
    STATS = {"mean": np.zeros(7), "std": np.array([0.02, 0.02, 0.02, 0.1, 0.1, 0.1, 0.5])}

    def __init__(self, horizon=4):
        self.expert, self.horizon = ScriptedExpert(), horizon
        self.expert.reset()

    def reset(self):
        self.expert.reset()

    def predict(self, obs, instruction):
        a = self.expert.act(obs["state"])
        a7 = np.array([*(a[:3] * 0.02), 0, 0, 0, 1.0 if a[3] > 0 else 0.0])  # 1 = open
        return np.tile((a7 - self.STATS["mean"]) / self.STATS["std"], (self.horizon, 1))


class OraclePolicy(VLAPolicy):
    """VLAPolicy around OracleChunkModel, with the expert's internal phase reset per
    episode. Rendering is skipped since the oracle never looks at the image."""
    needs_image, uses_language = False, False

    def __init__(self, chunk_exec=1):
        super().__init__(OracleChunkModel(horizon=max(chunk_exec, 1)),
                         action_stats=OracleChunkModel.STATS, chunk_exec=chunk_exec)

    def reset(self, instruction=None):
        super().reset(instruction)
        self.model.reset()
