"""Run one Scene2Expert controller per episode.

The evaluator supplies the suite and instruction once. Each step consumes
the current robot measurements and may request the current wrist image.
The evaluator keeps the front image for diagnostics. Only the wrist image
is exposed to the policy through its image callback.
"""

import importlib
import json
from pathlib import Path

import numpy as np

from s2e_instruction import choose
from s2e_observation import Sensor


ROOT = Path(__file__).resolve().parent
REG = json.loads((ROOT / "registry.json").read_text(encoding="utf-8"))
CFG = json.loads((ROOT / "model.json").read_text(encoding="utf-8"))
Policy = importlib.import_module("s2e_" + CFG["code"]).Policy

# The language parser and source simulation enumerate task families in
# different orders. Both indices are local to the suite. A public variant
# number never indexes either table.
SUITE_ORDER = ("Object", "Spatial", "Goal", "Long")
FAMILY_ORDER = {
    "Object": (0, 4, 8, 1, 5, 9, 2, 6, 3, 7),
    "Spatial": tuple(range(10)),
    "Goal": (2, 9, 0, 3, 4, 5, 6, 8, 7, 1),
    "Long": tuple(range(10)),
}


class Frame:
    """Separate image access by the policy from image capture by the evaluator."""

    def __init__(self, obs):
        self.sensor = Sensor.read(obs)
        self.vec = self.sensor.vec
        self.read_mask = [False, False]  # External camera, wrist camera.

    @property
    def wrist(self):
        self.read_mask[1] = True
        return self.sensor.wrist.copy()


class Target:
    """Snapshot the active control target for the numerical episode trace."""

    def __init__(self, policy):
        self.stage = policy.stage
        self.aim = policy.aim.copy()

    def vector(self):
        # XYZ in metres, XYZW quaternion, gripper command, positional gain,
        # rotational gain and angular command limit.
        return np.r_[self.aim, 31.0, 3.5, 0.9]


class Scene2Expert:
    """Bind a task program and its visual expert for the duration of a rollout."""

    def __init__(self, suite, language):
        self.route = choose(REG[suite]["registry"], language)
        self.policy = None
        if self.route is None:
            return
        suite_index = SUITE_ORDER.index(suite)
        family = FAMILY_ORDER[suite][self.route]
        self.policy = Policy(suite_index, family, CFG, ROOT, CFG["mode"])

    def step(self, frame, t):
        """Return a target and a single 1 x 7 action, or None to stop.

        The evaluator owns the step index t and determines success. The
        policy tracks its own stage, observation history and action count.
        """
        if self.policy is None:
            return None
        action = self.policy.step(frame.vec(), lambda: frame.wrist)
        if action is None:
            return None
        return Target(self.policy), action[None, :]
