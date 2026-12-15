"""Camera rendering. All OpenGL work happens on the simulation thread; HTTP threads only ask for
frames and wait for them."""
from __future__ import annotations

import io
import threading
import time

import mujoco
import numpy as np
from PIL import Image

FIXED = {"overview": "overview", "top": "top", "front": "front",
         "wrist_L": "L_hand_wrist_cam", "wrist_R": "R_hand_wrist_cam"}
NAMES = ["overview", "top", "front", "wrist_L", "wrist_R", "track_L", "track_R", "free"]
DESCRIPTIONS = {
    "overview": "fixed camera, three-quarter view of both robots and the piano",
    "top": "fixed camera straight above the keyboard; image right = +x, image up = +y",
    "front": "fixed camera behind the piano looking back at the hands (shows fingertip height)",
    "wrist_L": "camera mounted on the left palm, looking along the fingers",
    "wrist_R": "camera mounted on the right palm, looking along the fingers",
    "track_L": "overhead close-up that follows the left hand; image right = +x, image up = +y",
    "track_R": "overhead close-up that follows the right hand; image right = +x, image up = +y",
    "free": "orbit camera; set it with POST /api/camera/free",
}
FREE_DEFAULT = {"azimuth": 60.0, "elevation": -25.0, "distance": 2.2, "lookat": [0.0, -0.30, 0.85]}
MAX_FPS = 20.0


class Cameras:
    def __init__(self, robot):
        self.robot = robot
        self.free = {k: (list(v) if isinstance(v, list) else v) for k, v in FREE_DEFAULT.items()}
        self._renderers = {}
        self._cam = mujoco.MjvCamera()
        self._cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self._wanted = {}       # (name, w, h) -> wall time of the latest request
        self._frames = {}       # (name, w, h) -> (seq, wall time, jpeg bytes)
        self._seq = 0
        self._cv = threading.Condition()

    @staticmethod
    def clamp_size(w, h):
        w = int(min(max(w, 160), 1280)) // 8 * 8
        h = int(min(max(h, 96), 720)) // 8 * 8
        return w, h

    def set_free(self, **kw):
        f = self.free
        for k in ("azimuth", "elevation", "distance"):
            if kw.get(k) is not None:
                f[k] = float(kw[k])
            if kw.get("d_" + k) is not None:
                f[k] += float(kw["d_" + k])
        if kw.get("zoom"):
            f["distance"] /= float(kw["zoom"])
        if kw.get("lookat") is not None:
            f["lookat"] = [float(v) for v in kw["lookat"]][:3]
        f["elevation"] = min(max(f["elevation"], -89.0), 20.0)
        f["distance"] = min(max(f["distance"], 0.15), 8.0)
        f["azimuth"] %= 360.0
        return dict(f)

    # ---- called from HTTP threads
    def get(self, name, w, h, newer_than=0, timeout=2.0):
        """Return (seq, jpeg) for a frame rendered after this call (or newer than `newer_than`)."""
        if name not in NAMES:
            raise KeyError(name)
        key = (name, *self.clamp_size(w, h))
        deadline = time.monotonic() + timeout
        with self._cv:
            self._wanted[key] = time.monotonic()
            fresh_after = time.monotonic() - 1.0 / MAX_FPS
            while True:
                fr = self._frames.get(key)
                if fr and fr[0] > newer_than and fr[1] >= fresh_after:
                    return fr[0], fr[2]
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError("camera frame not rendered in time")
                self._cv.wait(left)
                self._wanted[key] = time.monotonic()

    # ---- called from the simulation thread, with the robot lock held
    def render_due(self):
        now = time.monotonic()
        with self._cv:
            due = [k for k, t in self._wanted.items()
                   if now - t < 1.5 and (k not in self._frames or now - self._frames[k][1] >= 1.0 / MAX_FPS)]
            for k in [k for k, t in self._wanted.items() if now - t > 10.0]:
                self._wanted.pop(k, None)
                self._frames.pop(k, None)
        if not due:
            return
        out = {}
        for key in due:
            name, w, h = key
            ren = self._renderers.get((w, h))
            if ren is None:
                if len(self._renderers) >= 8:
                    self._renderers.pop(next(iter(self._renderers))).close()
                ren = self._renderers[(w, h)] = mujoco.Renderer(self.robot.model, h, w)
            ren.update_scene(self.robot.data, camera=self._camera(name))
            buf = io.BytesIO()
            Image.fromarray(ren.render()).save(buf, "JPEG", quality=82)
            out[key] = buf.getvalue()
        with self._cv:
            for key, jpg in out.items():
                self._seq += 1
                self._frames[key] = (self._seq, time.monotonic(), jpg)
            self._cv.notify_all()

    def _camera(self, name):
        if name in FIXED:
            return FIXED[name]
        c = self._cam
        if name == "free":
            f = self.free
            c.lookat[:] = f["lookat"]
            c.distance, c.azimuth, c.elevation = f["distance"], f["azimuth"], f["elevation"]
        else:
            side = name[-1]
            c.lookat[:] = self.robot.data.site_xpos[self.robot.arm[side]["site"]] + np.array([0.0, 0.05, -0.05])
            c.distance, c.azimuth, c.elevation = 0.42, 90.0, -89.9
        return c
