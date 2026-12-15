"""Physics, control and sensing for the dual-arm piano robot.

Everything here runs on the thread that owns the simulation. Other threads talk to it through the
public methods, which take `self.lock` for the short time they need.
"""
from __future__ import annotations

import collections
import math
import threading

import mujoco
import numpy as np

from . import scene

SIDES = ("L", "R")
CONTROL_DECIMATION = 2          # arm controller runs every 2 physics steps (250 Hz)

# Hand posture used for playing: fingers curled so that all five fingertips sit at one height,
# thumb bent beside the index finger. (The Shadow thumb is short: its tip rests ~3.5 cm nearer
# the player than the other fingertips, about 1 cm in from the front edge of its key.)
_F3, _F0 = 0.30, 1.90
READY_POSE = {
    "WRJ2": 0.0, "WRJ1": 0.0,
    "THJ5": 0.217, "THJ4": 0.572, "THJ3": 0.194, "THJ2": -0.178, "THJ1": 1.188,
    # the small J4 (spread) angles widen the fingertip spacing from 22 mm to the 23.5 mm key pitch
    "FFJ4": -0.0657, "FFJ3": _F3, "FFJ0": _F0,
    "MFJ4": -0.0219, "MFJ3": _F3, "MFJ0": _F0,
    "RFJ4": -0.0219, "RFJ3": _F3, "RFJ0": _F0,
    "LFJ5": 0.0, "LFJ4": -0.0657, "LFJ3": _F3, "LFJ0": _F0,
}
OPEN_POSE = {k: 0.0 for k in READY_POSE}
FIST_POSE = {**OPEN_POSE, "THJ5": 0.6, "THJ4": 1.1, "THJ2": 0.5, "THJ1": 0.9,
             "FFJ3": 1.4, "FFJ0": 2.6, "MFJ3": 1.4, "MFJ0": 2.6, "RFJ3": 1.4, "RFJ0": 2.6, "LFJ3": 1.4, "LFJ0": 2.6}
PRESETS = {"ready": READY_POSE, "open": OPEN_POSE, "fist": FIST_POSE}

# Per-finger key stroke: joint offsets (rad) added to the ready pose at flex = 1. They were solved
# from the hand kinematics so that the fingertip travels straight down (knuckle flexes while the
# finger uncurls) instead of swinging back toward the player, by about 26 mm.
STROKE = {
    "thumb": {"THJ5": 0.204, "THJ4": 0.332, "THJ3": -0.158, "THJ2": 0.032, "THJ1": -1.008},
    "index": {"FFJ3": 0.566, "FFJ0": -1.067}, "middle": {"MFJ3": 0.566, "MFJ0": -1.067},
    "ring": {"RFJ3": 0.566, "RFJ0": -1.067}, "pinky": {"LFJ3": 0.566, "LFJ0": -1.067},
}
# Negative flex lifts a finger clear of the keys (flex = -1: fingertip ~12 mm higher).
LIFT = {
    "thumb": {n: -0.5 * v for n, v in STROKE["thumb"].items()},
    "index": {"FFJ3": -0.35}, "middle": {"MFJ3": -0.35}, "ring": {"RFJ3": -0.35}, "pinky": {"LFJ3": -0.35},
}
FINGER_TIP = {"thumb": "th", "index": "ff", "middle": "mf", "ring": "rf", "pinky": "lf"}
FINGER_SPEED = 10.0             # default slew rate of hand joint targets, rad/s

# Arm seeds for the inverse kinematics (elbow-up, mirror-symmetric).
# In this branch each UR wrist sits on the outer side of its hand, so the two arms never cross.
ARM_SEED = {"L": [0.006, -2.341, -1.928, 1.127, 1.565, 1.571],
            "R": [3.136, -0.800, 1.928, 2.014, -1.565, 1.571]}
HOME_EE = {"L": (-8 * scene.WHITE_PITCH, -0.036, scene.KEY_TOP_Z + 0.0745),    # pinky C3 ... thumb G3
           "R": (0.0, -0.036, scene.KEY_TOP_Z + 0.0745)}                         # thumb C4 ... pinky G4
WORKSPACE = {"x": (-0.80, 0.80), "y": (-0.40, 0.14), "z": (scene.KEY_TOP_Z + 0.030, scene.KEY_TOP_Z + 0.50)}
LIN_SPEED, ANG_SPEED = 0.25, 1.5       # default end-effector speed limits (m/s, rad/s)


def rot_from_rxyz(rx, ry, rz):
    """Fixed-axis XYZ angles (radians) -> rotation matrix: R = Rz(rz) Ry(ry) Rx(rx)."""
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    return np.array([[cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
                     [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
                     [-sy, cy * sx, cy * cx]])


def rxyz_from_rot(R):
    ry = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    if abs(R[2, 0]) < 0.999999:
        return math.atan2(R[2, 1], R[2, 2]), ry, math.atan2(R[1, 0], R[0, 0])
    return 0.0, ry, math.atan2(-R[0, 1], R[1, 1])


def _rotvec(R_err):
    """Rotation vector (axis * angle) of a rotation matrix."""
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R_err.flatten())
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def _rot_of(v):
    q = np.zeros(4)
    ang = np.linalg.norm(v)
    if ang < 1e-12:
        return np.eye(3)
    mujoco.mju_axisAngle2Quat(q, v / ang, ang)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


class PianoRobot:
    def __init__(self):
        self.model = scene.build_model()
        self.data = mujoco.MjData(self.model)
        self.kin = mujoco.MjData(self.model)     # scratch copy used only for arm kinematics
        self.lock = threading.RLock()
        self.keys = scene.key_table()
        m = self.model
        self.dt = m.opt.timestep

        # ---- piano indices
        self.key_qadr = np.array([m.jnt_qposadr[m.joint(f"key_{k['midi']}").id] for k in self.keys])
        self.key_vadr = np.array([m.jnt_dofadr[m.joint(f"key_{k['midi']}").id] for k in self.keys])
        self.key_geom = np.array([m.geom(f"key_{k['midi']}").id for k in self.keys])
        self.key_max = np.array([k["max_angle"] for k in self.keys])
        self.key_lever = np.array([scene.HINGE_Y - k["front_y"] for k in self.keys])
        self.key_black = np.array([k["black"] for k in self.keys])
        self.key_down = np.zeros(len(self.keys), bool)
        self.key_peak_v = np.zeros(len(self.keys))
        self.mat = {n: m.material(n).id for n in ("key_white", "key_black", "key_white_on", "key_black_on")}
        self.white_x0 = -scene.N_WHITE / 2 * scene.WHITE_PITCH
        self.white_keys = [i for i, k in enumerate(self.keys) if not k["black"]]
        self.black_by_x = {round(k["x"], 5): i for i, k in enumerate(self.keys) if k["black"]}

        # ---- robot indices
        self.arm, self.hand = {}, {}
        for s in SIDES:
            hp = f"{s}_hand_{scene.HAND_PREFIX[s]}"
            jids = [m.joint(f"{s}_{n}").id for n in scene.ARM_JOINTS]
            self.arm[s] = dict(
                qadr=np.array([m.jnt_qposadr[j] for j in jids]), vadr=np.array([m.jnt_dofadr[j] for j in jids]),
                act=np.array([m.actuator(f"{s}_{n}").id for n in scene.ARM_ACTUATORS]),
                lo=np.array([m.jnt_range[j, 0] for j in jids]), hi=np.array([m.jnt_range[j, 1] for j in jids]),
                site=m.site(f"{s}_hand_ee").id,
                # the UR joint servos are PD loops: force = kp * (ctrl - q) - kv * qdot
                lag=np.array([-m.actuator_biasprm[m.actuator(f"{s}_{n}").id, 2] / m.actuator_gainprm[m.actuator(f"{s}_{n}").id, 0]
                              for n in scene.ARM_ACTUATORS]),
                q_des=np.zeros(6), goal_pos=np.zeros(3), goal_R=np.eye(3), ref_pos=np.zeros(3), ref_R=np.eye(3),
                lin_speed=LIN_SPEED, ang_speed=ANG_SPEED, home_q=np.zeros(6))
            act = {n: m.actuator(hp + "A_" + n).id for n in scene.HAND_ACTUATORS}
            # every dof below the UR flange, for reading joint angles back
            readback = {}
            for n in scene.HAND_ACTUATORS:
                if n.endswith("J0"):
                    readback[n] = [m.jnt_qposadr[m.joint(hp + n[:2] + j).id] for j in ("J2", "J1")]
                else:
                    readback[n] = [m.jnt_qposadr[m.joint(hp + n).id]]
            self.hand[s] = dict(
                act=act, readback=readback,
                lo={n: float(m.actuator_ctrlrange[i, 0]) for n, i in act.items()},
                hi={n: float(m.actuator_ctrlrange[i, 1]) for n, i in act.items()},
                base=dict(READY_POSE),                 # posture commanded by presets / joint commands
                flex={f: 0.0 for f in STROKE},         # per-finger key stroke, 0 = up, 1 = fully down
                goal=dict(READY_POSE), speed=FINGER_SPEED,
                tips={f: m.site(f"{s}_hand_tip_{t}").id for f, t in FINGER_TIP.items()},
                palm=m.body(hp + "palm").id)
        # every robot dof (arms and hands) gets gravity compensation; the piano keys do not
        self.robot_dofs = np.array([i for i in range(m.nv) if i not in set(self.key_vadr.tolist())])
        self._jacp = np.zeros((3, m.nv))
        self._jacr = np.zeros((3, m.nv))
        self._timers = []                       # (sim_time, callable)
        self.events = collections.deque(maxlen=2000)
        self.event_seq = 0
        self.event_cv = threading.Condition()
        self.steps = 0
        self.reset()

    # ------------------------------------------------------------------ setup
    def _solve_ik(self, s, pos, R, seed):
        a, d, m = self.arm[s], self.data, self.model
        d.qpos[a["qadr"]] = seed
        for _ in range(300):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            Rc = d.site_xmat[a["site"]].reshape(3, 3)
            e = np.concatenate([pos - d.site_xpos[a["site"]], _rotvec(R @ Rc.T)])
            if np.linalg.norm(e) < 1e-9:
                break
            mujoco.mj_jacSite(m, d, self._jacp, self._jacr, a["site"])
            J = np.vstack([self._jacp[:, a["vadr"]], self._jacr[:, a["vadr"]]])
            d.qpos[a["qadr"]] += np.clip(J.T @ np.linalg.solve(J @ J.T + 1e-5 * np.eye(6), e), -0.3, 0.3)
        return d.qpos[a["qadr"]].copy()

    def reset(self):
        with self.lock:
            m, d = self.model, self.data
            mujoco.mj_resetData(m, d)
            self._timers.clear()
            for s in SIDES:
                h, a = self.hand[s], self.arm[s]
                h["base"], h["goal"], h["speed"] = dict(READY_POSE), dict(READY_POSE), FINGER_SPEED
                h["flex"] = {f: 0.0 for f in STROKE}
                for n, v in READY_POSE.items():
                    adr = h["readback"][n]
                    for q in adr:
                        d.qpos[q] = v / len(adr)
                    d.ctrl[h["act"][n]] = v
                pos = np.array(HOME_EE[s])
                a["home_q"] = self._solve_ik(s, pos, np.eye(3), ARM_SEED[s])
                a["q_des"] = a["home_q"].copy()
                d.ctrl[a["act"]] = a["q_des"]
                a["goal_pos"], a["ref_pos"] = pos.copy(), pos.copy()
                a["goal_R"], a["ref_R"] = np.eye(3), np.eye(3)
                a["lin_speed"], a["ang_speed"] = LIN_SPEED, ANG_SPEED
            mujoco.mj_forward(m, d)
            self.key_down[:] = False
            self._paint_keys()
            self._emit({"type": "reset"})

    # ------------------------------------------------------------------ stepping
    def step(self, n=1):
        m, d = self.model, self.data
        for _ in range(n):
            if self.steps % CONTROL_DECIMATION == 0:
                self._control(self.dt * CONTROL_DECIMATION)
            # gravity / Coriolis compensation, as the robots' own joint controllers do
            d.qfrc_applied[self.robot_dofs] = d.qfrc_bias[self.robot_dofs]
            mujoco.mj_step(m, d)
            self.steps += 1
            self._scan_keys()
            if self._timers and self._timers[0][0] <= d.time:
                due = [t for t in self._timers if t[0] <= d.time]
                self._timers = [t for t in self._timers if t[0] > d.time]
                for _, fn in due:
                    fn()

    def _control(self, dt):
        m, d, k = self.model, self.data, self.kin
        # Forward kinematics of the *commanded* arm joints. The end-effector frame is rigid with the
        # arm, so planning on the commanded joints keeps the arm dynamics out of the IK loop
        # (closing it on the measured pose made the arm overshoot after every move).
        for s in SIDES:
            k.qpos[self.arm[s]["qadr"]] = self.arm[s]["q_des"]
        mujoco.mj_kinematics(m, k)
        mujoco.mj_comPos(m, k)
        for s in SIDES:
            a = self.arm[s]
            # 1) slew the reference pose toward the goal at the commanded speed
            dp = a["goal_pos"] - a["ref_pos"]
            dist = np.linalg.norm(dp)
            a["ref_pos"] = a["goal_pos"].copy() if dist <= a["lin_speed"] * dt else a["ref_pos"] + dp / dist * a["lin_speed"] * dt
            rv = _rotvec(a["goal_R"] @ a["ref_R"].T)
            ang = np.linalg.norm(rv)
            a["ref_R"] = a["goal_R"].copy() if ang <= a["ang_speed"] * dt else _rot_of(rv / ang * a["ang_speed"] * dt) @ a["ref_R"]
            # 2) resolved-rate inverse kinematics (damped least squares) toward the reference
            Rc = k.site_xmat[a["site"]].reshape(3, 3)
            err = np.concatenate([a["ref_pos"] - k.site_xpos[a["site"]], _rotvec(a["ref_R"] @ Rc.T)])
            twist = np.concatenate([np.clip(40.0 * err[:3], -1.0, 1.0), np.clip(40.0 * err[3:], -4.0, 4.0)])
            mujoco.mj_jacSite(m, k, self._jacp, self._jacr, a["site"])
            J = np.vstack([self._jacp[:, a["vadr"]], self._jacr[:, a["vadr"]]])
            dq = np.clip(J.T @ np.linalg.solve(J @ J.T + 4e-4 * np.eye(6), twist), -2.0, 2.0)
            # 3) integrate into joint targets; stay near the measured joints so that a blocked arm
            #    pushes with bounded force instead of winding up
            q = d.qpos[a["qadr"]]
            a["q_des"] = np.clip(np.clip(a["q_des"] + dq * dt, q - 0.08, q + 0.08), a["lo"], a["hi"])
            # velocity feed-forward cancels the servo's tracking lag
            d.ctrl[a["act"]] = a["q_des"] + a["lag"] * dq

            h = self.hand[s]
            step = h["speed"] * dt
            for n, i in h["act"].items():
                cur, goal = d.ctrl[i], h["goal"][n]
                d.ctrl[i] = goal if abs(goal - cur) <= step else cur + math.copysign(step, goal - cur)

    def _scan_keys(self):
        d = self.data
        frac = d.qpos[self.key_qadr] / self.key_max
        vel = d.qvel[self.key_vadr] * self.key_lever           # front-edge speed, m/s
        moving = (frac > 0.08) & ~self.key_down
        self.key_peak_v = np.where(moving, np.maximum(self.key_peak_v, vel), 0.0 * self.key_peak_v + np.where(self.key_down, self.key_peak_v, 0.0))
        on = np.nonzero((frac >= 0.60) & ~self.key_down)[0]
        off = np.nonzero((frac <= 0.35) & self.key_down)[0]
        if len(on) == 0 and len(off) == 0:
            return
        for i in on:
            self.key_down[i] = True
            k = self.keys[i]
            v = float(max(self.key_peak_v[i], vel[i], 0.0))
            midi_vel = int(np.clip(30 + 190 * v, 25, 127))
            self._emit({"type": "key_on", "midi": k["midi"], "name": k["name"], "hz": round(k["hz"], 3),
                        "velocity": midi_vel, "key_speed": round(v, 3)})
        for i in off:
            self.key_down[i] = False
            self.key_peak_v[i] = 0.0
            k = self.keys[i]
            self._emit({"type": "key_off", "midi": k["midi"], "name": k["name"]})
        self._paint_keys()

    def _paint_keys(self):
        on_w, on_b, w, b = self.mat["key_white_on"], self.mat["key_black_on"], self.mat["key_white"], self.mat["key_black"]
        self.model.geom_matid[self.key_geom] = np.where(self.key_down, np.where(self.key_black, on_b, on_w),
                                                        np.where(self.key_black, b, w))

    def _emit(self, ev):
        with self.event_cv:
            self.event_seq += 1
            ev["seq"] = self.event_seq
            ev["t"] = round(float(self.data.time), 3)
            self.events.append(ev)
            self.event_cv.notify_all()

    def _after(self, delay, fn):
        self._timers.append((self.data.time + delay, fn))
        self._timers.sort(key=lambda t: t[0])

    # ------------------------------------------------------------------ commands
    def move_arm(self, s, *, pos=None, dpos=None, rot=None, drot=None, lin_speed=None, ang_speed=None):
        """pos/dpos in metres (world frame); rot/drot as fixed-axis XYZ angles in radians."""
        with self.lock:
            a = self.arm[s]
            p = a["goal_pos"].copy() if pos is None else np.array([a["goal_pos"][i] if v is None else v for i, v in enumerate(pos)], float)
            if dpos is not None:
                p = p + np.asarray(dpos, float)
            clipped = False
            for i, ax in enumerate("xyz"):
                lo, hi = WORKSPACE[ax]
                if p[i] < lo - 1e-9 or p[i] > hi + 1e-9:
                    clipped = True
                p[i] = min(max(p[i], lo), hi)
            R = a["goal_R"]
            if rot is not None:
                cur = rxyz_from_rot(R)
                R = rot_from_rxyz(*[cur[i] if v is None else v for i, v in enumerate(rot)])
            if drot is not None:
                R = rot_from_rxyz(*drot) @ R
            a["goal_pos"], a["goal_R"] = p, R
            if lin_speed:
                a["lin_speed"] = float(min(max(lin_speed, 0.005), 1.0))
            if ang_speed:
                a["ang_speed"] = float(min(max(ang_speed, 0.02), 4.0))
            return {"clipped_to_workspace": clipped}

    def stop_arm(self, s):
        with self.lock:
            a = self.arm[s]
            a["goal_pos"], a["goal_R"] = a["ref_pos"].copy(), a["ref_R"].copy()

    def _refresh_hand_goal(self, s):
        h = self.hand[s]
        goal = dict(h["base"])
        for f, stroke in STROKE.items():
            flex = h["flex"][f]
            for n, dv in (stroke if flex >= 0 else LIFT[f]).items():
                goal[n] += abs(flex) * dv
        h["goal"] = {n: min(max(v, h["lo"][n]), h["hi"][n]) for n, v in goal.items()}

    def set_hand_joints(self, s, targets, speed=None):
        with self.lock:
            h = self.hand[s]
            bad = [n for n in targets if n not in h["act"]]
            if bad:
                raise ValueError(f"unknown hand joints {bad}; valid: {scene.HAND_ACTUATORS}")
            for n, v in targets.items():
                h["base"][n] = min(max(float(v), h["lo"][n]), h["hi"][n])
            if speed:
                h["speed"] = float(min(max(speed, 0.1), 30.0))
            self._refresh_hand_goal(s)

    def set_hand_preset(self, s, name):
        if name not in PRESETS:
            raise ValueError(f"unknown preset {name!r}; valid: {list(PRESETS)}")
        with self.lock:
            self.hand[s]["base"] = dict(PRESETS[name])
            self.hand[s]["flex"] = {f: 0.0 for f in STROKE}
            self._refresh_hand_goal(s)

    def set_finger(self, s, finger, flex, speed=None):
        if finger not in STROKE:
            raise ValueError(f"unknown finger {finger!r}; valid: {list(STROKE)}")
        with self.lock:
            h = self.hand[s]
            h["flex"][finger] = float(min(max(flex, -1.0), 1.3))
            if speed:
                h["speed"] = float(min(max(speed, 0.1), 30.0))
            self._refresh_hand_goal(s)

    def tap_finger(self, s, finger, duration=0.25, flex=1.0, speed=None):
        with self.lock:
            self.set_finger(s, finger, flex, speed)
            self._after(max(0.03, float(duration)), lambda: self.set_finger(s, finger, 0.0))

    # ------------------------------------------------------------------ sensing
    def key_under(self, x, y):
        """Index of the key whose top surface lies under world point (x, y), or None."""
        if not (0.0 <= y <= scene.KEY_BACK_Y):
            return None
        if y >= scene.KEY_BACK_Y - scene.BLACK_LEN:
            bx = round(round((x - self.white_x0) / scene.WHITE_PITCH) * scene.WHITE_PITCH + self.white_x0, 5)
            i = self.black_by_x.get(bx)
            if i is not None and abs(x - bx) <= scene.BLACK_W / 2:
                return i
        wi = math.floor((x - self.white_x0) / scene.WHITE_PITCH)
        return self.white_keys[wi] if 0 <= wi < scene.N_WHITE else None

    def arm_settled(self, s, tol_pos=0.0015, tol_rot=0.01, tol_speed=0.004):
        """True once the end effector is at its goal *and* has stopped moving."""
        a, d = self.arm[s], self.data
        Rc = d.site_xmat[a["site"]].reshape(3, 3)
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, d, mujoco.mjtObj.mjOBJ_SITE, a["site"], vel, 0)
        return bool(np.linalg.norm(a["goal_pos"] - d.site_xpos[a["site"]]) < tol_pos
                    and np.linalg.norm(_rotvec(a["goal_R"] @ Rc.T)) < tol_rot
                    and np.linalg.norm(vel[3:]) < tol_speed and np.linalg.norm(vel[:3]) < 0.03)

    def state(self):
        with self.lock:
            d = self.data
            out = {"time": round(float(d.time), 3), "arms": {}, "hands": {},
                   "keys_down": [self.keys[i]["name"] for i in np.nonzero(self.key_down)[0]]}
            for s in SIDES:
                a, h = self.arm[s], self.hand[s]
                Rc = d.site_xmat[a["site"]].reshape(3, 3)
                deg = lambda R: [round(math.degrees(v), 2) for v in rxyz_from_rot(R)]
                out["arms"][s] = {
                    "ee_pos": [round(float(v), 4) for v in d.site_xpos[a["site"]]], "ee_rot_deg": deg(Rc),
                    "goal_pos": [round(float(v), 4) for v in a["goal_pos"]], "goal_rot_deg": deg(a["goal_R"]),
                    "moving": not self.arm_settled(s),
                    "joints": dict(zip(scene.ARM_JOINTS, [round(float(v), 4) for v in d.qpos[a["qadr"]]])),
                }
                fingers = {}
                for f, sid in h["tips"].items():
                    p = d.site_xpos[sid]
                    ki = self.key_under(p[0], p[1])
                    fingers[f] = {"tip": [round(float(v), 4) for v in p], "flex": round(h["flex"][f], 3),
                                  "over_key": None if ki is None else self.keys[ki]["name"],
                                  "height_mm": None if ki is None else round(float(p[2] - self.keys[ki]["top_z"]) * 1000, 1)}
                out["hands"][s] = {
                    "joints": {n: round(float(sum(d.qpos[q] for q in adr)), 4) for n, adr in h["readback"].items()},
                    "targets": {n: round(float(v), 4) for n, v in h["goal"].items()},
                    "fingers": fingers,
                }
            return out

    def info(self):
        h = self.hand["R"]
        return {
            "frame": "world, metres: +x toward the treble (player's right), +y away from the player, +z up",
            "ee": "palm frame of each Shadow Hand (taken with the hand's own wrist joints at zero); rotation is fixed-axis XYZ in degrees, all zero = palm down, fingers along +y",
            "workspace": WORKSPACE, "home_ee": {s: list(HOME_EE[s]) for s in SIDES},
            "arm_joints": scene.ARM_JOINTS,
            "hand_joints": {n: [round(h["lo"][n], 4), round(h["hi"][n], 4)] for n in scene.HAND_ACTUATORS},
            "fingers": list(STROKE), "presets": {k: v for k, v in PRESETS.items()},
            "piano": {"key_top_z": scene.KEY_TOP_Z, "black_key_top_z": scene.KEY_TOP_Z + scene.BLACK_RISE,
                      "white_key_pitch": scene.WHITE_PITCH, "key_dip": scene.KEY_DIP,
                      "keys": [{"name": k["name"], "midi": k["midi"], "hz": round(k["hz"], 3), "black": k["black"],
                                "x": round(k["x"], 5), "press_y": round(k["press_y"], 4), "top_z": round(k["top_z"], 4)}
                               for k in self.keys]},
        }
