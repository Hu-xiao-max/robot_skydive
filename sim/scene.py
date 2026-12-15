"""Scene construction: a full 88-key piano with physically hinged keys, plus two UR10e arms
that each carry a Shadow Dexterous Hand.

World frame (metres): +X = toward the treble end of the keyboard (the player's right),
+Y = away from the player (toward the back of the keys), +Z = up.
"""
from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MENAGERIE = ROOT / "third_party" / "mujoco_menagerie"
UR10E_XML = MENAGERIE / "universal_robots_ur10e" / "ur10e.xml"
HAND_XML = {"L": MENAGERIE / "shadow_hand" / "left_hand.xml",
            "R": MENAGERIE / "shadow_hand" / "right_hand.xml"}
HAND_PREFIX = {"L": "lh_", "R": "rh_"}

# ----------------------------------------------------------------------------- piano geometry
KEY_TOP_Z = 0.74            # height of the white-key playing surface
WHITE_PITCH = 0.0235        # centre-to-centre spacing of white keys
WHITE_W, WHITE_LEN, WHITE_H = 0.0225, 0.150, 0.0225
BLACK_W, BLACK_LEN, BLACK_H = 0.0105, 0.095, 0.0200
BLACK_RISE = 0.0120         # black-key top above the white-key top
KEY_BACK_Y = WHITE_LEN      # visible keys span y in [0, 0.15]
HINGE_Y = 0.22              # balance pivot, hidden inside the case
KEY_DIP = 0.010             # travel at the front edge of a key
MIDI_LOW, MIDI_HIGH = 21, 108   # A0 .. C8
N_WHITE = 52
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def is_black(midi: int) -> bool:
    return midi % 12 in (1, 3, 6, 8, 10)


def note_name(midi: int) -> str:
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def key_table() -> list[dict]:
    """Static description of every key: name, pitch and where a fingertip should land."""
    keys, wi = [], 0
    for midi in range(MIDI_LOW, MIDI_HIGH + 1):
        black = is_black(midi)
        if black:
            x = (wi - N_WHITE / 2) * WHITE_PITCH            # on the gap between two white keys
            front_y, top_z, length, width = KEY_BACK_Y - BLACK_LEN, KEY_TOP_Z + BLACK_RISE, BLACK_LEN, BLACK_W
            press_y = front_y + 0.030
        else:
            x = (wi - N_WHITE / 2 + 0.5) * WHITE_PITCH
            front_y, top_z, length, width = 0.0, KEY_TOP_Z, WHITE_LEN, WHITE_W
            press_y = 0.030
            wi += 1
        lever = HINGE_Y - front_y
        keys.append(dict(
            midi=midi, name=note_name(midi), black=black, x=x, front_y=front_y, top_z=top_z,
            length=length, width=width, press_y=press_y, max_angle=KEY_DIP / lever,
            hz=440.0 * 2 ** ((midi - 69) / 12)))
    return keys


def _look_at(pos, target, up=(0, 0, 1)):
    """xyaxes (camera x and y axes) for a camera at `pos` looking at `target`."""
    pos, target, up = (np.asarray(v, float) for v in (pos, target, up))
    fwd = target - pos
    fwd /= np.linalg.norm(fwd)
    x = np.cross(fwd, up)
    x /= np.linalg.norm(x)
    y = np.cross(x, fwd)
    return np.concatenate([x, y])


def _axes(pos, target) -> str:
    return " ".join(f"{v:.4f}" for v in _look_at(pos, target))


def _piano_xml() -> str:
    keys = key_table()
    half_w = N_WHITE * WHITE_PITCH / 2
    out = []
    for k in keys:
        h = BLACK_H if k["black"] else WHITE_H
        cz = k["top_z"] - h / 2
        mat = "key_black" if k["black"] else "key_white"
        cy = k["front_y"] + k["length"] / 2 - HINGE_Y
        marker = ""
        if k["midi"] % 12 == 0:   # a sticker on every C; middle C is red
            rgba = "0.9 0.1 0.1 1" if k["midi"] == 60 else "0.25 0.45 0.85 1"
            marker = (f'<geom type="cylinder" size="0.006 0.0004" pos="0 {0.132 - HINGE_Y:.4f} {h / 2 + 0.0002:.4f}" '
                      f'rgba="{rgba}" contype="0" conaffinity="0" mass="0"/>')
        out.append(f'''
      <body name="key_{k["midi"]}" pos="{k["x"]:.5f} {HINGE_Y} {cz:.5f}" gravcomp="1">
        <joint name="key_{k["midi"]}" type="hinge" axis="1 0 0" range="0 {k["max_angle"]:.5f}"
               stiffness="2" springref="-0.02" damping="0.08" armature="0.001"/>
        <geom name="key_{k["midi"]}" type="box" size="{k["width"] / 2:.5f} {k["length"] / 2:.5f} {h / 2:.5f}"
              pos="0 {cy:.5f} 0" material="{mat}" mass="0.03" contype="0" conaffinity="1" friction="0.9 0.005 0.0001"/>
        {marker}
      </body>''')
    bed_top = KEY_TOP_Z - WHITE_H - KEY_DIP - 0.003
    case_w = half_w + 0.05
    return f'''
<mujoco model="dual_ur10e_shadow_piano">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <size memory="64M"/>
  <visual>
    <global offwidth="1280" offheight="720" azimuth="140" elevation="-25"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.5 0.5 0.5" specular="0.1 0.1 0.1"/>
    <quality shadowsize="4096"/>
    <map znear="0.01" zfar="30"/>
  </visual>
  <statistic center="0 0 0.8" extent="1.6"/>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.82 0.86 0.92" rgb2="0.45 0.52 0.62" width="256" height="1536"/>
    <texture name="floor" type="2d" builtin="checker" rgb1="0.62 0.64 0.67" rgb2="0.56 0.58 0.61" width="256" height="256"/>
    <material name="floor" texture="floor" texrepeat="12 12" reflectance="0.05"/>
    <material name="key_white" rgba="0.96 0.95 0.91 1" specular="0.4" shininess="0.6"/>
    <material name="key_black" rgba="0.05 0.05 0.06 1" specular="0.5" shininess="0.7"/>
    <material name="key_white_on" rgba="0.35 0.85 0.45 1" specular="0.4" shininess="0.6"/>
    <material name="key_black_on" rgba="0.10 0.55 0.22 1" specular="0.5" shininess="0.7"/>
    <material name="case" rgba="0.07 0.07 0.08 1" specular="0.6" shininess="0.8"/>
    <material name="felt" rgba="0.55 0.08 0.10 1"/>
    <material name="steel" rgba="0.35 0.37 0.40 1" specular="0.4"/>
  </asset>
  <default>
    <default class="static"><geom contype="0" conaffinity="1"/></default>
  </default>
  <worldbody>
    <light name="key" pos="0.6 -1.2 3.0" dir="-0.2 0.4 -1" diffuse="0.6 0.6 0.6" specular="0.2 0.2 0.2" castshadow="true"/>
    <light name="fill" pos="-1.5 0.8 2.5" dir="0.5 -0.3 -1" diffuse="0.3 0.3 0.3" specular="0 0 0" castshadow="false"/>
    <geom name="floor" class="static" type="plane" size="6 6 0.05" material="floor"/>

    <body name="piano">
      <geom name="keybed" class="static" type="box" material="case"
            size="{case_w:.4f} {(KEY_BACK_Y + 0.02) / 2:.4f} {(bed_top - (KEY_TOP_Z - 0.12)) / 2:.4f}"
            pos="0 {(KEY_BACK_Y - 0.02) / 2:.4f} {(bed_top + KEY_TOP_Z - 0.12) / 2:.4f}"/>
      <geom name="case" class="static" type="box" material="case" size="{case_w:.4f} 0.16 0.125"
            pos="0 {KEY_BACK_Y + 0.16 + 0.001:.4f} {KEY_TOP_Z - 0.12 + 0.125:.4f}"/>
      <geom name="felt" type="box" material="felt" size="{half_w:.4f} 0.002 0.004" contype="0" conaffinity="0"
            pos="0 {KEY_BACK_Y - 0.001:.4f} {KEY_TOP_Z + 0.016:.4f}"/>
      <geom name="cheek_l" class="static" type="box" material="case" size="0.0235 {(KEY_BACK_Y + 0.02) / 2:.4f} 0.07"
            pos="{-half_w - 0.0265:.4f} {(KEY_BACK_Y - 0.02) / 2:.4f} {KEY_TOP_Z - 0.05:.4f}"/>
      <geom name="cheek_r" class="static" type="box" material="case" size="0.0235 {(KEY_BACK_Y + 0.02) / 2:.4f} 0.07"
            pos="{half_w + 0.0265:.4f} {(KEY_BACK_Y - 0.02) / 2:.4f} {KEY_TOP_Z - 0.05:.4f}"/>
      <geom name="leg_l" class="static" type="box" material="steel" size="0.02 0.14 {(KEY_TOP_Z - 0.12) / 2:.4f}"
            pos="{-half_w:.4f} 0.2 {(KEY_TOP_Z - 0.12) / 2:.4f}"/>
      <geom name="leg_r" class="static" type="box" material="steel" size="0.02 0.14 {(KEY_TOP_Z - 0.12) / 2:.4f}"
            pos="{half_w:.4f} 0.2 {(KEY_TOP_Z - 0.12) / 2:.4f}"/>
      {"".join(out)}
    </body>

    <camera name="overview" pos="1.05 0.95 1.95" xyaxes="{_axes((1.05, 0.95, 1.95), (0.0, -0.28, 0.80))}" fovy="42"/>
    <camera name="top" pos="0 -0.12 2.55" xyaxes="1 0 0 0 1 0" fovy="25"/>
    <camera name="front" pos="0 1.55 1.12" xyaxes="-1 0 0 0 -0.22 0.975" fovy="44"/>
  </worldbody>
</mujoco>'''


# ----------------------------------------------------------------------------- robots
BASE_POS = {"L": (-0.42, -1.10, 0.60), "R": (0.42, -1.10, 0.60)}
BASE_YAW = {"L": math.pi / 2, "R": math.pi / 2}
ARM_JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
              "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
ARM_ACTUATORS = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]
HAND_ACTUATORS = ["WRJ2", "WRJ1", "THJ5", "THJ4", "THJ3", "THJ2", "THJ1",
                  "FFJ4", "FFJ3", "FFJ0", "MFJ4", "MFJ3", "MFJ0",
                  "RFJ4", "RFJ3", "RFJ0", "LFJ5", "LFJ4", "LFJ3", "LFJ0"]
FINGERS = {"thumb": "th", "index": "ff", "middle": "mf", "ring": "rf", "pinky": "lf"}


def build_spec() -> mujoco.MjSpec:
    root = mujoco.MjSpec.from_string(_piano_xml())
    for side in ("L", "R"):
        arm = mujoco.MjSpec.from_file(str(UR10E_XML))
        hand = mujoco.MjSpec.from_file(str(HAND_XML[side]))
        hp = HAND_PREFIX[side]
        for spec in (arm, hand):
            for key in list(spec.keys):
                spec.delete(key)
        # Mount the Shadow forearm straight onto the UR tool flange (forearm axis = flange normal).
        forearm = hand.body(hp + "forearm")
        forearm.pos = [0, 0, 0]
        forearm.quat = [1, 0, 0, 0]
        palm = hand.body(hp + "palm")
        # End-effector frame: where the palm sits when the hand's own two wrist joints are at zero.
        # It is fixed to the rigid forearm (not to the palm), so the arm controller never fights the
        # compliant Shadow wrist. In the playing pose its axes line up with the world:
        # x = toward the treble, y = along the fingers, z = out of the back of the hand.
        forearm.add_site(name="ee", pos=[0.01, 0, 0.29701], size=[0.004, 0.004, 0.004],
                         xyaxes=[0, -1, 0, 0, 0, 1], rgba=[1, 0.3, 0.1, 0.0], group=4)
        # Wrist camera: rides on the palm, sits above the back of the hand, looks down the fingers.
        cam_pos, cam_tgt = np.array([0, 0.11, -0.07]), np.array([0, -0.03, 0.15])
        palm.add_camera(name="wrist_cam", pos=cam_pos, xyaxes=_look_at(cam_pos, cam_tgt, up=(0, 1, 0)), fovy=75)
        # Fingertip reference points: the spot on each distal link that meets the key in the playing pose.
        thumb_x = 0.0072 if side == "R" else -0.0072
        for body, tip, pos in (("ffdistal", "ff", (0, 0.002, 0.031)), ("mfdistal", "mf", (0, 0.002, 0.031)),
                               ("rfdistal", "rf", (0, 0.002, 0.031)), ("lfdistal", "lf", (0, 0.002, 0.031)),
                               ("thdistal", "th", (thumb_x, 0.0060, 0.0309))):
            hand.body(hp + body).add_site(name=f"tip_{tip}", pos=list(pos), size=[0.003, 0.003, 0.003],
                                          rgba=[0.1, 0.9, 0.3, 0.0], group=4)
        # On the real hand the two outer finger joints are mechanically coupled (one tendon drives
        # both). The Menagerie model only constrains their sum, so they slowly drift apart; tie them.
        for f in ("FF", "MF", "RF", "LF"):
            eq = hand.add_equality(name=f"{hp}{f}J1_J2", type=mujoco.mjtEq.mjEQ_JOINT, objtype=mujoco.mjtObj.mjOBJ_JOINT,
                                   name1=f"{hp}{f}J1", name2=f"{hp}{f}J2")
            eq.data[:5] = [0, 1, 0, 0, 0]
        arm.option.cone, arm.option.impratio = hand.option.cone, hand.option.impratio
        arm.attach(hand, prefix="hand_", site=arm.site("attachment_site"))
        x, y, z = BASE_POS[side]
        root.worldbody.add_geom(name=f"pedestal_{side}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.11, 0.11, z / 2],
                                pos=[x, y, z / 2], material="steel", contype=0, conaffinity=1)
        frame = root.worldbody.add_frame(pos=[x, y, z], quat=[math.cos(BASE_YAW[side] / 2), 0, 0, math.sin(BASE_YAW[side] / 2)])
        arm.option.cone, arm.option.impratio = root.option.cone, root.option.impratio
        root.attach(arm, prefix=f"{side}_", frame=frame)
    return root


def build_model() -> mujoco.MjModel:
    return build_spec().compile()


if __name__ == "__main__":
    m = build_model()
    print("nq", m.nq, "nv", m.nv, "nu", m.nu, "nbody", m.nbody, "ngeom", m.ngeom, "ncam", m.ncam)
