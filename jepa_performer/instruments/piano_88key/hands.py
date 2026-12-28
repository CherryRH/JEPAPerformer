"""Unified Shadow-Isomorphic 22-DoF Dexterous Hand Backends for 88-Key Concert Piano.

Provides a clean, pluggable hand abstraction so exploration can iterate rapidly on the
lightweight capsule-based `bio22` hand (~950 steps/s, zero frontend changes) and later
migrate with ZERO algorithmic changes (and direct weight transfer!) to `shadow22`
(MuJoCo Menagerie Shadow Hand / RoboPianist-style mesh hand).

Standardized 22-DoF Action Ordering (shared 1:1 by `bio22` and `shadow22`):
  [0..4]   Wrist (5): wrist_x, wrist_y, wrist_z, wrist_roll, wrist_pitch
  [5..9]   Thumb (5): th_cmc_abd, th_cmc_flex, th_mcp_abd, th_mcp_flex, th_ip
  [10..12] Index (3): ff_mcp_abd, ff_mcp_flex, ff_pip
  [13..15] Middle(3): mf_mcp_abd, mf_mcp_flex, mf_pip
  [16..18] Ring  (3): rf_mcp_abd, rf_mcp_flex, rf_pip
  [19..21] Pinky (3): lf_mcp_abd, lf_mcp_flex, lf_pip

Standardized 136D Translation-Equivariant Observation Layout (E3 / P0-3 Markov completion):
  0..4    : wrist_q_equiv (5: wrist_x_local, y, z, roll, pitch)
  5..9    : wrist_v (5)
  10..26  : finger_q (17)
  27..43  : finger_v (17)
  44..48  : tip_heights (5)
  49..53  : tip_x_rel (5)
  54..58  : tip_y_rel (5)
  59..63  : forces_norm (5)
  64..78  : local_depths (15)
  79..93  : local_pressed (15)
  94..115 : prev_act_norm (22: last ctrl target normalized to [-1, 1], wrist_x as delta/0.022)
  116..130: local_key_vels (15: angular velocity / 6.0 clipped to [-1.5, 1.5])
  131..135: tip_z_vels (5: vertical fingertip velocity in m/s clipped to [-2.0, 2.0])
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

WHITE_PITCH = 0.0236
WRIST_ORIGIN_22 = (0.0, -0.154, 0.074)
WRIST_X_RANGE_22 = (-0.615, 0.615)
WRIST_Y_RANGE_22 = (-0.016, 0.088)

OBS_DIM_22 = 136
ACT_DIM_22 = 22

# Exact probe slice indices in the 136D observation vector
SLICE_WRIST_VEL = slice(5, 8)     # vx, vy, vz
SLICE_TIP_X_REL = slice(49, 54)   # 5 fingertip X offsets relative to wrist_x
SLICE_LOCAL_DEPTHS = slice(64, 79)
SLICE_LOCAL_PRESSED = slice(79, 94)
SLICE_PREV_ACT = slice(94, 116)
SLICE_LOCAL_KEY_VELS = slice(116, 131)
SLICE_TIP_Z_VELS = slice(131, 136)

WRIST_JOINT_NAMES_22 = (
    "j_wrist_x",
    "j_wrist_y",
    "j_wrist_z",
    "j_wrist_roll",
    "j_wrist_pitch",
)

FINGER_JOINT_NAMES_22 = (
    # Thumb (5-DoF, Shadow-isomorphic)
    "j_th_cmc_abd",
    "j_th_cmc_flex",
    "j_th_mcp_abd",
    "j_th_mcp_flex",
    "j_th_ip",
    # Index (3-DoF, with lateral abduction!)
    "j_ff_mcp_abd",
    "j_ff_mcp_flex",
    "j_ff_pip",
    # Middle (3-DoF, with lateral abduction!)
    "j_mf_mcp_abd",
    "j_mf_mcp_flex",
    "j_mf_pip",
    # Ring (3-DoF, with lateral abduction!)
    "j_rf_mcp_abd",
    "j_rf_mcp_flex",
    "j_rf_pip",
    # Pinky (3-DoF, with lateral abduction!)
    "j_lf_mcp_abd",
    "j_lf_mcp_flex",
    "j_lf_pip",
)

TIP_GEOM_NAMES_22 = ("g_f0_tip", "g_f1_tip", "g_f2_tip", "g_f3_tip", "g_f4_tip")
TIP_SITE_NAMES_22 = ("s_f0_tip", "s_f1_tip", "s_f2_tip", "s_f3_tip", "s_f4_tip")


@dataclass(frozen=True)
class FingerBio22Def:
    index: int
    prefix: str  # ff, mf, rf, lf
    name: str
    knuckle_local: tuple[float, float, float]
    l1: float
    l2: float
    r1: float
    r2: float
    r_tip: float
    abd_range: tuple[float, float]
    rest_mcp: float
    rest_pip: float
    strike_mcp: float
    strike_pip: float


FINGERS_4_BIO22: list[FingerBio22Def] = [
    FingerBio22Def(
        index=1, prefix="ff", name="index",
        knuckle_local=(-1 * WHITE_PITCH, 0.055, 0.000),
        l1=0.042, l2=0.040, r1=0.0060, r2=0.0054, r_tip=0.0056,
        abd_range=(-0.30, 0.30),
        rest_mcp=0.24, rest_pip=0.74, strike_mcp=0.72, strike_pip=0.68,
    ),
    FingerBio22Def(
        index=2, prefix="mf", name="middle",
        knuckle_local=(0.0, 0.059, 0.002),
        l1=0.045, l2=0.042, r1=0.0061, r2=0.0055, r_tip=0.0056,
        abd_range=(-0.28, 0.28),
        rest_mcp=0.25, rest_pip=0.75, strike_mcp=0.70, strike_pip=0.66,
    ),
    FingerBio22Def(
        index=3, prefix="rf", name="ring",
        knuckle_local=(1 * WHITE_PITCH, 0.055, 0.000),
        l1=0.042, l2=0.040, r1=0.0058, r2=0.0052, r_tip=0.0054,
        abd_range=(-0.28, 0.28),
        rest_mcp=0.24, rest_pip=0.74, strike_mcp=0.72, strike_pip=0.68,
    ),
    FingerBio22Def(
        index=4, prefix="lf", name="pinky",
        knuckle_local=(2 * WHITE_PITCH, 0.056, -0.005),
        l1=0.036, l2=0.035, r1=0.0053, r2=0.0048, r_tip=0.0050,
        abd_range=(-0.45, 0.22),
        rest_mcp=0.24, rest_pip=0.72, strike_mcp=0.78, strike_pip=0.66,
    ),
]


def get_rest_action_22(default_wrist_x: float) -> np.ndarray:
    """Neutral relaxed hover pose in 22-DoF actuator coordinates."""
    return np.array(
        [
            # Wrist: x, y, z, roll, pitch
            default_wrist_x, 0.0, 0.0, 0.0, 0.0,
            # Thumb: cmc_abd, cmc_flex, mcp_abd, mcp_flex, ip
            0.0, 0.14, 0.0, 0.16, 0.56,
            # Index, Middle, Ring, Pinky: (abd, mcp, pip) x 4
            0.0, 0.24, 0.74,
            0.0, 0.25, 0.75,
            0.0, 0.24, 0.74,
            0.0, 0.24, 0.72,
        ],
        dtype=np.float32,
    )


def decode_policy_action_22(raw_act: np.ndarray, cur_wrist_x: float, rest_action: np.ndarray) -> np.ndarray:
    """Map normalized policy action [-1, 1]^22 -> physical 22-DoF joint targets.

    Shared identically by `bio22` and future `shadow22`!
    """
    a = np.clip(raw_act, -1.0, 1.0)
    ctrl = rest_action.copy()

    # [0..4] Wrist: smooth x-delta, black-key y, lift z, roll, pitch
    ctrl[0] = float(np.clip(cur_wrist_x + a[0] * 0.022, -0.60, 0.60))
    ctrl[1] = float(np.clip(0.028 + a[1] * 0.046, -0.016, 0.086))
    ctrl[2] = float(np.clip(0.002 + a[2] * 0.022, -0.016, 0.036))
    ctrl[3] = float(a[3] * 0.20)
    ctrl[4] = float(a[4] * 0.16)

    # [5..9] Thumb (5-DoF Shadow-isomorphic: CMC abd/flex, MCP abd/flex, IP)
    # Calibrated so full flexion lands squarely on white/black keys without whipping off front edge (-75mm)
    ctrl[5] = float(np.clip(a[5] * 0.45, -0.22, 0.48))
    ctrl[6] = float(np.clip(0.10 + a[6] * 0.25, -0.20, 0.36))
    ctrl[7] = float(np.clip(a[7] * 0.22, -0.20, 0.25))
    ctrl[8] = float(np.clip(0.24 + a[8] * 0.42, -0.20, 0.66))
    ctrl[9] = float(np.clip(0.46 + a[9] * 0.34, 0.10, 0.85))

    # [10..21] Index, Middle, Ring, Pinky: (abd, mcp, pip)
    for k, f in enumerate(FINGERS_4_BIO22):
        base = 10 + 3 * k
        abd_lo, abd_hi = f.abd_range
        ctrl[base] = float(np.clip(a[base] * max(abs(abd_lo), abs(abd_hi)), abd_lo, abd_hi))
        mcp_mid = 0.5 * (f.rest_mcp + f.strike_mcp)
        mcp_span = 0.5 * (f.strike_mcp - f.rest_mcp) + 0.15
        ctrl[base + 1] = float(np.clip(mcp_mid + a[base + 1] * mcp_span, -0.25, 0.94))
        ctrl[base + 2] = float(np.clip(f.rest_pip + a[base + 2] * 0.30, 0.22, 1.25))

    return ctrl


def build_bio22_hand_xml() -> tuple[str, list[str]]:
    """Generate the Shadow-isomorphic 22-DoF lightweight anatomical hand MJCF body & actuators."""
    wx, wy, wz = WRIST_ORIGIN_22

    # Metacarpal visual bars connecting palm core to knuckle bases
    metacarpal_geoms: list[str] = [
        '        <geom name="g_meta_0" type="capsule" fromto="-0.030 0.008 -0.004 -0.042 0.036 -0.010" '
        'size="0.0064" mass="0.006" rgba="0.22 0.25 0.31 1" contype="0" conaffinity="0" />'
    ]
    for f in FINGERS_4_BIO22:
        kx, ky, kz = f.knuckle_local
        bx = kx * 0.78
        metacarpal_geoms.append(
            f'        <geom name="g_meta_{f.index}" type="capsule" fromto="{bx:.5f} 0.008 {kz * 0.4:.5f} {kx:.5f} {ky:.5f} {kz:.5f}" '
            f'size="0.0060" mass="0.006" rgba="0.22 0.25 0.31 1" contype="0" conaffinity="0" />'
        )

    # Thumb: 5-DoF Shadow-isomorphic chain (CMC abd+flex -> metacarpal -> MCP abd+flex -> prox -> IP -> dist+tip)
    thumb_xml = """
        <!-- Finger 0: Thumb (5-DoF Shadow-isomorphic opposition & splay) -->
        <body name="finger_0_meta" pos="-0.04200 0.03600 -0.01000" gravcomp="1">
          <joint name="j_th_cmc_abd" type="hinge" axis="0 0 1" limited="true" range="-0.22 0.48" damping="0.012" armature="0.0005" />
          <joint name="j_th_cmc_flex" type="hinge" axis="-1 0 0" limited="true" range="-0.20 0.65" damping="0.012" armature="0.0005" />
          <geom name="g_f0_cmc" type="sphere" pos="0 0 0" size="0.0078" mass="0.004" rgba="0.72 0.76 0.82 1" contype="0" conaffinity="0" />
          <geom name="g_f0_meta" type="capsule" fromto="0 0 0 -0.005 0.022 -0.002" size="0.0068" mass="0.010" rgba="0.80 0.84 0.90 1" contype="0" conaffinity="0" />
          <body name="finger_0_prox" pos="-0.005 0.022 -0.002" gravcomp="1">
            <joint name="j_th_mcp_abd" type="hinge" axis="0 0 1" limited="true" range="-0.20 0.25" damping="0.010" armature="0.0004" />
            <joint name="j_th_mcp_flex" type="hinge" axis="-1 0 0" limited="true" range="-0.25 0.85" damping="0.012" armature="0.0005" />
            <geom name="g_f0_knuckle" type="sphere" pos="0 0 0" size="0.0074" mass="0.003" rgba="0.68 0.73 0.80 1" contype="0" conaffinity="0" />
            <geom name="g_f0_prox" type="capsule" fromto="0 0 0 0 0.028 0" size="0.0065" mass="0.011" rgba="0.86 0.89 0.93 1" contype="0" conaffinity="0" />
            <body name="finger_0_dist" pos="0 0.028 0" gravcomp="1">
              <joint name="j_th_ip" type="hinge" axis="-1 0 0" limited="true" range="0.10 1.15" damping="0.008" armature="0.0004" />
              <geom name="g_f0_pip_joint" type="sphere" pos="0 0 0" size="0.0068" mass="0.003" rgba="0.65 0.70 0.78 1" contype="0" conaffinity="0" />
              <geom name="g_f0_dist" type="capsule" fromto="0 0 0 0 0.026 0" size="0.0060" mass="0.009" rgba="0.86 0.89 0.93 1" contype="0" conaffinity="0" />
              <geom name="g_f0_tip" type="sphere" pos="0 0.026 0" size="0.0062" mass="0.008" rgba="0.28 0.78 0.95 1"
                    contype="2" conaffinity="1" friction="0.22 0.004 0.0001" solref="0.005 1.0" />
              <site name="s_f0_tip" pos="0 0.026 0" size="0.004" />
            </body>
          </body>
        </body>"""

    finger_bodies: list[str] = [thumb_xml]
    actuators: list[str] = [
        f'    <position name="act_wrist_x" joint="j_wrist_x" kp="280.0" kv="26.0" ctrlrange="{WRIST_X_RANGE_22[0]} {WRIST_X_RANGE_22[1]}" forcerange="-36 36" />',
        f'    <position name="act_wrist_y" joint="j_wrist_y" kp="260.0" kv="24.0" ctrlrange="{WRIST_Y_RANGE_22[0]} {WRIST_Y_RANGE_22[1]}" forcerange="-30 30" />',
        '    <position name="act_wrist_z" joint="j_wrist_z" kp="180.0" kv="18.0" ctrlrange="-0.016 0.038" forcerange="-24 24" />',
        '    <position name="act_wrist_roll" joint="j_wrist_roll" kp="6.0" kv="0.55" ctrlrange="-0.24 0.24" forcerange="-3.2 3.2" />',
        '    <position name="act_wrist_pitch" joint="j_wrist_pitch" kp="6.0" kv="0.55" ctrlrange="-0.20 0.20" forcerange="-3.2 3.2" />',
        # Thumb 5-DoF actuators
        '    <position name="act_th_cmc_abd" joint="j_th_cmc_abd" kp="2.6" kv="0.065" ctrlrange="-0.22 0.48" forcerange="-1.1 1.1" />',
        '    <position name="act_th_cmc_flex" joint="j_th_cmc_flex" kp="2.8" kv="0.075" ctrlrange="-0.20 0.36" forcerange="-1.35 1.35" />',
        '    <position name="act_th_mcp_abd" joint="j_th_mcp_abd" kp="2.2" kv="0.055" ctrlrange="-0.20 0.25" forcerange="-0.95 0.95" />',
        '    <position name="act_th_mcp_flex" joint="j_th_mcp_flex" kp="2.8" kv="0.075" ctrlrange="-0.20 0.66" forcerange="-1.35 1.35" />',
        '    <position name="act_th_ip" joint="j_th_ip" kp="1.9" kv="0.055" ctrlrange="0.10 0.85" forcerange="-0.85 0.85" />',
    ]

    for f in FINGERS_4_BIO22:
        kx, ky, kz = f.knuckle_local
        abd_lo, abd_hi = f.abd_range
        finger_bodies.append(
            f"""
        <!-- Finger {f.index}: {f.name} (3-DoF with independent MCP lateral abduction) -->
        <body name="finger_{f.index}_prox" pos="{kx:.5f} {ky:.5f} {kz:.5f}" gravcomp="1">
          <joint name="j_{f.prefix}_mcp_abd" type="hinge" axis="0 0 1"
                 limited="true" range="{abd_lo:.4f} {abd_hi:.4f}" damping="0.012" armature="0.0005" />
          <joint name="j_{f.prefix}_mcp_flex" type="hinge" axis="-1 0 0"
                 limited="true" range="-0.30 0.98" damping="0.012" armature="0.0006" />
          <geom name="g_f{f.index}_knuckle" type="sphere" pos="0 0 0" size="{f.r1 * 1.12:.5f}"
                mass="0.004" rgba="0.72 0.76 0.82 1" contype="0" conaffinity="0" />
          <geom name="g_f{f.index}_prox" type="capsule" fromto="0 0 0 0 {f.l1:.5f} 0"
                size="{f.r1:.5f}" mass="0.014" rgba="0.86 0.89 0.93 1" contype="0" conaffinity="0" />
          <body name="finger_{f.index}_dist" pos="0 {f.l1:.5f} 0" gravcomp="1">
            <joint name="j_{f.prefix}_pip" type="hinge" axis="-1 0 0"
                   limited="true" range="0.15 1.35" damping="0.008" armature="0.0004" />
            <geom name="g_f{f.index}_pip_joint" type="sphere" pos="0 0 0" size="{f.r2 * 1.12:.5f}"
                  mass="0.003" rgba="0.65 0.70 0.78 1" contype="0" conaffinity="0" />
            <geom name="g_f{f.index}_dist" type="capsule" fromto="0 0 0 0 {f.l2:.5f} 0"
                  size="{f.r2:.5f}" mass="0.010" rgba="0.86 0.89 0.93 1" contype="0" conaffinity="0" />
            <geom name="g_f{f.index}_tip" type="sphere" pos="0 {f.l2:.5f} 0" size="{f.r_tip:.5f}"
                  mass="0.008" rgba="0.28 0.78 0.95 1" contype="2" conaffinity="1"
                  friction="0.22 0.004 0.0001" solref="0.005 1.0" />
            <site name="s_f{f.index}_tip" pos="0 {f.l2:.5f} 0" size="0.004" />
          </body>
        </body>"""
        )
        actuators.append(
            f'    <position name="act_{f.prefix}_mcp_abd" joint="j_{f.prefix}_mcp_abd" kp="2.4" kv="0.060" ctrlrange="{abd_lo:.4f} {abd_hi:.4f}" forcerange="-0.95 0.95" />'
        )
        actuators.append(
            f'    <position name="act_{f.prefix}_mcp_flex" joint="j_{f.prefix}_mcp_flex" kp="2.8" kv="0.075" ctrlrange="-0.28 0.95" forcerange="-1.35 1.35" />'
        )
        actuators.append(
            f'    <position name="act_{f.prefix}_pip" joint="j_{f.prefix}_pip" kp="1.9" kv="0.055" ctrlrange="0.18 1.30" forcerange="-0.85 0.85" />'
        )

    hand_body_xml = f"""    <!-- Articulated 22-DoF Shadow-Isomorphic Dexterous Right Hand (bio22) -->
    <body name="hand_mount" pos="{wx:.5f} {wy:.5f} {wz:.5f}" gravcomp="1">
      <joint name="j_wrist_x" type="slide" axis="1 0 0" limited="true" range="{WRIST_X_RANGE_22[0]} {WRIST_X_RANGE_22[1]}" damping="2.6" armature="0.02" />
      <joint name="j_wrist_y" type="slide" axis="0 1 0" limited="true" range="{WRIST_Y_RANGE_22[0]} {WRIST_Y_RANGE_22[1]}" damping="2.4" armature="0.02" />
      <joint name="j_wrist_z" type="slide" axis="0 0 1" limited="true" range="-0.016 0.038" damping="1.8" armature="0.01" />
      <joint name="j_wrist_roll" type="hinge" axis="0 1 0" limited="true" range="-0.24 0.24" damping="0.12" armature="0.003" />
      <joint name="j_wrist_pitch" type="hinge" axis="1 0 0" limited="true" range="-0.20 0.20" damping="0.12" armature="0.003" />

      <geom name="g_forearm" type="capsule" fromto="0 -0.075 0.006 0 -0.010 0.002"
            size="0.020" mass="0.12" rgba="0.18 0.21 0.27 1" contype="0" conaffinity="0" />
      <geom name="g_palm_core" type="box" pos="0 0.018 0.000" size="0.044 0.026 0.0095"
            mass="0.10" rgba="0.24 0.28 0.35 1" contype="0" conaffinity="0" />
      <geom name="g_palm_accent" type="box" pos="0 0.018 0.0098" size="0.036 0.018 0.0018"
            mass="0.005" rgba="0.30 0.72 0.92 1" contype="0" conaffinity="0" />
{"".join(metacarpal_geoms)}
{"".join(finger_bodies)}
    </body>"""

    return hand_body_xml, actuators
