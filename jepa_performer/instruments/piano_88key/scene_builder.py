"""Programmatic MuJoCo MJCF generator for a full 88-key concert piano (A0-C8) + 16-DoF right hand.

Hand DoFs (16 total — minimal, controllable, capable of Hanon 6th/octave splay):
  - Wrist (4): wrist_x (full 88-key span), wrist_y (black-key reach), wrist_z (lift), wrist_roll
  - Finger lateral abduction (2): thumb_abd (left/right splay), pinky_abd (left/right splay)
  - 5-Finger flexion (10): MCP + PIP hinge per finger
"""

from __future__ import annotations

from dataclasses import dataclass

from jepa_performer.instruments.piano_88key.hands import build_bio22_hand_xml


@dataclass(frozen=True)
class Key88Def:
    index: int        # 0..87
    midi: int         # 21 (A0) .. 108 (C8)
    name: str
    is_black: bool
    x: float          # world X position (m)
    white_pos: float  # continuous white-key coordinate (0..51)


@dataclass(frozen=True)
class Finger88Def:
    index: int
    name: str
    x_offset: float
    knuckle_local: tuple[float, float, float]
    l1: float
    l2: float
    r1: float
    r2: float
    r_tip: float
    rest_mcp: float
    rest_pip: float
    strike_mcp: float
    strike_pip: float
    abd_range: tuple[float, float] | None = None


WHITE_PITCH = 0.0236  # Standard concert grand white-key pitch (23.6 mm)
NOTE_NAMES_12 = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
BLACK_SEMITONES = {1, 3, 6, 8, 10}


def _build_88_keys() -> list[Key88Def]:
    """Build all 88 keys A0 (MIDI 21) .. C8 (MIDI 108), centered around white index 25.5 (E4/F4)."""
    keys: list[Key88Def] = []
    white_counter = 0
    for i in range(88):
        midi = 21 + i
        semi = midi % 12
        octave = (midi // 12) - 1
        name = f"{NOTE_NAMES_12[semi]}{octave}"
        is_black = semi in BLACK_SEMITONES
        if not is_black:
            white_pos = float(white_counter)
            white_counter += 1
        else:
            white_pos = float(white_counter) - 0.5
        # 52 white keys (0..51), center at 25.5 -> spans [-0.6018, +0.6018] m
        x = (white_pos - 25.5) * WHITE_PITCH
        keys.append(Key88Def(index=i, midi=midi, name=name, is_black=is_black, x=x, white_pos=white_pos))
    return keys


KEY88_DEFS: list[Key88Def] = _build_88_keys()
MIDI_TO_KEY88: dict[int, Key88Def] = {k.midi: k for k in KEY88_DEFS}

WRIST_ORIGIN_88 = (0.0, -0.152, 0.080)

FINGER88_DEFS: list[Finger88Def] = [
    Finger88Def(
        index=0, name="thumb", x_offset=-2 * WHITE_PITCH,
        knuckle_local=(-2 * WHITE_PITCH, 0.058, -0.014),
        l1=0.032, l2=0.030, r1=0.0070, r2=0.0064, r_tip=0.0066,
        rest_mcp=0.22, rest_pip=0.62, strike_mcp=0.72, strike_pip=0.64,
        abd_range=(-0.15, 0.42),  # Rotational knuckle Z-hinge abduction (positive = splay left, zero palm detachment)
    ),
    Finger88Def(
        index=1, name="index", x_offset=-1 * WHITE_PITCH,
        knuckle_local=(-1 * WHITE_PITCH, 0.054, 0.000),
        l1=0.042, l2=0.040, r1=0.0062, r2=0.0056, r_tip=0.0058,
        rest_mcp=0.24, rest_pip=0.74, strike_mcp=0.72, strike_pip=0.68,
    ),
    Finger88Def(
        index=2, name="middle", x_offset=0.0,
        knuckle_local=(0.0, 0.058, 0.002),
        l1=0.045, l2=0.042, r1=0.0063, r2=0.0057, r_tip=0.0058,
        rest_mcp=0.25, rest_pip=0.75, strike_mcp=0.70, strike_pip=0.66,
    ),
    Finger88Def(
        index=3, name="ring", x_offset=1 * WHITE_PITCH,
        knuckle_local=(1 * WHITE_PITCH, 0.054, 0.000),
        l1=0.042, l2=0.040, r1=0.0060, r2=0.0054, r_tip=0.0056,
        rest_mcp=0.24, rest_pip=0.74, strike_mcp=0.72, strike_pip=0.68,
    ),
    Finger88Def(
        index=4, name="pinky", x_offset=2 * WHITE_PITCH,
        knuckle_local=(2 * WHITE_PITCH, 0.056, -0.006),
        l1=0.036, l2=0.035, r1=0.0055, r2=0.0050, r_tip=0.0052,
        rest_mcp=0.24, rest_pip=0.72, strike_mcp=0.78, strike_pip=0.66,
        abd_range=(-0.42, 0.15),  # Rotational knuckle Z-hinge abduction (negative = splay right, zero palm detachment)
    ),
]

WHITE_KEY_MAX_ANGLE = 0.082
BLACK_KEY_MAX_ANGLE = 0.085
WRIST_X_RANGE_88 = (-0.615, 0.615)
WRIST_Y_RANGE_88 = (-0.012, 0.058)


def build_piano_88_mjcf(hand_type: str = "bio22") -> str:
    """Generate a lightweight, physically accurate 88-key (A0-C8) MuJoCo XML model.

    Supported `hand_type`:
      - "bio22"    : 22-DoF Shadow-isomorphic dexterous right hand (all 5 fingers lateral abduction + 5-DoF thumb)
      - "legacy16" : Original 16-DoF right hand (kept for reference)
      - "shadow22" : Reserved pluggable slot for MuJoCo Menagerie Shadow Hand (identical 22-DoF interface)
    """
    key_bodies: list[str] = []
    for k in KEY88_DEFS:
        if not k.is_black:
            key_bodies.append(
                f"""
      <body name="key_{k.index}_{k.name}" pos="{k.x:.5f} 0.075 0.010">
        <joint name="j_key_{k.index}" type="hinge" axis="1 0 0"
               limited="true" range="0 {WHITE_KEY_MAX_ANGLE:.4f}"
               stiffness="1.15" damping="0.026" springref="-0.045" armature="0.00018"
               solreflimit="0.008 1.0" />
        <geom name="g_key_{k.index}" type="box" pos="0 -0.075 0" size="0.0108 0.075 0.010"
              mass="0.045" rgba="0.97 0.96 0.93 1" contype="1" conaffinity="2"
              friction="0.18 0.004 0.0001" solref="0.006 1.0" />
      </body>"""
            )
        else:
            key_bodies.append(
                f"""
      <body name="key_{k.index}_{k.name}" pos="{k.x:.5f} 0.075 0.025">
        <joint name="j_key_{k.index}" type="hinge" axis="1 0 0"
               limited="true" range="0 {BLACK_KEY_MAX_ANGLE:.4f}"
               stiffness="0.85" damping="0.022" springref="-0.028" armature="0.00015"
               solreflimit="0.008 1.0" />
        <geom name="g_key_{k.index}" type="box" pos="0 -0.0475 0" size="0.0056 0.0475 0.007"
              mass="0.025" rgba="0.11 0.11 0.13 1" contype="1" conaffinity="2"
              friction="0.18 0.004 0.0001" solref="0.006 1.0" />
      </body>"""
            )

    if hand_type == "bio22":
        hand_body_xml, actuators = build_bio22_hand_xml()
    elif hand_type == "shadow22":
        raise NotImplementedError(
            "hand_type='shadow22' slot is reserved for MuJoCo Menagerie Shadow Hand; "
            "use hand_type='bio22' (exact same 22-DoF action & 94D obs interface) for fast iteration."
        )
    elif hand_type == "legacy16":
        hand_body_xml, actuators = _build_legacy16_hand_xml()
    else:
        raise ValueError(f"Unknown hand_type: {hand_type!r}")

    xml = f"""<mujoco model="piano_88key_{hand_type}">
  <compiler angle="radian" autolimits="true" />
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" />

  <worldbody>
    <light pos="0.0 -0.45 0.75" dir="0.0 0.45 -0.88" diffuse="0.92 0.92 0.92" />

    <!-- Full 88-key concert grand cabinet -->
    <body name="piano_cabinet" pos="0.0 0.0 0.0">
      <geom name="g_keybed" type="box" pos="0 0.005 -0.014" size="0.642 0.092 0.014"
            rgba="0.10 0.09 0.09 1" contype="0" conaffinity="0" />
      <geom name="g_keyslip" type="box" pos="0 -0.081 -0.006" size="0.642 0.006 0.014"
            rgba="0.13 0.10 0.09 1" contype="0" conaffinity="0" />
      <geom name="g_cheek_l" type="box" pos="-0.630 0.005 0.010" size="0.014 0.092 0.024"
            rgba="0.13 0.10 0.09 1" contype="0" conaffinity="0" />
      <geom name="g_cheek_r" type="box" pos="0.630 0.005 0.010" size="0.014 0.092 0.024"
            rgba="0.13 0.10 0.09 1" contype="0" conaffinity="0" />
      <geom name="g_nameboard" type="box" pos="0 0.088 0.040" size="0.644 0.014 0.054"
            rgba="0.11 0.09 0.08 1" contype="0" conaffinity="0" />
      <geom name="g_brass_trim" type="box" pos="0 0.0735 0.062" size="0.618 0.0015 0.0022"
            rgba="0.83 0.68 0.36 1" contype="0" conaffinity="0" />
      <geom name="g_red_felt" type="box" pos="0 0.073 0.024" size="0.614 0.003 0.004"
            rgba="0.62 0.10 0.14 1" contype="0" conaffinity="0" />
    </body>

    <!-- Horizontal carriage rail spanning all 88 keys -->
    <body name="guide_rail" pos="0 -0.232 0.084">
      <geom name="g_rail_bar" type="capsule" fromto="-0.625 0 0 0.625 0 0" size="0.006"
            rgba="0.24 0.29 0.38 1" contype="0" conaffinity="0" />
    </body>

    <!-- Physical 88 hinged piano keys (A0..C8) -->
    <body name="keyboard_root" pos="0 0 0">
{"".join(key_bodies)}
    </body>

{hand_body_xml}
  </worldbody>

  <actuator>
{chr(10).join(actuators)}
  </actuator>
</mujoco>
"""
    return xml


def _build_legacy16_hand_xml() -> tuple[str, list[str]]:
    """Legacy 16-DoF hand MJCF body & actuators."""

    finger_bodies: list[str] = []
    actuators: list[str] = [
        f'    <position name="act_wrist_x" joint="j_wrist_x" kp="280.0" kv="26.0" ctrlrange="{WRIST_X_RANGE_88[0]} {WRIST_X_RANGE_88[1]}" forcerange="-36 36" />',
        f'    <position name="act_wrist_y" joint="j_wrist_y" kp="260.0" kv="24.0" ctrlrange="{WRIST_Y_RANGE_88[0]} {WRIST_Y_RANGE_88[1]}" forcerange="-30 30" />',
        '    <position name="act_wrist_z" joint="j_wrist_z" kp="180.0" kv="18.0" ctrlrange="-0.014 0.034" forcerange="-24 24" />',
        '    <position name="act_wrist_roll" joint="j_wrist_roll" kp="6.0" kv="0.55" ctrlrange="-0.22 0.22" forcerange="-3.0 3.0" />',
        '    <position name="act_f0_abd" joint="j_f0_abd" kp="2.4" kv="0.060" ctrlrange="-0.15 0.42" forcerange="-0.9 0.9" />',
        '    <position name="act_f4_abd" joint="j_f4_abd" kp="2.4" kv="0.060" ctrlrange="-0.42 0.15" forcerange="-0.9 0.9" />',
    ]

    for f in FINGER88_DEFS:
        kx, ky, kz = f.knuckle_local
        abd_joint_xml = ""
        if f.abd_range is not None:
            abd_joint_xml = (
                f'\n          <joint name="j_f{f.index}_abd" type="hinge" axis="0 0 1" '
                f'limited="true" range="{f.abd_range[0]:.4f} {f.abd_range[1]:.4f}" damping="0.012" armature="0.0005" />'
            )
        finger_bodies.append(
            f"""
        <!-- Finger {f.index}: {f.name} -->
        <body name="finger_{f.index}_prox" pos="{kx:.5f} {ky:.5f} {kz:.5f}" gravcomp="1">{abd_joint_xml}
          <joint name="j_f{f.index}_mcp" type="hinge" axis="-1 0 0"
                 limited="true" range="-0.30 0.98" damping="0.012" armature="0.0006" />
          <geom name="g_f{f.index}_knuckle" type="sphere" pos="0 0 0" size="{f.r1 * 1.12:.5f}"
                mass="0.004" rgba="0.72 0.76 0.82 1" contype="0" conaffinity="0" />
          <geom name="g_f{f.index}_prox" type="capsule" fromto="0 0 0 0 {f.l1:.5f} 0"
                size="{f.r1:.5f}" mass="0.014" rgba="0.86 0.89 0.93 1" contype="0" conaffinity="0" />
          <body name="finger_{f.index}_dist" pos="0 {f.l1:.5f} 0" gravcomp="1">
            <joint name="j_f{f.index}_pip" type="hinge" axis="-1 0 0"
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
            f'    <position name="act_f{f.index}_mcp" joint="j_f{f.index}_mcp" kp="2.8" kv="0.075" ctrlrange="-0.28 0.95" forcerange="-1.35 1.35" />'
        )
        actuators.append(
            f'    <position name="act_f{f.index}_pip" joint="j_f{f.index}_pip" kp="1.9" kv="0.055" ctrlrange="0.18 1.30" forcerange="-0.85 0.85" />'
        )

    metacarpal_geoms: list[str] = []
    for f in FINGER88_DEFS:
        kx, ky, kz = f.knuckle_local
        bx = kx * 0.78
        metacarpal_geoms.append(
            f'        <geom name="g_meta_{f.index}" type="capsule" fromto="{bx:.5f} 0.008 {kz * 0.4:.5f} {kx:.5f} {ky:.5f} {kz:.5f}" '
            f'size="0.0062" mass="0.006" rgba="0.22 0.25 0.31 1" contype="0" conaffinity="0" />'
        )

    wx, wy, wz = WRIST_ORIGIN_88
    hand_body_xml = f"""    <!-- Articulated 16-DoF splayed sliding right hand (legacy16) -->
    <body name="hand_mount" pos="{wx:.5f} {wy:.5f} {wz:.5f}" gravcomp="1">
      <joint name="j_wrist_x" type="slide" axis="1 0 0" limited="true" range="{WRIST_X_RANGE_88[0]} {WRIST_X_RANGE_88[1]}" damping="2.6" armature="0.02" />
      <joint name="j_wrist_y" type="slide" axis="0 1 0" limited="true" range="{WRIST_Y_RANGE_88[0]} {WRIST_Y_RANGE_88[1]}" damping="2.4" armature="0.02" />
      <joint name="j_wrist_z" type="slide" axis="0 0 1" limited="true" range="-0.014 0.034" damping="1.8" armature="0.01" />
      <joint name="j_wrist_roll" type="hinge" axis="0 1 0" limited="true" range="-0.22 0.22" damping="0.12" armature="0.003" />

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
