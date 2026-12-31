"""Config-driven MJCF scene builder and 22-DoF action decoder for the 88-key piano."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.env.config import EnvConfig, KeyboardConfig

NOTE_NAMES_12 = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
BLACK_SEMITONES = frozenset({1, 3, 6, 8, 10})

WRIST_JOINT_NAMES = ("j_wrist_x", "j_wrist_y", "j_wrist_z", "j_wrist_roll", "j_wrist_pitch")
THUMB_JOINT_KEYS = ("cmc_abd", "cmc_flex", "mcp_abd", "mcp_flex", "ip")
FINGER_JOINT_NAMES = (
    "j_th_cmc_abd", "j_th_cmc_flex", "j_th_mcp_abd", "j_th_mcp_flex", "j_th_ip",
    "j_ff_mcp_abd", "j_ff_mcp_flex", "j_ff_pip",
    "j_mf_mcp_abd", "j_mf_mcp_flex", "j_mf_pip",
    "j_rf_mcp_abd", "j_rf_mcp_flex", "j_rf_pip",
    "j_lf_mcp_abd", "j_lf_mcp_flex", "j_lf_pip",
)
TIP_GEOM_NAMES = ("g_f0_tip", "g_f1_tip", "g_f2_tip", "g_f3_tip", "g_f4_tip")
TIP_SITE_NAMES = ("s_f0_tip", "s_f1_tip", "s_f2_tip", "s_f3_tip", "s_f4_tip")


@dataclass(frozen=True)
class KeyDef:
    index: int
    midi: int
    name: str
    is_black: bool
    x: float
    white_pos: float


def build_88_keys(kb: KeyboardConfig) -> list[KeyDef]:
    """Construct keyboard geometry descriptors from KeyboardConfig."""
    keys: list[KeyDef] = []
    white_counter = 0
    for i in range(kb.n_keys):
        midi = kb.midi_start + i
        semi = midi % 12
        octave = (midi // 12) - 1
        name = f"{NOTE_NAMES_12[semi]}{octave}"
        is_black = semi in BLACK_SEMITONES
        if not is_black:
            white_pos = float(white_counter)
            white_counter += 1
        else:
            white_pos = float(white_counter) - 0.5
        x = (white_pos - kb.white_center_index) * kb.white_pitch_m
        keys.append(KeyDef(index=i, midi=midi, name=name, is_black=is_black, x=x, white_pos=white_pos))
    return keys


def get_rest_action(cfg: EnvConfig, default_wrist_x: float) -> np.ndarray:
    """Build the neutral hover pose in physical 22-DoF actuator coordinates."""
    vals: list[float] = [default_wrist_x, 0.0, 0.0, 0.0, 0.0]
    vals.extend(cfg.hand.thumb.rest_pose)
    for f in cfg.hand.fingers_4:
        vals.extend([0.0, f.rest_mcp, f.rest_pip])
    return np.array(vals, dtype=np.float32)


def get_rest_normalized_action(cfg: EnvConfig) -> np.ndarray:
    """Compute the normalized [-1, 1]^22 action corresponding to neutral playing hover."""
    ad = cfg.action_decode
    raw = np.zeros(22, dtype=np.float32)
    raw[1] = float(np.clip(-ad.wrist_y_center / max(ad.wrist_y_scale, 1e-6), -1.0, 1.0))
    raw[2] = float(np.clip(-ad.wrist_z_center / max(ad.wrist_z_scale, 1e-6), -1.0, 1.0))
    for idx, key in enumerate(THUMB_JOINT_KEYS):
        spec = ad.thumb_scales[key]
        raw[5 + idx] = float(np.clip((cfg.hand.thumb.rest_pose[idx] - spec.center) / spec.scale, -1.0, 1.0))
    for k, f in enumerate(cfg.hand.fingers_4):
        base = 10 + 3 * k
        mcp_mid = 0.5 * (f.rest_mcp + f.strike_mcp)
        mcp_span = 0.5 * (f.strike_mcp - f.rest_mcp) + ad.finger4_mcp_extra_span
        raw[base + 1] = float(np.clip((f.rest_mcp - mcp_mid) / mcp_span, -1.0, 1.0))
    return raw


def decode_normalized_action(
    raw_act: np.ndarray,
    cur_wrist_x: float,
    rest_action: np.ndarray,
    cfg: EnvConfig,
) -> np.ndarray:
    """Map normalized policy action [-1, 1]^22 into physical 22-DoF actuator targets."""
    ad = cfg.action_decode
    a = np.clip(np.asarray(raw_act, dtype=np.float32), -1.0, 1.0)
    ctrl = rest_action.copy()

    ctrl[0] = float(np.clip(cur_wrist_x + a[0] * ad.wrist_dx_scale, ad.wrist_x_clip[0], ad.wrist_x_clip[1]))
    ctrl[1] = float(np.clip(ad.wrist_y_center + a[1] * ad.wrist_y_scale, ad.wrist_y_clip[0], ad.wrist_y_clip[1]))
    ctrl[2] = float(np.clip(ad.wrist_z_center + a[2] * ad.wrist_z_scale, ad.wrist_z_clip[0], ad.wrist_z_clip[1]))
    ctrl[3] = float(a[3] * ad.wrist_roll_scale)
    ctrl[4] = float(a[4] * ad.wrist_pitch_scale)

    for idx, key in enumerate(THUMB_JOINT_KEYS):
        spec = ad.thumb_scales[key]
        ctrl[5 + idx] = float(np.clip(spec.center + a[5 + idx] * spec.scale, spec.clip[0], spec.clip[1]))

    for k, f in enumerate(cfg.hand.fingers_4):
        base = 10 + 3 * k
        abd_lo, abd_hi = f.abd_range
        ctrl[base] = float(np.clip(a[base] * max(abs(abd_lo), abs(abd_hi)), abd_lo, abd_hi))
        mcp_mid = 0.5 * (f.rest_mcp + f.strike_mcp)
        mcp_span = 0.5 * (f.strike_mcp - f.rest_mcp) + ad.finger4_mcp_extra_span
        ctrl[base + 1] = float(
            np.clip(mcp_mid + a[base + 1] * mcp_span, ad.finger4_mcp_clip[0], ad.finger4_mcp_clip[1])
        )
        ctrl[base + 2] = float(
            np.clip(f.rest_pip + a[base + 2] * ad.finger4_pip_scale, ad.finger4_pip_clip[0], ad.finger4_pip_clip[1])
        )

    return ctrl


def _fmt3(t: tuple[float, float, float]) -> str:
    return f"{t[0]} {t[1]} {t[2]}"


def _fmt2(t: tuple[float, float]) -> str:
    return f"{t[0]} {t[1]}"


def _build_bio22_hand_xml(cfg: EnvConfig) -> tuple[str, list[str]]:
    h = cfg.hand
    kb = cfg.keyboard
    wx, wy, wz = h.wrist_origin
    tip_fric = _fmt3(h.tip_friction)
    tip_sol = _fmt2(h.tip_solref)
    if h.enable_inter_finger_collision:
        tip_con = 'contype="2" conaffinity="7"'
        phalanx_con = (
            f'contype="4" conaffinity="6" '
            f'friction="{_fmt3(h.inter_finger_friction)}" solref="{_fmt2(h.inter_finger_solref)}"'
        )
    else:
        tip_con = 'contype="2" conaffinity="1"'
        phalanx_con = 'contype="0" conaffinity="0"'

    metacarpal_geoms: list[str] = [
        '        <geom name="g_meta_0" type="capsule" fromto="-0.030 0.008 -0.004 -0.042 0.036 -0.010" '
        'size="0.0064" mass="0.006" rgba="0.22 0.25 0.31 1" contype="0" conaffinity="0" />'
    ]
    for f in h.fingers_4:
        kx = f.knuckle_x_white_units * kb.white_pitch_m
        ky, kz = f.knuckle_yz
        bx = kx * 0.78
        metacarpal_geoms.append(
            f'        <geom name="g_meta_{f.index}" type="capsule" fromto="{bx:.5f} 0.008 {kz * 0.4:.5f} {kx:.5f} {ky:.5f} {kz:.5f}" '
            f'size="0.0060" mass="0.006" rgba="0.22 0.25 0.31 1" contype="0" conaffinity="0" />'
        )

    th = h.thumb
    jr = th.joint_ranges
    ta = th.actuators
    thumb_xml = f"""
        <body name="finger_0_meta" pos="-0.04200 0.03600 -0.01000" gravcomp="1">
          <joint name="j_th_cmc_abd" type="hinge" axis="0 0 1" limited="true" range="{_fmt2(jr['cmc_abd'])}" damping="{ta['cmc_abd'].damping}" armature="{ta['cmc_abd'].armature}" />
          <joint name="j_th_cmc_flex" type="hinge" axis="-1 0 0" limited="true" range="{_fmt2(jr['cmc_flex'])}" damping="{ta['cmc_flex'].damping}" armature="{ta['cmc_flex'].armature}" />
          <geom name="g_f0_cmc" type="sphere" pos="0 0 0" size="0.0078" mass="0.004" rgba="0.72 0.76 0.82 1" contype="0" conaffinity="0" />
          <geom name="g_f0_meta" type="capsule" fromto="0 0 0 -0.005 0.022 -0.002" size="0.0068" mass="0.010" rgba="0.80 0.84 0.90 1" contype="0" conaffinity="0" />
          <body name="finger_0_prox" pos="-0.005 0.022 -0.002" gravcomp="1">
            <joint name="j_th_mcp_abd" type="hinge" axis="0 0 1" limited="true" range="{_fmt2(jr['mcp_abd'])}" damping="{ta['mcp_abd'].damping}" armature="{ta['mcp_abd'].armature}" />
            <joint name="j_th_mcp_flex" type="hinge" axis="-1 0 0" limited="true" range="{_fmt2(jr['mcp_flex'])}" damping="{ta['mcp_flex'].damping}" armature="{ta['mcp_flex'].armature}" />
            <geom name="g_f0_knuckle" type="sphere" pos="0 0 0" size="0.0074" mass="0.003" rgba="0.68 0.73 0.80 1" contype="0" conaffinity="0" />
            <geom name="g_f0_prox" type="capsule" fromto="0 0 0 0 0.028 0" size="0.0065" mass="0.011" rgba="0.86 0.89 0.93 1" {phalanx_con} />
            <body name="finger_0_dist" pos="0 0.028 0" gravcomp="1">
              <joint name="j_th_ip" type="hinge" axis="-1 0 0" limited="true" range="{_fmt2(jr['ip'])}" damping="{ta['ip'].damping}" armature="{ta['ip'].armature}" />
              <geom name="g_f0_pip_joint" type="sphere" pos="0 0 0" size="0.0068" mass="0.003" rgba="0.65 0.70 0.78 1" contype="0" conaffinity="0" />
              <geom name="g_f0_dist" type="capsule" fromto="0 0 0 0 0.026 0" size="0.0060" mass="0.009" rgba="0.86 0.89 0.93 1" {phalanx_con} />
              <geom name="g_f0_tip" type="sphere" pos="0 0.026 0" size="0.0062" mass="0.008" rgba="0.28 0.78 0.95 1"
                    {tip_con} friction="{tip_fric}" solref="{tip_sol}" />
              <site name="s_f0_tip" pos="0 0.026 0" size="0.004" />
            </body>
          </body>
        </body>"""

    wa = h.wrist_actuators
    wrist_ranges = {
        "x": h.wrist_x_range,
        "y": h.wrist_y_range,
        "z": h.wrist_z_range,
        "roll": h.wrist_roll_range,
        "pitch": h.wrist_pitch_range,
    }
    actuators: list[str] = []
    for axis_key in ("x", "y", "z", "roll", "pitch"):
        spec = wa[axis_key]
        actuators.append(
            f'    <position name="act_wrist_{axis_key}" joint="j_wrist_{axis_key}" '
            f'kp="{spec.kp}" kv="{spec.kv}" ctrlrange="{_fmt2(wrist_ranges[axis_key])}" '
            f'forcerange="{-spec.force} {spec.force}" />'
        )

    for key in THUMB_JOINT_KEYS:
        spec = ta[key]
        actuators.append(
            f'    <position name="act_th_{key}" joint="j_th_{key}" '
            f'kp="{spec.kp}" kv="{spec.kv}" ctrlrange="{_fmt2(th.ctrl_ranges[key])}" '
            f'forcerange="{-spec.force} {spec.force}" />'
        )

    fa = h.finger4_actuators
    abd_a = fa["mcp_abd"]
    mcp_a = fa["mcp_flex"]
    pip_a = fa["pip"]
    assert mcp_a.joint_range is not None and mcp_a.ctrl_range is not None
    assert pip_a.joint_range is not None and pip_a.ctrl_range is not None

    finger_bodies: list[str] = [thumb_xml]
    for f in h.fingers_4:
        kx = f.knuckle_x_white_units * kb.white_pitch_m
        ky, kz = f.knuckle_yz
        abd_lo, abd_hi = f.abd_range
        finger_bodies.append(
            f"""
        <body name="finger_{f.index}_prox" pos="{kx:.5f} {ky:.5f} {kz:.5f}" gravcomp="1">
          <joint name="j_{f.prefix}_mcp_abd" type="hinge" axis="0 0 1"
                 limited="true" range="{abd_lo:.4f} {abd_hi:.4f}" damping="{abd_a.damping}" armature="{abd_a.armature}" />
          <joint name="j_{f.prefix}_mcp_flex" type="hinge" axis="-1 0 0"
                 limited="true" range="{_fmt2(mcp_a.joint_range)}" damping="{mcp_a.damping}" armature="{mcp_a.armature}" />
          <geom name="g_f{f.index}_knuckle" type="sphere" pos="0 0 0" size="{f.r1 * 1.12:.5f}"
                mass="0.004" rgba="0.72 0.76 0.82 1" contype="0" conaffinity="0" />
          <geom name="g_f{f.index}_prox" type="capsule" fromto="0 0 0 0 {f.l1:.5f} 0"
                size="{f.r1:.5f}" mass="0.014" rgba="0.86 0.89 0.93 1" {phalanx_con} />
          <body name="finger_{f.index}_dist" pos="0 {f.l1:.5f} 0" gravcomp="1">
            <joint name="j_{f.prefix}_pip" type="hinge" axis="-1 0 0"
                   limited="true" range="{_fmt2(pip_a.joint_range)}" damping="{pip_a.damping}" armature="{pip_a.armature}" />
            <geom name="g_f{f.index}_pip_joint" type="sphere" pos="0 0 0" size="{f.r2 * 1.12:.5f}"
                  mass="0.003" rgba="0.65 0.70 0.78 1" contype="0" conaffinity="0" />
            <geom name="g_f{f.index}_dist" type="capsule" fromto="0 0 0 0 {f.l2:.5f} 0"
                  size="{f.r2:.5f}" mass="0.010" rgba="0.86 0.89 0.93 1" {phalanx_con} />
            <geom name="g_f{f.index}_tip" type="sphere" pos="0 {f.l2:.5f} 0" size="{f.r_tip:.5f}"
                  mass="0.008" rgba="0.28 0.78 0.95 1" {tip_con}
                  friction="{tip_fric}" solref="{tip_sol}" />
            <site name="s_f{f.index}_tip" pos="0 {f.l2:.5f} 0" size="0.004" />
          </body>
        </body>"""
        )
        actuators.append(
            f'    <position name="act_{f.prefix}_mcp_abd" joint="j_{f.prefix}_mcp_abd" '
            f'kp="{abd_a.kp}" kv="{abd_a.kv}" ctrlrange="{abd_lo:.4f} {abd_hi:.4f}" forcerange="{-abd_a.force} {abd_a.force}" />'
        )
        actuators.append(
            f'    <position name="act_{f.prefix}_mcp_flex" joint="j_{f.prefix}_mcp_flex" '
            f'kp="{mcp_a.kp}" kv="{mcp_a.kv}" ctrlrange="{_fmt2(mcp_a.ctrl_range)}" forcerange="{-mcp_a.force} {mcp_a.force}" />'
        )
        actuators.append(
            f'    <position name="act_{f.prefix}_pip" joint="j_{f.prefix}_pip" '
            f'kp="{pip_a.kp}" kv="{pip_a.kv}" ctrlrange="{_fmt2(pip_a.ctrl_range)}" forcerange="{-pip_a.force} {pip_a.force}" />'
        )

    hand_body_xml = f"""    <body name="hand_mount" pos="{wx:.5f} {wy:.5f} {wz:.5f}" gravcomp="1">
      <joint name="j_wrist_x" type="slide" axis="1 0 0" limited="true" range="{_fmt2(h.wrist_x_range)}" damping="{wa['x'].damping}" armature="{wa['x'].armature}" />
      <joint name="j_wrist_y" type="slide" axis="0 1 0" limited="true" range="{_fmt2(h.wrist_y_range)}" damping="{wa['y'].damping}" armature="{wa['y'].armature}" />
      <joint name="j_wrist_z" type="slide" axis="0 0 1" limited="true" range="{_fmt2(h.wrist_z_range)}" damping="{wa['z'].damping}" armature="{wa['z'].armature}" />
      <joint name="j_wrist_roll" type="hinge" axis="0 1 0" limited="true" range="{_fmt2(h.wrist_roll_range)}" damping="{wa['roll'].damping}" armature="{wa['roll'].armature}" />
      <joint name="j_wrist_pitch" type="hinge" axis="1 0 0" limited="true" range="{_fmt2(h.wrist_pitch_range)}" damping="{wa['pitch'].damping}" armature="{wa['pitch'].armature}" />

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


def build_piano88_mjcf(cfg: EnvConfig, keys: list[KeyDef]) -> str:
    """Generate the full 88-key concert piano + bio22 hand MJCF XML from EnvConfig."""
    if cfg.hand.hand_type != "bio22":
        raise NotImplementedError(f"Unsupported hand_type={cfg.hand.hand_type!r}; currently implemented: 'bio22'.")

    wk = cfg.keyboard.white_key
    bk = cfg.keyboard.black_key
    enable_blk = cfg.keyboard.enable_black_keys
    key_bodies: list[str] = []
    for k in keys:
        g = bk if k.is_black else wk
        if k.is_black and not enable_blk:
            # Keep joint slot for 88-key index compatibility, disable collision & hide visually
            key_bodies.append(
                f"""
      <body name="key_{k.index}_{k.name}" pos="{k.x:.5f} {g.pivot_y} {g.pivot_z}">
        <joint name="j_key_{k.index}" type="hinge" axis="1 0 0"
               limited="true" range="0 {g.max_angle_rad:.4f}"
               stiffness="{g.stiffness}" damping="{g.damping}" springref="{g.springref}" armature="{g.armature}" />
        <geom name="g_key_{k.index}" type="box" pos="{_fmt3(g.geom_pos)}" size="0.001 0.001 0.001"
              mass="{g.mass}" rgba="0 0 0 0" contype="0" conaffinity="0" />
      </body>"""
            )
            continue
        rgba = "0.11 0.11 0.13 1" if k.is_black else "0.97 0.96 0.93 1"
        key_bodies.append(
            f"""
      <body name="key_{k.index}_{k.name}" pos="{k.x:.5f} {g.pivot_y} {g.pivot_z}">
        <joint name="j_key_{k.index}" type="hinge" axis="1 0 0"
               limited="true" range="0 {g.max_angle_rad:.4f}"
               stiffness="{g.stiffness}" damping="{g.damping}" springref="{g.springref}" armature="{g.armature}"
               solreflimit="{_fmt2(g.solreflimit)}" />
        <geom name="g_key_{k.index}" type="box" pos="{_fmt3(g.geom_pos)}" size="{_fmt3(g.geom_size)}"
              mass="{g.mass}" rgba="{rgba}" contype="1" conaffinity="2"
              friction="{_fmt3(g.friction)}" solref="{_fmt2(g.solref)}" />
      </body>"""
        )

    hand_body_xml, actuators = _build_bio22_hand_xml(cfg)
    sim = cfg.simulation

    return f"""<mujoco model="piano_88key_{cfg.hand.hand_type}">
  <compiler angle="radian" autolimits="true" />
  <option timestep="{sim.physics_dt}" gravity="{_fmt3(sim.gravity)}" integrator="{sim.integrator}" />

  <worldbody>
    <light pos="0.0 -0.45 0.75" dir="0.0 0.45 -0.88" diffuse="0.92 0.92 0.92" />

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

    <body name="guide_rail" pos="0 -0.232 0.084">
      <geom name="g_rail_bar" type="capsule" fromto="-0.625 0 0 0.625 0 0" size="0.006"
            rgba="0.24 0.29 0.38 1" contype="0" conaffinity="0" />
    </body>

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
