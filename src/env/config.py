"""Typed configuration loader for the 88-key piano and bio22 hand environment."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from src.contracts.types import GoalHorizonConfig, HeardSoundConfig

DEFAULT_ENV_CONFIG_PATH = Path("configs/env/piano88_bio22.yaml")


@dataclass(frozen=True)
class SimulationConfig:
    control_hz: float
    physics_dt: float
    gravity: tuple[float, float, float]
    integrator: str


@dataclass(frozen=True)
class KeyGeomConfig:
    max_angle_rad: float
    stiffness: float
    damping: float
    springref: float
    armature: float
    mass: float
    pivot_y: float
    pivot_z: float
    geom_pos: tuple[float, float, float]
    geom_size: tuple[float, float, float]
    friction: tuple[float, float, float]
    solref: tuple[float, float]
    solreflimit: tuple[float, float]


@dataclass(frozen=True)
class KeyboardConfig:
    n_keys: int
    midi_start: int
    white_pitch_m: float
    white_center_index: float
    default_wrist_midi: int
    local_key_window: int
    white_key: KeyGeomConfig
    black_key: KeyGeomConfig
    enable_black_keys: bool = True


@dataclass(frozen=True)
class EventsConfig:
    note_on_depth: float
    note_off_depth: float
    vel_reset_depth: float
    vel_track_depth: float
    strike_vel_min_rad_s: float
    strike_vel_max_rad_s: float
    norm_vel_min: float
    norm_vel_max: float


@dataclass(frozen=True)
class ActuatorSpec:
    kp: float
    kv: float
    force: float
    damping: float
    armature: float
    joint_range: tuple[float, float] | None = None
    ctrl_range: tuple[float, float] | None = None


@dataclass(frozen=True)
class Finger4Spec:
    index: int
    prefix: str
    name: str
    knuckle_x_white_units: float
    knuckle_yz: tuple[float, float]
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


@dataclass(frozen=True)
class ThumbConfig:
    rest_pose: tuple[float, float, float, float, float]
    ctrl_ranges: dict[str, tuple[float, float]]
    joint_ranges: dict[str, tuple[float, float]]
    actuators: dict[str, ActuatorSpec]


@dataclass(frozen=True)
class HandConfig:
    hand_type: str
    wrist_origin: tuple[float, float, float]
    wrist_x_range: tuple[float, float]
    wrist_y_range: tuple[float, float]
    wrist_z_range: tuple[float, float]
    wrist_roll_range: tuple[float, float]
    wrist_pitch_range: tuple[float, float]
    wrist_reset_clip: tuple[float, float]
    reset_wrist_jitter_m: float
    reset_finger_noise_rad: float
    tip_friction: tuple[float, float, float]
    tip_solref: tuple[float, float]
    wrist_actuators: dict[str, ActuatorSpec]
    thumb: ThumbConfig
    fingers_4: tuple[Finger4Spec, ...]
    finger4_actuators: dict[str, ActuatorSpec]
    enable_inter_finger_collision: bool = False
    inter_finger_solref: tuple[float, float] = (0.012, 1.0)
    inter_finger_friction: tuple[float, float, float] = (0.05, 0.002, 0.0001)


@dataclass(frozen=True)
class LinearScaleSpec:
    center: float
    scale: float
    clip: tuple[float, float]


@dataclass(frozen=True)
class ActionDecodeConfig:
    wrist_dx_scale: float
    wrist_x_clip: tuple[float, float]
    wrist_y_center: float
    wrist_y_scale: float
    wrist_y_clip: tuple[float, float]
    wrist_z_center: float
    wrist_z_scale: float
    wrist_z_clip: tuple[float, float]
    wrist_roll_scale: float
    wrist_pitch_scale: float
    thumb_scales: dict[str, LinearScaleSpec]
    finger4_mcp_extra_span: float
    finger4_mcp_clip: tuple[float, float]
    finger4_pip_scale: float
    finger4_pip_clip: tuple[float, float]


@dataclass(frozen=True)
class ObsNormConfig:
    tip_height_offset_m: float
    force_scale_n: float
    key_vel_scale_rad_s: float
    key_vel_clip: tuple[float, float]
    tip_z_vel_clip: tuple[float, float]


@dataclass(frozen=True)
class EnvConfig:
    simulation: SimulationConfig
    keyboard: KeyboardConfig
    events: EventsConfig
    hand: HandConfig
    action_decode: ActionDecodeConfig
    obs_norm: ObsNormConfig
    goal_horizon: GoalHorizonConfig
    heard_sound: HeardSoundConfig


def _t2(vals: list[float]) -> tuple[float, float]:
    return (float(vals[0]), float(vals[1]))


def _t3(vals: list[float]) -> tuple[float, float, float]:
    return (float(vals[0]), float(vals[1]), float(vals[2]))


def _parse_actuator(d: dict[str, Any]) -> ActuatorSpec:
    return ActuatorSpec(
        kp=float(d["kp"]),
        kv=float(d["kv"]),
        force=float(d["force"]),
        damping=float(d["damping"]),
        armature=float(d["armature"]),
        joint_range=_t2(d["joint_range"]) if "joint_range" in d else None,
        ctrl_range=_t2(d["ctrl_range"]) if "ctrl_range" in d else None,
    )


def _parse_key_geom(d: dict[str, Any]) -> KeyGeomConfig:
    return KeyGeomConfig(
        max_angle_rad=float(d["max_angle_rad"]),
        stiffness=float(d["stiffness"]),
        damping=float(d["damping"]),
        springref=float(d["springref"]),
        armature=float(d["armature"]),
        mass=float(d["mass"]),
        pivot_y=float(d["pivot_y"]),
        pivot_z=float(d["pivot_z"]),
        geom_pos=_t3(d["geom_pos"]),
        geom_size=_t3(d["geom_size"]),
        friction=_t3(d["friction"]),
        solref=_t2(d["solref"]),
        solreflimit=_t2(d["solreflimit"]),
    )


def load_env_config(path: str | Path = DEFAULT_ENV_CONFIG_PATH) -> EnvConfig:
    """Load and validate an EnvConfig from a YAML file."""
    with Path(path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    sim_r = raw["simulation"]
    sim = SimulationConfig(
        control_hz=float(sim_r["control_hz"]),
        physics_dt=float(sim_r["physics_dt"]),
        gravity=_t3(sim_r["gravity"]),
        integrator=str(sim_r["integrator"]),
    )

    kb_r = raw["keyboard"]
    kb = KeyboardConfig(
        n_keys=int(kb_r["n_keys"]),
        midi_start=int(kb_r["midi_start"]),
        white_pitch_m=float(kb_r["white_pitch_m"]),
        white_center_index=float(kb_r["white_center_index"]),
        default_wrist_midi=int(kb_r["default_wrist_midi"]),
        local_key_window=int(kb_r["local_key_window"]),
        white_key=_parse_key_geom(kb_r["white_key"]),
        black_key=_parse_key_geom(kb_r["black_key"]),
        enable_black_keys=bool(kb_r.get("enable_black_keys", True)),
    )

    ev_r = raw["events"]
    events = EventsConfig(
        note_on_depth=float(ev_r["note_on_depth"]),
        note_off_depth=float(ev_r["note_off_depth"]),
        vel_reset_depth=float(ev_r["vel_reset_depth"]),
        vel_track_depth=float(ev_r["vel_track_depth"]),
        strike_vel_min_rad_s=float(ev_r["strike_vel_min_rad_s"]),
        strike_vel_max_rad_s=float(ev_r["strike_vel_max_rad_s"]),
        norm_vel_min=float(ev_r["norm_vel_min"]),
        norm_vel_max=float(ev_r["norm_vel_max"]),
    )

    h_r = raw["hand"]
    th_r = h_r["thumb"]
    rp = th_r["rest_pose"]
    thumb = ThumbConfig(
        rest_pose=(float(rp[0]), float(rp[1]), float(rp[2]), float(rp[3]), float(rp[4])),
        ctrl_ranges={k: _t2(v) for k, v in th_r["ctrl_ranges"].items()},
        joint_ranges={k: _t2(v) for k, v in th_r["joint_ranges"].items()},
        actuators={k: _parse_actuator(v) for k, v in th_r["actuators"].items()},
    )
    fingers_4 = tuple(
        Finger4Spec(
            index=int(f["index"]),
            prefix=str(f["prefix"]),
            name=str(f["name"]),
            knuckle_x_white_units=float(f["knuckle_x_white_units"]),
            knuckle_yz=_t2(f["knuckle_yz"]),
            l1=float(f["l1"]),
            l2=float(f["l2"]),
            r1=float(f["r1"]),
            r2=float(f["r2"]),
            r_tip=float(f["r_tip"]),
            abd_range=_t2(f["abd_range"]),
            rest_mcp=float(f["rest_mcp"]),
            rest_pip=float(f["rest_pip"]),
            strike_mcp=float(f["strike_mcp"]),
            strike_pip=float(f["strike_pip"]),
        )
        for f in h_r["fingers_4"]
    )
    hand = HandConfig(
        hand_type=str(h_r["hand_type"]),
        wrist_origin=_t3(h_r["wrist_origin"]),
        wrist_x_range=_t2(h_r["wrist_x_range"]),
        wrist_y_range=_t2(h_r["wrist_y_range"]),
        wrist_z_range=_t2(h_r["wrist_z_range"]),
        wrist_roll_range=_t2(h_r["wrist_roll_range"]),
        wrist_pitch_range=_t2(h_r["wrist_pitch_range"]),
        wrist_reset_clip=_t2(h_r["wrist_reset_clip"]),
        reset_wrist_jitter_m=float(h_r["reset_wrist_jitter_m"]),
        reset_finger_noise_rad=float(h_r["reset_finger_noise_rad"]),
        tip_friction=_t3(h_r["tip_friction"]),
        tip_solref=_t2(h_r["tip_solref"]),
        wrist_actuators={k: _parse_actuator(v) for k, v in h_r["wrist_actuators"].items()},
        thumb=thumb,
        fingers_4=fingers_4,
        finger4_actuators={k: _parse_actuator(v) for k, v in h_r["finger4_actuators"].items()},
        enable_inter_finger_collision=bool(h_r.get("enable_inter_finger_collision", False)),
        inter_finger_solref=_t2(h_r["inter_finger_solref"]) if "inter_finger_solref" in h_r else (0.012, 1.0),
        inter_finger_friction=_t3(h_r["inter_finger_friction"]) if "inter_finger_friction" in h_r else (0.05, 0.002, 0.0001),
    )

    ad_r = raw["action_decode"]
    action_decode = ActionDecodeConfig(
        wrist_dx_scale=float(ad_r["wrist_dx_scale"]),
        wrist_x_clip=_t2(ad_r["wrist_x_clip"]),
        wrist_y_center=float(ad_r["wrist_y_center"]),
        wrist_y_scale=float(ad_r["wrist_y_scale"]),
        wrist_y_clip=_t2(ad_r["wrist_y_clip"]),
        wrist_z_center=float(ad_r["wrist_z_center"]),
        wrist_z_scale=float(ad_r["wrist_z_scale"]),
        wrist_z_clip=_t2(ad_r["wrist_z_clip"]),
        wrist_roll_scale=float(ad_r["wrist_roll_scale"]),
        wrist_pitch_scale=float(ad_r["wrist_pitch_scale"]),
        thumb_scales={
            k: LinearScaleSpec(center=float(v["center"]), scale=float(v["scale"]), clip=_t2(v["clip"]))
            for k, v in ad_r["thumb_scales"].items()
        },
        finger4_mcp_extra_span=float(ad_r["finger4_mcp_extra_span"]),
        finger4_mcp_clip=_t2(ad_r["finger4_mcp_clip"]),
        finger4_pip_scale=float(ad_r["finger4_pip_scale"]),
        finger4_pip_clip=_t2(ad_r["finger4_pip_clip"]),
    )

    on_r = raw["obs_norm"]
    obs_norm = ObsNormConfig(
        tip_height_offset_m=float(on_r["tip_height_offset_m"]),
        force_scale_n=float(on_r["force_scale_n"]),
        key_vel_scale_rad_s=float(on_r["key_vel_scale_rad_s"]),
        key_vel_clip=_t2(on_r["key_vel_clip"]),
        tip_z_vel_clip=_t2(on_r["tip_z_vel_clip"]),
    )

    gh_r = raw["goal_horizon"]
    goal_horizon = GoalHorizonConfig(
        max_events=int(gh_r["max_events"]),
        lookahead_sec=float(gh_r["lookahead_sec"]),
        max_hold_sec=float(gh_r["max_hold_sec"]),
        key_rel_x_scale_m=float(gh_r["key_rel_x_scale_m"]),
        black_key_rel_y_norm=float(gh_r["black_key_rel_y_norm"]),
        white_key_rel_y_norm=float(gh_r["white_key_rel_y_norm"]),
        past_grace_sec=float(gh_r["past_grace_sec"]),
    )

    hs_r = raw.get("heard_sound", {})
    heard_sound = HeardSoundConfig(
        max_events=int(hs_r.get("max_events", goal_horizon.max_events)),
        echo_decay_sec=float(hs_r.get("echo_decay_sec", 0.25)),
        max_since_onset_sec=float(hs_r.get("max_since_onset_sec", goal_horizon.max_hold_sec)),
        key_rel_x_scale_m=float(hs_r.get("key_rel_x_scale_m", goal_horizon.key_rel_x_scale_m)),
        black_key_rel_y_norm=float(hs_r.get("black_key_rel_y_norm", goal_horizon.black_key_rel_y_norm)),
        white_key_rel_y_norm=float(hs_r.get("white_key_rel_y_norm", goal_horizon.white_key_rel_y_norm)),
    )

    return EnvConfig(
        simulation=sim,
        keyboard=kb,
        events=events,
        hand=hand,
        action_decode=action_decode,
        obs_norm=obs_norm,
        goal_horizon=goal_horizon,
        heard_sound=heard_sound,
    )
