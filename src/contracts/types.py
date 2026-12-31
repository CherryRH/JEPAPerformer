"""Data contracts for Tier-1/Tier-2 decoupling and embodied hand execution."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

GOAL_FEATURE_DIM = 7
HEARD_FEATURE_DIM = 7


@dataclass(frozen=True)
class KeyStrokeCommand:
    """Instrument-agnostic physical strike primitive emitted by Tier-1 and consumed by Tier-2."""

    key_index: int
    midi: int
    onset_sec: float
    duration_sec: float
    target_velocity: float


@dataclass(frozen=True)
class GoalHorizonConfig:
    """Explicit configuration for encoding KeyStrokeCommand streams into wrist-centric tensors."""

    max_events: int
    lookahead_sec: float
    max_hold_sec: float
    key_rel_x_scale_m: float
    black_key_rel_y_norm: float
    white_key_rel_y_norm: float
    past_grace_sec: float


@dataclass(frozen=True)
class HeardSoundConfig:
    """Explicit configuration for encoding real physical piano sounds into symmetric event tokens."""

    max_events: int
    echo_decay_sec: float
    max_since_onset_sec: float
    key_rel_x_scale_m: float
    black_key_rel_y_norm: float
    white_key_rel_y_norm: float


@dataclass(frozen=True)
class SoundEventRecord:
    """Active or recently released physical note heard from the piano."""

    key_index: int
    midi: int
    onset_sec: float
    velocity: float
    release_sec: float | None = None


@dataclass(frozen=True)
class NoteEvent:
    """Physical key trigger/release event measured from MuJoCo key dynamics."""

    type: str  # "note_on" | "note_off"
    midi: int
    name: str
    key_index: int
    velocity: float
    raw_peak_vel: float
    time: float


@dataclass
class StepResult:
    """Single control-step return bundle from the embodied piano environment."""

    obs: np.ndarray
    time: float
    note_events: list[NoteEvent]
    key_depths: np.ndarray
    key_vels: np.ndarray
    key_pressed: np.ndarray
    finger_forces: np.ndarray
    tip_positions: np.ndarray
    wrist_qpos: np.ndarray
    info: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ObsLayout:
    """Named slice layout of the translation-equivariant Markov observation vector."""

    wrist_q: slice
    wrist_v: slice
    finger_q: slice
    finger_v: slice
    tip_heights: slice
    tip_x_rel: slice
    tip_y_rel: slice
    forces_norm: slice
    local_depths: slice
    local_pressed: slice
    prev_act_norm: slice
    local_key_vels: slice
    tip_z_vels: slice
    local_key_x_rel: slice
    local_key_is_black: slice
    obs_dim: int

    @classmethod
    def for_bio22(cls, local_key_window: int, act_dim: int, n_fingers: int = 5, wrist_dof: int = 5) -> ObsLayout:
        finger_dof = act_dim - wrist_dof
        c = 0

        def _take(n: int) -> slice:
            nonlocal c
            s = slice(c, c + n)
            c += n
            return s

        return cls(
            wrist_q=_take(wrist_dof),
            wrist_v=_take(wrist_dof),
            finger_q=_take(finger_dof),
            finger_v=_take(finger_dof),
            tip_heights=_take(n_fingers),
            tip_x_rel=_take(n_fingers),
            tip_y_rel=_take(n_fingers),
            forces_norm=_take(n_fingers),
            local_depths=_take(local_key_window),
            local_pressed=_take(local_key_window),
            prev_act_norm=_take(act_dim),
            local_key_vels=_take(local_key_window),
            tip_z_vels=_take(n_fingers),
            local_key_x_rel=_take(local_key_window),
            local_key_is_black=_take(local_key_window),
            obs_dim=c,
        )


def encode_goal_horizon(
    commands: list[KeyStrokeCommand],
    current_time: float,
    wrist_x: float,
    key_x_table: np.ndarray,
    key_is_black: np.ndarray,
    cfg: GoalHorizonConfig,
) -> np.ndarray:
    """Encode upcoming and active KeyStrokeCommands into a (max_events, 7) wrist-centric tensor.

    Feature order per slot:
      [0] key_rel_x_norm       : (key_x - wrist_x) / key_rel_x_scale_m
      [1] key_rel_y_norm       : black_key_rel_y_norm or white_key_rel_y_norm
      [2] is_black             : 1.0 if black key else 0.0
      [3] target_velocity      : clipped to [0, 1]
      [4] time_to_onset_norm   : (onset_sec - current_time) / lookahead_sec
      [5] remaining_hold_norm  : remaining hold duration / max_hold_sec
      [6] valid_mask           : 1.0 if slot occupied else 0.0
    """
    out = np.zeros((cfg.max_events, GOAL_FEATURE_DIM), dtype=np.float32)

    active_or_upcoming: list[tuple[float, KeyStrokeCommand]] = []
    for cmd in commands:
        end_sec = cmd.onset_sec + cmd.duration_sec
        if end_sec < current_time - cfg.past_grace_sec:
            continue
        dt_onset = cmd.onset_sec - current_time
        if dt_onset > cfg.lookahead_sec:
            continue
        active_or_upcoming.append((dt_onset, cmd))

    active_or_upcoming.sort(key=lambda item: (item[0], item[1].key_index))

    for slot_idx, (dt_onset, cmd) in enumerate(active_or_upcoming[: cfg.max_events]):
        kx = float(key_x_table[cmd.key_index])
        is_blk = bool(key_is_black[cmd.key_index])
        end_sec = cmd.onset_sec + cmd.duration_sec
        rem_hold = max(0.0, min(cmd.duration_sec, end_sec - max(current_time, cmd.onset_sec)))

        out[slot_idx, 0] = float((kx - wrist_x) / cfg.key_rel_x_scale_m)
        out[slot_idx, 1] = cfg.black_key_rel_y_norm if is_blk else cfg.white_key_rel_y_norm
        out[slot_idx, 2] = 1.0 if is_blk else 0.0
        out[slot_idx, 3] = float(np.clip(cmd.target_velocity, 0.0, 1.0))
        out[slot_idx, 4] = float(np.clip(dt_onset / cfg.lookahead_sec, -1.0, 1.0))
        out[slot_idx, 5] = float(np.clip(rem_hold / cfg.max_hold_sec, 0.0, 1.0))
        out[slot_idx, 6] = 1.0

    return out


def encode_heard_sound(
    records: list[SoundEventRecord],
    current_time: float,
    wrist_x: float,
    key_x_table: np.ndarray,
    key_is_black: np.ndarray,
    cfg: HeardSoundConfig,
) -> np.ndarray:
    """Encode active and recently released physical SoundEventRecords into a (max_events, 7) tensor.

    Symmetric to encode_goal_horizon() in the same wrist-centric equivariant frame:
      [0] key_rel_x_norm        : (key_x - wrist_x) / key_rel_x_scale_m
      [1] key_rel_y_norm        : black_key_rel_y_norm or white_key_rel_y_norm
      [2] is_black              : 1.0 if black key else 0.0
      [3] heard_velocity        : clipped to [0, 1]
      [4] time_since_onset_norm : clip(current_time - onset_sec, 0, max_since_onset_sec) / max_since_onset_sec
      [5] ringing_or_echo       : 1.0 while ringing, linear decay to 0.0 over echo_decay_sec after release
      [6] valid_mask            : 1.0 if slot occupied else 0.0
    """
    out = np.zeros((cfg.max_events, HEARD_FEATURE_DIM), dtype=np.float32)

    audible: list[tuple[int, float, float, SoundEventRecord]] = []
    for rec in records:
        if rec.onset_sec > current_time:
            continue
        if rec.release_sec is None:
            sustain = 1.0
            priority_group = 0
            recency_key = -rec.onset_sec
        else:
            dt_rel = current_time - rec.release_sec
            if dt_rel < 0.0:
                sustain = 1.0
                priority_group = 0
                recency_key = -rec.onset_sec
            elif dt_rel >= cfg.echo_decay_sec or cfg.echo_decay_sec <= 0.0:
                continue
            else:
                sustain = float(1.0 - dt_rel / cfg.echo_decay_sec)
                priority_group = 1
                recency_key = -rec.release_sec
        audible.append((priority_group, recency_key, sustain, rec))

    audible.sort(key=lambda item: (item[0], item[1], item[3].key_index))

    for slot_idx, (_, _, sustain, rec) in enumerate(audible[: cfg.max_events]):
        kx = float(key_x_table[rec.key_index])
        is_blk = bool(key_is_black[rec.key_index])
        since_onset = max(0.0, current_time - rec.onset_sec)

        out[slot_idx, 0] = float((kx - wrist_x) / cfg.key_rel_x_scale_m)
        out[slot_idx, 1] = cfg.black_key_rel_y_norm if is_blk else cfg.white_key_rel_y_norm
        out[slot_idx, 2] = 1.0 if is_blk else 0.0
        out[slot_idx, 3] = float(np.clip(rec.velocity, 0.0, 1.0))
        out[slot_idx, 4] = float(np.clip(since_onset / cfg.max_since_onset_sec, 0.0, 1.0))
        out[slot_idx, 5] = float(np.clip(sustain, 0.0, 1.0))
        out[slot_idx, 6] = 1.0

    return out
