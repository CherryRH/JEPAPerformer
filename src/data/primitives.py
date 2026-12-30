"""Task-agnostic, high-contrast keyboard motor primitive generator emitting KeyStrokeCommands."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from src.contracts import KeyStrokeCommand
from src.env import Piano88Bio22Env

DEFAULT_PRIMITIVES_CONFIG_PATH = Path("configs/data/primitives_base.yaml")
PRIMITIVE_CATEGORIES = (
    "velocity_gradients",
    "duration_articulation",
    "chords_polyphony",
    "leaps_transitions",
    "mixed_random",
)


@dataclass(frozen=True)
class PrimitiveEpisode:
    category: str
    commands: list[KeyStrokeCommand]
    initial_wrist_x: float
    duration_sec: float


@dataclass(frozen=True)
class PrimitivesConfig:
    env_config_path: str
    lead_in_sec: float
    tail_sec: float
    duration_sec: float
    midi_range: tuple[int, int]
    category_weights: dict[str, float]
    velocity_min: float
    velocity_max: float
    staccato_dur_range: tuple[float, float]
    legato_dur_range: tuple[float, float]
    default_dur_range: tuple[float, float]
    ioi_range: tuple[float, float]
    local_span_semitones: int
    leap_semitones_range: tuple[int, int]
    chord_size_range: tuple[int, int]
    chord_max_span_semitones: int
    stagger_offset_range: tuple[float, float]
    stagger_prob: float
    white_keys_only: bool = False


def load_primitives_config(path: str | Path = DEFAULT_PRIMITIVES_CONFIG_PATH) -> PrimitivesConfig:
    with Path(path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    ep = raw["episode"]
    p = raw["params"]
    return PrimitivesConfig(
        env_config_path=str(raw["env_config_path"]),
        lead_in_sec=float(ep["lead_in_sec"]),
        tail_sec=float(ep["tail_sec"]),
        duration_sec=float(ep["duration_sec"]),
        midi_range=(int(ep["midi_range"][0]), int(ep["midi_range"][1])),
        category_weights={k: float(v) for k, v in raw["category_weights"].items()},
        velocity_min=float(p["velocity_min"]),
        velocity_max=float(p["velocity_max"]),
        staccato_dur_range=(float(p["staccato_dur_range"][0]), float(p["staccato_dur_range"][1])),
        legato_dur_range=(float(p["legato_dur_range"][0]), float(p["legato_dur_range"][1])),
        default_dur_range=(float(p["default_dur_range"][0]), float(p["default_dur_range"][1])),
        ioi_range=(float(p["ioi_range"][0]), float(p["ioi_range"][1])),
        local_span_semitones=int(p["local_span_semitones"]),
        leap_semitones_range=(int(p["leap_semitones_range"][0]), int(p["leap_semitones_range"][1])),
        chord_size_range=(int(p["chord_size_range"][0]), int(p["chord_size_range"][1])),
        chord_max_span_semitones=int(p["chord_max_span_semitones"]),
        stagger_offset_range=(float(p["stagger_offset_range"][0]), float(p["stagger_offset_range"][1])),
        stagger_prob=float(p["stagger_prob"]),
        white_keys_only=bool(ep.get("white_keys_only", False)),
    )


def sample_primitive_episode(
    env: Piano88Bio22Env,
    cfg: PrimitivesConfig,
    rng: np.random.Generator,
    category: str | None = None,
    duration_sec: float | None = None,
) -> PrimitiveEpisode:
    """Sample high-contrast keyboard motor primitive sequences (zero locked songs)."""
    if category is None:
        names = list(PRIMITIVE_CATEGORIES)
        probs = np.array([cfg.category_weights[k] for k in names], dtype=np.float64)
        probs /= probs.sum()
        category = str(rng.choice(names, p=probs))

    total_dur = cfg.duration_sec if duration_sec is None else float(duration_sec)
    m_lo, m_hi = cfg.midi_range
    white_only = cfg.white_keys_only or (not env.cfg.keyboard.enable_black_keys)
    valid_midis = [
        m for m in range(m_lo, m_hi + 1) if (not white_only) or (not env.midi_to_key[m].is_black)
    ]

    def _snap_midi(midi: int) -> int:
        m = int(np.clip(midi, m_lo, m_hi))
        if not white_only or not env.midi_to_key[m].is_black:
            return m
        # Snap to nearest valid white key
        return min(valid_midis, key=lambda wm: abs(wm - m))

    anchor_midi = _snap_midi(int(rng.integers(m_lo + 4, m_hi - 4)))
    span = cfg.local_span_semitones
    cmds: list[KeyStrokeCommand] = []

    def _add_cmd(midi: int, onset: float, dur: float, vel: float) -> None:
        m = _snap_midi(midi)
        k = env.midi_to_key[m]
        max_d = max(0.05, total_dur - cfg.tail_sec * 0.5 - onset)
        clipped_d = min(float(dur), max_d)
        if clipped_d < 0.04:
            return
        cmds.append(
            KeyStrokeCommand(
                key_index=k.index,
                midi=k.midi,
                onset_sec=round(float(onset), 4),
                duration_sec=round(clipped_d, 4),
                target_velocity=round(float(np.clip(vel, cfg.velocity_min, cfg.velocity_max)), 3),
            )
        )

    t = cfg.lead_in_sec
    end_limit = total_dur - cfg.tail_sec
    cur_center = anchor_midi
    vel_ramp = np.linspace(cfg.velocity_min, cfg.velocity_max, 4)

    while t < end_limit:
        mode = category
        if mode == "mixed_random":
            mode = str(rng.choice(PRIMITIVE_CATEGORIES[:4]))

        if mode == "velocity_gradients":
            # Distinct dynamic contour on a fixed key or 2-note motif: crescendo, decrescendo, or pp<->ff accents
            pattern = int(rng.integers(0, 3))
            base_m = int(cur_center + rng.integers(-span // 2, span // 2 + 1))
            use_motif = bool(rng.random() < 0.4)
            motif = [base_m, int(np.clip(base_m + rng.choice([-2, 2, 4]), m_lo, m_hi))] if use_motif else [base_m]
            if pattern == 0:
                vels = list(vel_ramp)
            elif pattern == 1:
                vels = list(vel_ramp[::-1])
            else:
                vels = [cfg.velocity_min, cfg.velocity_max, cfg.velocity_min, cfg.velocity_max]
            ioi = float(rng.uniform(cfg.ioi_range[0], cfg.ioi_range[1]))
            dur = float(min(ioi * 0.72, rng.uniform(cfg.default_dur_range[0], cfg.default_dur_range[1])))
            for i, v in enumerate(vels):
                if t >= end_limit:
                    break
                _add_cmd(motif[i % len(motif)], t, dur, float(v))
                t += ioi
            t += 0.14

        elif mode == "duration_articulation":
            # Stark contrast: ultra-short staccato bursts vs long sustained holds (0.8-1.5s) vs seamless legato
            sub = int(rng.integers(0, 3))
            if sub == 0:
                # Staccato burst (3 crisp short notes with clear silence gaps)
                for _ in range(3):
                    if t >= end_limit:
                        break
                    midi = int(cur_center + rng.integers(-span // 2, span // 2 + 1))
                    dur = float(rng.uniform(cfg.staccato_dur_range[0], cfg.staccato_dur_range[1]))
                    vel = float(rng.uniform(0.45, 0.85))
                    _add_cmd(midi, t, dur, vel)
                    t += dur + float(rng.uniform(0.18, 0.28))
            elif sub == 1:
                # Long sustained hold (0.80 - 1.50s)
                midi = int(cur_center + rng.integers(-span // 2, span // 2 + 1))
                dur = float(rng.uniform(cfg.legato_dur_range[0], cfg.legato_dur_range[1]))
                vel = float(rng.uniform(0.40, 0.80))
                _add_cmd(midi, t, dur, vel)
                t += dur + 0.16
            else:
                # Seamless legato pair (second note starts right at release of first)
                m1 = int(cur_center + rng.integers(-span // 2, span // 2 + 1))
                m2 = int(np.clip(m1 + rng.choice([-3, -2, 2, 3, 4]), m_lo, m_hi))
                d1 = float(rng.uniform(0.40, 0.75))
                d2 = float(rng.uniform(0.45, 0.85))
                vel = float(rng.uniform(0.45, 0.78))
                _add_cmd(m1, t, d1, vel)
                if t + d1 < end_limit:
                    _add_cmd(m2, t + d1, d2, vel)
                t += d1 + d2 + 0.16

        elif mode == "chords_polyphony":
            low_m = int(np.clip(cur_center - 3, m_lo, m_hi - cfg.chord_max_span_semitones))
            hi_m = min(m_hi, low_m + cfg.chord_max_span_semitones)
            pool = [m for m in valid_midis if low_m <= m <= hi_m]
            rng.shuffle(pool)
            n_notes = int(rng.integers(cfg.chord_size_range[0], cfg.chord_size_range[1] + 1))
            chosen: list[int] = []
            for m in pool:
                if all(abs(m - c) >= 2 for c in chosen):
                    chosen.append(m)
                if len(chosen) >= n_notes:
                    break
            chosen.sort()

            if bool(rng.random() < cfg.stagger_prob) and len(chosen) >= 2:
                # True pedal-point polyphony: hold anchor key 1.0-1.6s while another finger plays 3 short notes
                anchor = chosen[0]
                upper_pool = chosen[1:]
                hold_dur = float(rng.uniform(1.00, 1.55))
                _add_cmd(anchor, t, hold_dur, float(rng.uniform(0.50, 0.82)))
                sub_t = t + float(rng.uniform(cfg.stagger_offset_range[0], cfg.stagger_offset_range[1]))
                step_idx = 0
                while sub_t < min(end_limit, t + hold_dur - 0.12) and step_idx < 3:
                    um = upper_pool[step_idx % len(upper_pool)]
                    sdur = float(rng.uniform(0.12, 0.24))
                    _add_cmd(um, sub_t, sdur, float(rng.uniform(0.35, 0.88)))
                    sub_t += float(rng.uniform(0.26, 0.38))
                    step_idx += 1
                t += hold_dur + 0.18
            else:
                # Sustained block chord (0.60 - 1.15s)
                dur = float(rng.uniform(0.60, 1.15))
                vel = float(rng.uniform(0.42, 0.88))
                for m in chosen:
                    _add_cmd(m, t, dur, vel)
                t += dur + 0.20

        else:  # leaps_transitions
            # Deliberate wide alternating leaps (7-15 semitones) with clear air-time for wrist pre-positioning
            direction = -1 if cur_center > (m_lo + m_hi) // 2 else 1
            leap = int(rng.integers(cfg.leap_semitones_range[0], cfg.leap_semitones_range[1] + 1))
            target_center = int(np.clip(cur_center + direction * leap, m_lo + 3, m_hi - 3))
            pair = [cur_center, target_center]
            for i in range(4):
                if t >= end_limit:
                    break
                c_m = pair[i % 2]
                midi = int(c_m + rng.integers(-2, 3))
                dur = float(rng.uniform(0.18, 0.32))
                vel = float(rng.uniform(0.45, 0.88))
                _add_cmd(midi, t, dur, vel)
                t += dur + float(rng.uniform(0.24, 0.36))
            cur_center = target_center

    cmds.sort(key=lambda c: (c.onset_sec, c.key_index))
    init_wx = float(env.midi_to_key[anchor_midi].x)
    return PrimitiveEpisode(
        category=category,
        commands=cmds,
        initial_wrist_x=init_wx,
        duration_sec=total_dur,
    )
