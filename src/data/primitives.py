"""Task-agnostic keyboard motor primitive generator emitting Tier-1 KeyStrokeCommand streams."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from src.contracts import KeyStrokeCommand
from src.env import Piano88Bio22Env, load_env_config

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
    )


def sample_primitive_episode(
    env: Piano88Bio22Env,
    cfg: PrimitivesConfig,
    rng: np.random.Generator,
    category: str | None = None,
    duration_sec: float | None = None,
) -> PrimitiveEpisode:
    """Sample a keyboard motor primitive sequence as pure KeyStrokeCommands (zero locked songs)."""
    if category is None:
        names = list(PRIMITIVE_CATEGORIES)
        probs = np.array([cfg.category_weights[k] for k in names], dtype=np.float64)
        probs /= probs.sum()
        category = str(rng.choice(names, p=probs))

    total_dur = cfg.duration_sec if duration_sec is None else float(duration_sec)
    m_lo, m_hi = cfg.midi_range
    anchor_midi = int(rng.integers(m_lo + 4, m_hi - 4))
    span = cfg.local_span_semitones
    cmds: list[KeyStrokeCommand] = []

    def _add_cmd(midi: int, onset: float, dur: float, vel: float) -> None:
        m = int(np.clip(midi, m_lo, m_hi))
        k = env.midi_to_key[m]
        cmds.append(
            KeyStrokeCommand(
                key_index=k.index,
                midi=k.midi,
                onset_sec=round(float(onset), 4),
                duration_sec=round(float(dur), 4),
                target_velocity=round(float(np.clip(vel, cfg.velocity_min, cfg.velocity_max)), 3),
            )
        )

    t = cfg.lead_in_sec
    end_limit = total_dur - cfg.tail_sec
    cur_center = anchor_midi
    vel_levels = np.linspace(cfg.velocity_min, cfg.velocity_max, 4)

    while t < end_limit:
        ioi = float(rng.uniform(cfg.ioi_range[0], cfg.ioi_range[1]))
        mode = category
        if mode == "mixed_random":
            mode = str(rng.choice(PRIMITIVE_CATEGORIES[:4]))

        if mode == "velocity_gradients":
            midi = int(cur_center + rng.integers(-span // 2, span // 2 + 1))
            vel = float(rng.choice(vel_levels) + rng.uniform(-0.05, 0.05))
            dur = float(rng.uniform(cfg.default_dur_range[0], min(cfg.default_dur_range[1], ioi * 0.85)))
            _add_cmd(midi, t, dur, vel)
            t += ioi

        elif mode == "duration_articulation":
            midi = int(cur_center + rng.integers(-span // 2, span // 2 + 1))
            vel = float(rng.uniform(cfg.velocity_min, cfg.velocity_max))
            if rng.random() < 0.5:
                dur = float(rng.uniform(cfg.staccato_dur_range[0], cfg.staccato_dur_range[1]))
                step_dt = max(ioi, dur + 0.12)
            else:
                dur = float(rng.uniform(cfg.legato_dur_range[0], cfg.legato_dur_range[1]))
                step_dt = max(ioi, dur + 0.06)
            _add_cmd(midi, t, dur, vel)
            t += step_dt

        elif mode == "chords_polyphony":
            n_notes = int(rng.integers(cfg.chord_size_range[0], cfg.chord_size_range[1] + 1))
            low_m = int(np.clip(cur_center - 3, m_lo, m_hi - cfg.chord_max_span_semitones))
            # Pick distinct notes spaced by at least 2 semitones to avoid impossible adjacent collisions
            pool = list(range(low_m, min(m_hi, low_m + cfg.chord_max_span_semitones) + 1))
            chosen: list[int] = []
            rng.shuffle(pool)
            for m in pool:
                if all(abs(m - c) >= 2 for c in chosen):
                    chosen.append(m)
                if len(chosen) >= n_notes:
                    break
            chosen.sort()
            vel = float(rng.uniform(cfg.velocity_min + 0.1, cfg.velocity_max))
            base_dur = float(rng.uniform(cfg.default_dur_range[0] + 0.08, cfg.legato_dur_range[1]))
            staggered = bool(rng.random() < cfg.stagger_prob) and len(chosen) >= 2
            for idx, m in enumerate(chosen):
                if staggered and idx > 0:
                    off = float(rng.uniform(cfg.stagger_offset_range[0], cfg.stagger_offset_range[1]))
                    _add_cmd(m, t + off, max(0.10, base_dur - off * 0.5), vel)
                else:
                    _add_cmd(m, t, base_dur, vel)
            t += max(ioi, base_dur + 0.14)

        else:  # leaps_transitions
            direction = -1 if (cur_center > (m_lo + m_hi) // 2 and rng.random() < 0.7) else (
                1 if (cur_center < (m_lo + m_hi) // 2 and rng.random() < 0.7) else int(rng.choice([-1, 1]))
            )
            leap = int(rng.integers(cfg.leap_semitones_range[0], cfg.leap_semitones_range[1] + 1))
            cur_center = int(np.clip(cur_center + direction * leap, m_lo + 3, m_hi - 3))
            # Play 2-3 notes in the new hand position before leaping again
            burst = int(rng.integers(2, 4))
            for _ in range(burst):
                if t >= end_limit:
                    break
                midi = int(cur_center + rng.integers(-3, 4))
                vel = float(rng.uniform(cfg.velocity_min, cfg.velocity_max))
                dur = float(rng.uniform(cfg.default_dur_range[0], cfg.default_dur_range[1]))
                _add_cmd(midi, t, dur, vel)
                t += ioi

    cmds.sort(key=lambda c: (c.onset_sec, c.key_index))
    init_wx = float(env.midi_to_key[anchor_midi].x)
    return PrimitiveEpisode(
        category=category,
        commands=cmds,
        initial_wrist_x=init_wx,
        duration_sec=total_dur,
    )
