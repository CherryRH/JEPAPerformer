"""Standard Hanon: The Virtuoso Pianist (Part I, Exercises No. 1-20, Right Hand) on 88 keys.

Each exercise shifts a characteristic 8-note diatonic pattern step-by-step across the keyboard
(C4 -> C6 ascending, then descending back to C4), testing finger independence, 6th splay,
and smooth 把位 (hand-position) progression.
  - Train split: Hanon No. 1 - 15
  - Zero-Shot held-out split: Hanon No. 16 - 20
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from jepa_performer.instruments.piano_88key.env import LOCAL_KEY_WINDOW
from jepa_performer.instruments.piano_88key.scene_builder import KEY88_DEFS, MIDI_TO_KEY88, WHITE_PITCH

# Diatonic C-major scale MIDI notes across full 88 keys (A0..C8)
C_MAJOR_WHITE_MIDIS = [k.midi for k in KEY88_DEFS if not k.is_black]
C4_WHITE_IDX = C_MAJOR_WHITE_MIDIS.index(60)  # Index of Middle C4 among 52 white keys (index 23)
KEY88_XS = np.array([k.x for k in KEY88_DEFS], dtype=np.float32)

P2_LOOKAHEAD_OFFSETS = (0.0, 0.02, 0.06, 0.14, 0.26, 0.44)
P2_STEP_DIM = LOCAL_KEY_WINDOW + 5 + 15  # 15 local semitones + 5 chord/overflow + 5*3 fingertip-aligned = 35
P2_SCORE_DIM = len(P2_LOOKAHEAD_OFFSETS) * P2_STEP_DIM + 8  # 6 * 35 + 8 = 218


@dataclass(frozen=True)
class ScoreNote88:
    midi: int  # 21..108
    start_beat: float
    duration_beats: float
    velocity: float = 0.75

    @property
    def key_idx(self) -> int:
        return self.midi - 21

    @property
    def name(self) -> str:
        return MIDI_TO_KEY88[self.midi].name

    @property
    def x(self) -> float:
        return MIDI_TO_KEY88[self.midi].x

    @property
    def is_black(self) -> bool:
        return MIDI_TO_KEY88[self.midi].is_black

    @property
    def end_beat(self) -> float:
        return self.start_beat + self.duration_beats


@dataclass(frozen=True)
class Piece88:
    id: str
    title: str
    subtitle: str
    default_bpm: float
    lead_in_beats: float
    notes: list[ScoreNote88]
    split: str = "train"  # "train" | "zero-shot"

    @property
    def total_beats(self) -> float:
        if not self.notes:
            return self.lead_in_beats + 4.0
        return max(n.end_beat for n in self.notes) + 2.0

    def duration_seconds(self, bpm: float | None = None) -> float:
        tempo = bpm if bpm is not None else self.default_bpm
        return self.total_beats * (60.0 / tempo)

    def to_dict(self, bpm: float | None = None) -> dict[str, Any]:
        tempo = bpm if bpm is not None else self.default_bpm
        sec_per_beat = 60.0 / tempo
        min_midi = min(n.midi for n in self.notes) if self.notes else 60
        max_midi = max(n.midi for n in self.notes) if self.notes else 72
        return {
            "id": self.id,
            "title": self.title,
            "subtitle": self.subtitle,
            "split": self.split,
            "default_bpm": self.default_bpm,
            "bpm": tempo,
            "lead_in_beats": self.lead_in_beats,
            "total_beats": self.total_beats,
            "duration_sec": round(self.total_beats * sec_per_beat, 3),
            "n_keys": 88,
            "min_midi": min_midi,
            "max_midi": max_midi,
            "notes": [
                {
                    "pitch_idx": n.key_idx,
                    "midi": n.midi,
                    "name": n.name,
                    "start_beat": n.start_beat,
                    "duration_beats": n.duration_beats,
                    "start_sec": round(n.start_beat * sec_per_beat, 4),
                    "end_sec": round(n.end_beat * sec_per_beat, 4),
                    "velocity": n.velocity,
                }
                for n in self.notes
            ],
        }

    def sample_target_state(self, time_sec: float, bpm: float | None = None) -> tuple[np.ndarray, list[ScoreNote88]]:
        """Return (active_mask[88], list_of_active_notes) at `time_sec`."""
        tempo = bpm if bpm is not None else self.default_bpm
        beat = time_sec * (tempo / 60.0)
        active = np.zeros(88, dtype=np.float32)
        active_notes: list[ScoreNote88] = []
        for n in self.notes:
            if n.start_beat <= beat < n.end_beat:
                active[n.key_idx] = 1.0
                active_notes.append(n)
        return active, active_notes

    def get_egocentric_score_features(
        self,
        time_sec: float,
        bpm: float,
        wrist_x: float,
        tip_xs: np.ndarray,
        lookahead_offsets: tuple[float, ...] = P2_LOOKAHEAD_OFFSETS,
    ) -> np.ndarray:
        """Polyphonic, black-key-aware, strictly translation-equivariant egocentric score features (128D).

        Anchored on the same 15-semitone local key window centered at `wrist_x` as `env._get_obs()`.
        For each of the 6 multi-scale lookahead steps (6 * 20 = 120 floats):
          - [0:15]  local 15-semitone velocity-weighted polyphonic target mask (supports chords & black keys)
          - [15]    left overflow pull (strength/distance of active notes left of the 15-key window)
          - [16]    right overflow pull (strength/distance of active notes right of the 15-key window)
          - [17]    active chord centroid dx relative to wrist_x (normalized by 6 * WHITE_PITCH)
          - [18]    active chord horizontal span (normalized by 8 * WHITE_PITCH)
          - [19]    has_black flag (1.0 if any active note at this lookahead step is a black key)
        Plus 8 global timing & anticipation cues:
          - time_to_next_onset_norm, note_remaining_norm, is_onset_soon, active_count_norm,
            next_centroid_dx, next_has_black, next_span_x, target_velocity
        Total = 128 floats (100% invariant to octave position across all 88 keys!).
        """
        sec_per_beat = 60.0 / bpm
        n_steps = len(lookahead_offsets)
        half = LOCAL_KEY_WINDOW // 2
        center_idx = int(np.argmin(np.abs(KEY88_XS - wrist_x)))

        feats = np.zeros((n_steps, P2_STEP_DIM), dtype=np.float32)
        scale_w = 6.0 * WHITE_PITCH
        scale_f = 3.0 * WHITE_PITCH
        scale_span = 8.0 * WHITE_PITCH
        sigma_under = 0.011  # 11mm sharp Gaussian directly under each fingertip

        for k, offset in enumerate(lookahead_offsets):
            beat_q = (time_sec + offset) / sec_per_beat
            active_step_notes: list[ScoreNote88] = []
            has_black = False
            left_ov = 0.0
            right_ov = 0.0
            for n in self.notes:
                if n.start_beat <= beat_q < n.end_beat:
                    rel = n.key_idx - center_idx
                    if -half <= rel <= half:
                        feats[k, rel + half] = max(feats[k, rel + half], float(n.velocity))
                    elif rel < -half:
                        left_ov = max(left_ov, float(np.clip((-half - rel) / 12.0 + 0.35, 0.0, 2.0)))
                    else:
                        right_ov = max(right_ov, float(np.clip((rel - half) / 12.0 + 0.35, 0.0, 2.0)))
                    active_step_notes.append(n)
                    if n.is_black:
                        has_black = True

            feats[k, LOCAL_KEY_WINDOW] = left_ov
            feats[k, LOCAL_KEY_WINDOW + 1] = right_ov
            if active_step_notes:
                active_xs = [n.x for n in active_step_notes]
                cx = float(np.mean(active_xs))
                span = float(max(active_xs) - min(active_xs))
                feats[k, LOCAL_KEY_WINDOW + 2] = float(np.clip((cx - wrist_x) / scale_w, -2.5, 2.5))
                feats[k, LOCAL_KEY_WINDOW + 3] = float(np.clip(span / scale_span, 0.0, 2.0))
                feats[k, LOCAL_KEY_WINDOW + 4] = 1.0 if has_black else 0.0

                # Parameter-free fingertip-aligned projection: for each finger f in 0..4,
                # expose (under_activation, nearest_target_dx, nearest_target_is_black)
                base_f = LOCAL_KEY_WINDOW + 5
                for f in range(5):
                    fx = float(tip_xs[f])
                    under_val = 0.0
                    best_dx = 1e9
                    best_note = active_step_notes[0]
                    for n in active_step_notes:
                        dx = n.x - fx
                        g = float(n.velocity) * float(np.exp(-((dx / sigma_under) ** 2)))
                        if g > under_val:
                            under_val = g
                        if abs(dx) < abs(best_dx):
                            best_dx = dx
                            best_note = n
                    feats[k, base_f + 3 * f] = under_val
                    feats[k, base_f + 3 * f + 1] = float(np.clip(best_dx / scale_f, -2.5, 2.5))
                    feats[k, base_f + 3 * f + 2] = 1.0 if best_note.is_black else 0.0

        # Global timing, remaining duration, and next-onset chord anticipation
        cur_beat = time_sec / sec_per_beat
        cur_active = [n for n in self.notes if n.start_beat <= cur_beat < n.end_beat]
        note_remaining = (
            max((n.end_beat - cur_beat) * sec_per_beat for n in cur_active) if cur_active else 0.0
        )

        # Find earliest upcoming onset beat strictly after cur_beat
        next_beat: float | None = None
        for n in self.notes:
            if n.start_beat > cur_beat + 1e-6:
                if next_beat is None or n.start_beat < next_beat:
                    next_beat = n.start_beat
        next_notes = (
            [n for n in self.notes if next_beat is not None and abs(n.start_beat - next_beat) < 1e-4]
            if next_beat is not None
            else []
        )
        time_to_next_onset = (next_beat - cur_beat) * sec_per_beat if next_beat is not None else 0.5

        ref_notes = cur_active if cur_active else next_notes
        target_vel = float(np.mean([n.velocity for n in ref_notes])) if ref_notes else 0.0

        if next_notes:
            nx = [n.x for n in next_notes]
            next_cx = float(np.clip((float(np.mean(nx)) - wrist_x) / scale_w, -2.5, 2.5))
            next_has_black = 1.0 if any(n.is_black for n in next_notes) else 0.0
            next_span = float(np.clip((max(nx) - min(nx)) / scale_span, 0.0, 2.0))
        else:
            next_cx, next_has_black, next_span = 0.0, 0.0, 0.0

        timing = np.array(
            [
                float(np.clip(time_to_next_onset / 0.5, 0.0, 1.0)),
                float(np.clip(note_remaining / 0.5, 0.0, 1.0)),
                1.0 if time_to_next_onset <= 0.06 else 0.0,
                float(np.clip(len(cur_active) / 4.0, 0.0, 1.0)),
                next_cx,
                next_has_black,
                next_span,
                target_vel,
            ],
            dtype=np.float32,
        )
        return np.concatenate([feats.reshape(-1), timing]).astype(np.float32)


# Authentic Hanon Part I (No. 1-20) right-hand diatonic patterns (relative white-key degrees):
# Each tuple: (number, name_cn, asc_pattern, desc_pattern)
HANON_PATTERNS: list[tuple[int, str, list[int], list[int]]] = [
    (1, "哈农 No.1 · 1-2指扩指上行", [0, 2, 3, 4, 5, 4, 3, 2], [5, 3, 2, 1, 0, 1, 2, 3]),
    (2, "哈农 No.2 · 3-4指独立强化", [0, 2, 5, 4, 3, 4, 2, 3], [5, 3, 0, 1, 2, 1, 3, 2]),
    (3, "哈农 No.3 · 2-3-4指交替", [0, 2, 5, 4, 3, 2, 3, 4], [5, 3, 0, 1, 2, 3, 2, 1]),
    (4, "哈农 No.4 · 3-4-5指连奏", [0, 1, 0, 2, 5, 4, 3, 2], [5, 4, 5, 3, 0, 1, 2, 3]),
    (5, "哈农 No.5 · 全五指均匀跑动", [0, 5, 4, 5, 3, 4, 2, 3], [5, 0, 1, 0, 2, 1, 3, 2]),
    (6, "哈农 No.6 · 五指反复锚点", [0, 5, 4, 5, 3, 5, 2, 5], [5, 0, 1, 0, 2, 0, 3, 0]),
    (7, "哈农 No.7 · 3-4-5指灵活波浪", [0, 2, 1, 3, 2, 4, 3, 5], [5, 3, 4, 2, 3, 1, 2, 0]),
    (8, "哈农 No.8 · 三度交替推进", [0, 2, 4, 3, 5, 4, 3, 2], [5, 3, 1, 2, 0, 1, 2, 3]),
    (9, "哈农 No.9 · 4-5指伸张", [0, 2, 3, 2, 4, 3, 5, 4], [5, 3, 2, 3, 1, 2, 0, 1]),
    (10, "哈农 No.10 · 3-4指颤音预备", [0, 5, 4, 3, 2, 3, 2, 3], [5, 0, 1, 2, 3, 2, 3, 2]),
    (11, "哈农 No.11 · 4-5指颤音预备", [0, 2, 5, 4, 5, 4, 3, 4], [5, 3, 0, 1, 0, 1, 2, 1]),
    (12, "哈农 No.12 · 1-5指大跨度", [5, 0, 2, 1, 0, 1, 2, 1], [0, 5, 3, 4, 5, 4, 3, 4]),
    (13, "哈农 No.13 · 3-4-5指分解", [2, 0, 3, 1, 4, 2, 3, 1], [3, 5, 2, 4, 1, 3, 2, 4]),
    (14, "哈农 No.14 · 3-4指快速折返", [0, 1, 3, 2, 3, 2, 4, 3], [5, 4, 2, 3, 2, 3, 1, 2]),
    (15, "哈农 No.15 · 1-2指跳跃伸展", [0, 2, 1, 3, 2, 4, 3, 5], [5, 3, 4, 2, 3, 1, 2, 0]),
    # Zero-Shot held-out Hanon exercises (No. 16-20)
    (16, "哈农 No.16 · 3-5指扩指 [零样本]", [0, 2, 1, 2, 5, 4, 3, 4], [5, 3, 4, 3, 0, 1, 2, 1]),
    (17, "哈农 No.17 · 3-4-5指三度扩展 [零样本]", [0, 2, 4, 3, 5, 4, 3, 4], [5, 3, 1, 2, 0, 1, 2, 1]),
    (18, "哈农 No.18 · 全指交叉模进 [零样本]", [0, 1, 3, 2, 4, 3, 2, 1], [5, 4, 2, 3, 1, 2, 3, 4]),
    (19, "哈农 No.19 · 五指跳进回环 [零样本]", [0, 5, 3, 4, 5, 3, 4, 2], [5, 0, 2, 1, 0, 2, 1, 3]),
    (20, "哈农 No.20 · 六度综合扩展 [零样本]", [0, 2, 4, 5, 4, 3, 2, 1], [5, 3, 1, 0, 1, 2, 3, 4]),
]


KEY_NAMES_12 = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
MAJOR_SCALE_SEMITONES = [0, 2, 4, 5, 7, 9, 11]


def build_hanon_exercise(
    number: int,
    n_bars_asc: int = 8,
    start_white_idx: int = C4_WHITE_IDX,
    note_beats: float = 0.5,
    bpm: float = 92.0,
    transpose_semitones: int = 0,
    piece_id: str | None = None,
    split_override: str | None = None,
) -> Piece88:
    """Build a standard Hanon exercise ascending `n_bars_asc` diatonic steps then descending back.

    Setting `transpose_semitones` in 1..11 transposes the exercise into any of the 12 major keys,
    introducing authentic black-key patterns across the 88-key keyboard.
    """
    meta = next(p for p in HANON_PATTERNS if p[0] == number)
    num, title_cn, asc_pat, desc_pat = meta
    split = split_override if split_override is not None else ("zero-shot" if num >= 16 else "train")

    notes: list[ScoreNote88] = []
    cursor = 1.0
    gate = 0.80

    def _to_midi(w_idx: int) -> int:
        base_m = C_MAJOR_WHITE_MIDIS[int(np.clip(w_idx, 0, len(C_MAJOR_WHITE_MIDIS) - 1))]
        return int(np.clip(base_m + transpose_semitones, 21, 108))

    # Ascending bars
    for bar in range(n_bars_asc):
        base = start_white_idx + bar
        for deg in asc_pat:
            midi = _to_midi(base + deg)
            notes.append(ScoreNote88(midi=midi, start_beat=cursor, duration_beats=note_beats * gate, velocity=0.76))
            cursor += note_beats

    # Descending bars
    for bar in range(n_bars_asc - 1, -1, -1):
        base = start_white_idx + bar
        for deg in desc_pat:
            midi = _to_midi(base + deg)
            notes.append(ScoreNote88(midi=midi, start_beat=cursor, duration_beats=note_beats * gate, velocity=0.74))
            cursor += note_beats

    # Final tonic resolution note
    final_midi = _to_midi(start_white_idx)
    notes.append(ScoreNote88(midi=final_midi, start_beat=cursor, duration_beats=1.5, velocity=0.82))

    key_label = KEY_NAMES_12[transpose_semitones % 12]
    pid = piece_id if piece_id is not None else f"hanon_{num:02d}"
    title_suffix = f" ({key_label} Major)" if transpose_semitones != 0 else f" (Hanon #{num})"
    return Piece88(
        id=pid,
        title=f"{title_cn}{title_suffix}",
        subtitle=f"{key_label}大调右手哈农 · {'零样本测试集' if 'zero-shot' in split else '训练集'} · {len(notes)} 音符",
        default_bpm=bpm,
        lead_in_beats=1.0,
        notes=notes,
        split=split,
    )


def build_hanon_repertoire(n_bars_asc: int = 8) -> dict[str, Piece88]:
    """Build all 20 standard Hanon Part-I exercises on the 88-key piano."""
    return {f"hanon_{num:02d}": build_hanon_exercise(num, n_bars_asc=n_bars_asc) for num, _, _, _ in HANON_PATTERNS}


def _diatonic_midi(root_midi: int, degree: int) -> int:
    oct_shift, deg_mod = divmod(degree, 7)
    return int(np.clip(root_midi + 12 * oct_shift + MAJOR_SCALE_SEMITONES[deg_mod], 21, 108))


def build_p2_zero_shot_pieces() -> dict[str, Piece88]:
    """Build 5 Zero-Shot P2 evaluation pieces testing black keys (12-key) & polyphonic chords."""
    pieces: dict[str, Piece88] = {}

    # 1. Hanon No.16 transposed to F# Major (6 sharps / 5 black keys!)
    pieces["hanon_16_fsharp"] = build_hanon_exercise(
        16, n_bars_asc=4, start_white_idx=C4_WHITE_IDX, bpm=88.0,
        transpose_semitones=6, piece_id="hanon_16_fsharp", split_override="zero-shot-p2",
    )

    # 2. Hanon No.18 transposed to Eb Major (Bb, Eb, Ab black keys)
    pieces["hanon_18_eb"] = build_hanon_exercise(
        18, n_bars_asc=4, start_white_idx=C4_WHITE_IDX, bpm=88.0,
        transpose_semitones=3, piece_id="hanon_18_eb", split_override="zero-shot-p2",
    )

    # 3. C-Major Diatonic Triads & Inversions (3-note simultaneous block chords)
    notes_c: list[ScoreNote88] = []
    cursor = 1.0
    for deg in [0, 1, 2, 3, 4, 5, 4, 3, 2, 1, 0]:
        for offset in (0, 2, 4):
            notes_c.append(ScoreNote88(midi=_diatonic_midi(60, deg + offset), start_beat=cursor, duration_beats=0.80, velocity=0.78))
        cursor += 1.0
    pieces["zs_triads_c"] = Piece88(
        id="zs_triads_c",
        title="C大调三和弦级进 [P2零样本·多音]",
        subtitle=f"三音柱式和弦 · 零样本测试集 · {len(notes_c)} 音符",
        default_bpm=84.0, lead_in_beats=1.0, notes=notes_c, split="zero-shot-p2",
    )

    # 4. D-Major Black-Key Chords & Dyads (F#, C# + 2-note & 3-note polyphony)
    notes_d: list[ScoreNote88] = []
    cursor = 1.0
    chord_prog = [
        (0, (0, 2, 4)), (0, (0, 2)), (1, (0, 2, 4)), (2, (0, 2)),
        (3, (0, 2, 4)), (4, (0, 2, 4)), (2, (0, 2, 4)), (0, (0, 2, 4)),
        (4, (0, 2)), (3, (0, 2)), (1, (0, 2, 4)), (0, (0, 2, 4)),
    ]
    for deg, offsets in chord_prog:
        for off in offsets:
            notes_d.append(ScoreNote88(midi=_diatonic_midi(62, deg + off), start_beat=cursor, duration_beats=0.78, velocity=0.78))
        cursor += 1.0
    pieces["zs_chords_d"] = Piece88(
        id="zs_chords_d",
        title="D大调黑键和弦与双音 [P2零样本·黑键多音]",
        subtitle=f"含 F#/C# 黑键双音与三和弦 · 零样本测试集 · {len(notes_d)} 音符",
        default_bpm=82.0, lead_in_beats=1.0, notes=notes_d, split="zero-shot-p2",
    )

    # 5. Mixed Melody + Dyad/Triad Cadences in G Major (F# black key + polyphonic cadence)
    notes_m: list[ScoreNote88] = []
    cursor = 1.0
    phrase: list[tuple[list[int], float]] = [
        ([0], 0.5), ([2], 0.5), ([4], 0.5), ([2], 0.5),
        ([0, 4], 1.0), ([1, 3], 1.0),
        ([2], 0.5), ([3], 0.5), ([4], 0.5), ([6], 0.5),
        ([4, 6], 1.0), ([2, 4, 6], 1.0),
        ([4], 0.5), ([3], 0.5), ([2], 0.5), ([1], 0.5),
        ([0, 2, 4], 1.5),
    ]
    for degs, dur in phrase:
        for d in degs:
            notes_m.append(ScoreNote88(midi=_diatonic_midi(67, d), start_beat=cursor, duration_beats=dur * 0.80, velocity=0.76))
        cursor += dur
    pieces["zs_melody_chords"] = Piece88(
        id="zs_melody_chords",
        title="G大调旋律与和弦终止式 [P2零样本·混合]",
        subtitle=f"单音旋律与双音/三和弦交替 · 零样本测试集 · {len(notes_m)} 音符",
        default_bpm=86.0, lead_in_beats=1.0, notes=notes_m, split="zero-shot-p2",
    )

    return pieces


def build_full_repertoire(n_bars_asc: int = 6) -> dict[str, Piece88]:
    """Build the full 25-piece repertoire (Hanon No.1-20 + 5 P2 Zero-Shot black-key/chord pieces)."""
    rep = build_hanon_repertoire(n_bars_asc=n_bars_asc)
    rep.update(build_p2_zero_shot_pieces())
    return rep


def sample_p2_training_piece(rng: np.random.Generator) -> tuple[Piece88, float]:
    """Sample a diverse P2 training episode: 12-key Hanon (50%), polyphonic chords (35%), black-key runs (15%)."""
    mode = float(rng.random())
    bpm = float(rng.uniform(74.0, 102.0))

    if mode < 0.50:
        # 12-Key Transposed Hanon No. 1-15 (30% C major, 70% random other 11 keys)
        num = int(rng.integers(1, 16))
        start_w = int(rng.integers(14, 34))
        transpose = 0 if rng.random() < 0.30 else int(rng.integers(1, 12))
        piece = build_hanon_exercise(
            num, n_bars_asc=2, start_white_idx=start_w, note_beats=0.5, bpm=bpm, transpose_semitones=transpose
        )
        return piece, bpm

    if mode < 0.85:
        # 12-Key Polyphonic Dyads & Triads (broken-to-block & diatonic progressions)
        root_midi = int(rng.integers(48, 76))  # C3..E5 across all 12 pitch classes
        n_events = int(rng.integers(12, 18))
        notes: list[ScoreNote88] = []
        cursor = 1.0
        cur_deg = 0
        for _ in range(n_events):
            chord_type = int(rng.integers(0, 4))
            if chord_type == 0:
                offs = (0, 2)        # 3rd dyad
            elif chord_type == 1:
                offs = (0, 4)        # 5th dyad
            elif chord_type == 2:
                offs = (0, 2, 4)     # 3-note triad
            else:
                offs = (0, 3, 5)     # 1st inversion triad
            dur = float(rng.choice([0.5, 0.75, 1.0]))
            vel = float(rng.uniform(0.65, 0.90))
            for off in offs:
                notes.append(ScoreNote88(midi=_diatonic_midi(root_midi, cur_deg + off), start_beat=cursor, duration_beats=dur * 0.80, velocity=vel))
            cursor += dur
            cur_deg = int(np.clip(cur_deg + int(rng.choice([-2, -1, 0, 1, 2])), -2, 7))
        piece = Piece88(
            id="proc_chords", title="Procedural 12-Key Chords", subtitle="train",
            default_bpm=bpm, lead_in_beats=1.0, notes=notes, split="train",
        )
        return piece, bpm

    # Black-key heavy pentatonic / chromatic runs
    base_midi = int(rng.integers(49, 78))
    is_chromatic = bool(rng.random() < 0.5)
    # F# major pentatonic (all 5 black keys!) or chromatic
    scale = [0, 1, 2, 3, 4, 5, 6, 7] if is_chromatic else [0, 2, 4, 7, 9, 12]
    if not is_chromatic:
        # Anchor on F# (MIDI % 12 == 6) so every note is a black key!
        base_midi = base_midi - (base_midi % 12) + 6
    notes = []
    cursor = 1.0
    idx = 0
    for _ in range(24):
        midi = int(np.clip(base_midi + scale[idx % len(scale)], 21, 108))
        notes.append(ScoreNote88(midi=midi, start_beat=cursor, duration_beats=0.40, velocity=float(rng.uniform(0.65, 0.88))))
        cursor += 0.5
        idx = int(np.clip(idx + int(rng.choice([-1, 1, 1, 2])), 0, len(scale) - 1))
    piece = Piece88(
        id="proc_blackkey", title="Procedural Black-Key Run", subtitle="train",
        default_bpm=bpm, lead_in_beats=1.0, notes=notes, split="train",
    )
    return piece, bpm


def _match_onsets_two_pointer(
    notes: list[ScoreNote88],
    pred_onsets: list[tuple[float, int, float]],
    sec_per_beat: float,
    tolerance_sec: float,
) -> tuple[dict[int, int], set[int]]:
    """Exact maximum-cardinality 1-to-1 onset matching per MIDI within +/- `tolerance_sec`.

    Returns:
      matched_note_to_ev: {note_idx: ev_idx}
      matched_ev_indices: set of matched event indices in `pred_onsets`
    """
    notes_by_midi: dict[int, list[tuple[float, int]]] = {}
    for idx, n in enumerate(notes):
        notes_by_midi.setdefault(n.midi, []).append((n.start_beat * sec_per_beat, idx))
    evs_by_midi: dict[int, list[tuple[float, int]]] = {}
    for e_idx, (t, midi, _vel) in enumerate(pred_onsets):
        evs_by_midi.setdefault(midi, []).append((t, e_idx))

    matched_note_to_ev: dict[int, int] = {}
    matched_ev_indices: set[int] = set()

    for midi, ref_list in notes_by_midi.items():
        ev_list = evs_by_midi.get(midi)
        if not ev_list:
            continue
        ref_list.sort()
        ev_list.sort()
        ri = 0
        ei = 0
        while ri < len(ref_list) and ei < len(ev_list):
            t_ref, n_idx = ref_list[ri]
            t_ev, e_idx = ev_list[ei]
            diff = t_ev - t_ref
            if abs(diff) <= tolerance_sec:
                matched_note_to_ev[n_idx] = e_idx
                matched_ev_indices.add(e_idx)
                ri += 1
                ei += 1
            elif diff < -tolerance_sec:
                ei += 1
            else:
                ri += 1
    return matched_note_to_ev, matched_ev_indices


@dataclass
class PerformanceTracker88:
    """Tracks frame F1, strict +/-50ms Onset F1, offset accuracy, hold continuity,
    D2 extra-onset taxonomy, velocity error, and emergence indicators.
    """

    piece: Piece88
    bpm: float
    tp_frames: int = 0
    fp_frames: int = 0
    fn_frames: int = 0
    matched_onsets: int = 0
    extra_onsets: int = 0
    onset_errors_ms: list[float] = field(default_factory=list)
    _matched_note_indices: set[int] = field(default_factory=set)
    fingers_used: set[int] = field(default_factory=set)
    total_wrist_travel_m: float = 0.0
    _prev_wrist_x: float | None = None
    _note_total_frames: list[int] = field(default_factory=list)
    _note_held_frames: list[int] = field(default_factory=list)
    _note_press_trace: list[list[bool]] = field(default_factory=list)
    _pred_onsets: list[tuple[float, int, float]] = field(default_factory=list)  # (time, midi, vel)
    _pred_offs: list[tuple[float, int]] = field(default_factory=list)           # (time, midi)
    _open_onsets: dict[int, list[int]] = field(default_factory=dict)            # midi -> stack of ev_idx
    _ev_off_time: dict[int, float] = field(default_factory=dict)                # ev_idx -> off_time
    _last_time_sec: float = 0.0

    def reset(self, piece: Piece88 | None = None, bpm: float | None = None) -> None:
        if piece is not None:
            self.piece = piece
        if bpm is not None:
            self.bpm = bpm
        self.tp_frames = 0
        self.fp_frames = 0
        self.fn_frames = 0
        self.matched_onsets = 0
        self.extra_onsets = 0
        self.onset_errors_ms.clear()
        self._matched_note_indices.clear()
        self.fingers_used.clear()
        self.total_wrist_travel_m = 0.0
        self._prev_wrist_x = None
        n_notes = len(self.piece.notes)
        self._note_total_frames = [0] * n_notes
        self._note_held_frames = [0] * n_notes
        self._note_press_trace = [[] for _ in range(n_notes)]
        self._pred_onsets.clear()
        self._pred_offs.clear()
        self._open_onsets.clear()
        self._ev_off_time.clear()
        self._last_time_sec = 0.0

    def update(
        self,
        time_sec: float,
        pressed_88: np.ndarray,
        note_events: list[Any],
        wrist_x: float | None = None,
        finger_forces: np.ndarray | None = None,
        compute_summary: bool = True,
    ) -> dict[str, Any]:
        if len(self._note_total_frames) != len(self.piece.notes):
            n_notes = len(self.piece.notes)
            self._note_total_frames = [0] * n_notes
            self._note_held_frames = [0] * n_notes
            self._note_press_trace = [[] for _ in range(n_notes)]

        self._last_time_sec = max(self._last_time_sec, float(time_sec))
        target_active, _ = self.piece.sample_target_state(time_sec, bpm=self.bpm)
        pred = pressed_88 > 0.5
        targ = target_active > 0.5

        self.tp_frames += int(np.sum(pred & targ))
        self.fp_frames += int(np.sum(pred & (~targ)))
        self.fn_frames += int(np.sum((~pred) & targ))

        cur_beat = time_sec * (self.bpm / 60.0)
        for idx, note in enumerate(self.piece.notes):
            if note.start_beat <= cur_beat < note.end_beat:
                self._note_total_frames[idx] += 1
                is_p = bool(pred[note.key_idx])
                self._note_press_trace[idx].append(is_p)
                if is_p:
                    self._note_held_frames[idx] += 1

        if wrist_x is not None:
            if self._prev_wrist_x is not None:
                self.total_wrist_travel_m += abs(float(wrist_x) - self._prev_wrist_x)
            self._prev_wrist_x = float(wrist_x)

        if finger_forces is not None:
            for fi, ff in enumerate(finger_forces):
                if ff > 0.4:
                    self.fingers_used.add(fi)

        for ev in note_events:
            if ev.type == "note_on":
                ev_idx = len(self._pred_onsets)
                self._pred_onsets.append((float(ev.time), int(ev.midi), float(ev.velocity)))
                self._open_onsets.setdefault(int(ev.midi), []).append(ev_idx)
            elif ev.type == "note_off":
                self._pred_offs.append((float(ev.time), int(ev.midi)))
                stack = self._open_onsets.get(int(ev.midi))
                if stack:
                    ev_idx = stack.pop(0)
                    self._ev_off_time[ev_idx] = float(ev.time)

        return self.summary() if compute_summary else {}

    def summary(self) -> dict[str, Any]:
        precision = self.tp_frames / (self.tp_frames + self.fp_frames) if (self.tp_frames + self.fp_frames) else 1.0
        recall = self.tp_frames / (self.tp_frames + self.fn_frames) if (self.tp_frames + self.fn_frames) else 1.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

        sec_per_beat = 60.0 / self.bpm
        notes = self.piece.notes
        n_total = len(notes)
        n_pred = len(self._pred_onsets)

        # Legacy 180 ms matching (retained for backward compatibility)
        m180_map, m180_evs = _match_onsets_two_pointer(notes, self._pred_onsets, sec_per_beat, 0.18)
        self._matched_note_indices = set(m180_map.keys())
        self.matched_onsets = len(m180_map)
        self.extra_onsets = n_pred - len(m180_evs)
        errs_180 = [
            abs(self._pred_onsets[ev_i][0] - notes[n_i].start_beat * sec_per_beat) * 1000.0
            for n_i, ev_i in m180_map.items()
        ]
        self.onset_errors_ms = errs_180
        mean_err = float(np.mean(errs_180)) if errs_180 else 0.0
        n_hit = max(1, self.matched_onsets)

        # Strict mir_eval-style +/- 50 ms Onset F1
        m50_map, m50_evs = _match_onsets_two_pointer(notes, self._pred_onsets, sec_per_beat, 0.05)
        tp_50 = len(m50_map)
        p_50 = tp_50 / n_pred if n_pred else (1.0 if n_total == 0 else 0.0)
        r_50 = tp_50 / n_total if n_total else 1.0
        f1_50 = (2 * p_50 * r_50 / (p_50 + r_50)) if (p_50 + r_50) else 0.0

        signed_errs_50 = [
            (self._pred_onsets[ev_i][0] - notes[n_i].start_beat * sec_per_beat) * 1000.0
            for n_i, ev_i in m50_map.items()
        ]
        mean_err_50 = float(np.mean(np.abs(signed_errs_50))) if signed_errs_50 else 0.0
        onset_bias_50 = float(np.mean(signed_errs_50)) if signed_errs_50 else 0.0

        # Offset accuracy, mir_eval note-with-offset F1, and velocity error on +/- 50 ms matched notes
        offset_abs_errs: list[float] = []
        offset_signed_errs: list[float] = []
        offset_hits_50 = 0
        offset_hits_tol = 0
        vel_abs_errs: list[float] = []
        vel_signed_errs: list[float] = []

        for n_i, ev_i in m50_map.items():
            note = notes[n_i]
            t_ev, _midi, v_ev = self._pred_onsets[ev_i]
            vel_signed_errs.append(v_ev - note.velocity)
            vel_abs_errs.append(abs(v_ev - note.velocity))

            t_off_ref = note.end_beat * sec_per_beat
            dur_sec = note.duration_beats * sec_per_beat
            t_off_pred = self._ev_off_time.get(ev_i, self._last_time_sec)
            off_diff = (t_off_pred - t_off_ref) * 1000.0
            offset_signed_errs.append(off_diff)
            offset_abs_errs.append(abs(off_diff))
            if abs(off_diff) <= 50.0:
                offset_hits_50 += 1
            off_tol_ms = max(50.0, 0.20 * dur_sec * 1000.0)
            if abs(off_diff) <= off_tol_ms:
                offset_hits_tol += 1

        offset_acc_50 = offset_hits_50 / tp_50 if tp_50 else 0.0
        offset_acc_tol = offset_hits_tol / tp_50 if tp_50 else 0.0
        note_off_p = offset_hits_tol / n_pred if n_pred else (1.0 if n_total == 0 else 0.0)
        note_off_r = offset_hits_tol / n_total if n_total else 1.0
        note_offset_f1 = (2 * note_off_p * note_off_r / (note_off_p + note_off_r)) if (note_off_p + note_off_r) else 0.0
        mean_offset_err = float(np.mean(offset_abs_errs)) if offset_abs_errs else 0.0
        offset_bias = float(np.mean(offset_signed_errs)) if offset_signed_errs else 0.0
        mean_vel_err = float(np.mean(vel_abs_errs)) if vel_abs_errs else 0.0
        vel_bias = float(np.mean(vel_signed_errs)) if vel_signed_errs else 0.0

        # D2 Extra-Onset Taxonomy (mutually exclusive partition of all unmatched +/-50ms onsets)
        breakdown = {
            "retrigger": 0,
            "timing_late_early": 0,
            "neighbor": 0,
            "release_tail": 0,
            "other": 0,
        }
        for e_idx, (t_ev, midi_ev, _v_ev) in enumerate(self._pred_onsets):
            if e_idx in m50_evs:
                continue
            # 1) Timing miss: matched only by the looser 180ms window (not a wrong key or bounce)
            if e_idx in m180_evs:
                breakdown["timing_late_early"] += 1
                continue
            # 2) Retrigger: same key during an active note window that was already matched/started
            is_retrigger = False
            for n_i, note in enumerate(notes):
                if note.midi == midi_ev:
                    t_s = note.start_beat * sec_per_beat
                    t_e = note.end_beat * sec_per_beat
                    if (t_s - 0.05) <= t_ev < t_e and (n_i in m50_map or n_i in m180_map):
                        is_retrigger = True
                        break
            if is_retrigger:
                breakdown["retrigger"] += 1
                continue
            # 3) Release tail: same MIDI within 180ms after a note ended
            is_tail = False
            for note in notes:
                if note.midi == midi_ev:
                    t_e = note.end_beat * sec_per_beat
                    if t_e <= t_ev <= (t_e + 0.18):
                        is_tail = True
                        break
            if is_tail:
                breakdown["release_tail"] += 1
                continue
            # 4) Neighbor wrong key: within +/- 2 semitones of any note active near t_ev
            is_neighbor = False
            for note in notes:
                t_s = note.start_beat * sec_per_beat
                t_e = note.end_beat * sec_per_beat
                if (t_s - 0.02) <= t_ev <= (t_e + 0.02) and 0 < abs(midi_ev - note.midi) <= 2:
                    is_neighbor = True
                    break
            if is_neighbor:
                breakdown["neighbor"] += 1
                continue
            # 5) Other
            breakdown["other"] += 1

        # Per-note duration coverage & uninterrupted hold continuity
        all_ratios = [
            self._note_held_frames[i] / float(self._note_total_frames[i])
            for i in range(len(self._note_total_frames))
            if self._note_total_frames[i] > 0
        ]
        hit_ratios = [
            self._note_held_frames[i] / float(self._note_total_frames[i])
            for i in m180_map
            if i < len(self._note_total_frames) and self._note_total_frames[i] > 0
        ]
        mean_dur_cov = float(np.mean(all_ratios)) if all_ratios else 0.0
        hit_dur_cov = float(np.mean(hit_ratios)) if hit_ratios else 0.0

        # Uninterrupted hold: among +/-50ms matched notes with >= 1 pressed frame, no False gap
        # between first pressed frame and last pressed frame inside the target note window.
        uninterrupted_ok = 0
        uninterrupted_denom = 0
        hold_complete_ok = 0
        for n_i in range(n_total):
            trace = self._note_press_trace[n_i] if n_i < len(self._note_press_trace) else []
            if n_i in m50_map and any(trace):
                uninterrupted_denom += 1
                first_p = trace.index(True)
                last_p = len(trace) - 1 - trace[::-1].index(True)
                no_gap = all(trace[first_p : last_p + 1])
                if no_gap:
                    uninterrupted_ok += 1
                    cov = sum(trace) / float(len(trace))
                    if cov >= 0.80:
                        hold_complete_ok += 1

        uninterrupted_rate = uninterrupted_ok / uninterrupted_denom if uninterrupted_denom else 0.0
        hold_complete_rate = hold_complete_ok / n_total if n_total else 0.0

        return {
            "frame_f1": round(f1, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "matched_onsets": self.matched_onsets,
            "total_notes": n_total,
            "extra_onsets": self.extra_onsets,
            "mean_onset_err_ms": round(mean_err, 1),
            # Strict mir_eval-style metrics
            "onset_precision_50ms": round(p_50, 4),
            "onset_recall_50ms": round(r_50, 4),
            "onset_f1_50ms": round(f1_50, 4),
            "onset_matched_50ms": tp_50,
            "onset_extra_50ms": n_pred - tp_50,
            "mean_onset_err_50ms_ms": round(mean_err_50, 1),
            "onset_bias_50ms_ms": round(onset_bias_50, 1),
            # Offset & note-with-offset metrics
            "mean_offset_err_ms": round(mean_offset_err, 1),
            "offset_bias_ms": round(offset_bias, 1),
            "offset_acc_50ms": round(offset_acc_50, 4),
            "offset_acc_tol": round(offset_acc_tol, 4),
            "note_offset_f1": round(note_offset_f1, 4),
            # Duration & hold continuity
            "mean_dur_coverage": round(mean_dur_cov, 4),
            "hit_dur_coverage": round(hit_dur_cov, 4),
            "uninterrupted_hold_rate": round(uninterrupted_rate, 4),
            "hold_complete_rate": round(hold_complete_rate, 4),
            # D2 extra-onset taxonomy & rates (per target note)
            "retrigger_count": breakdown["retrigger"],
            "retrigger_rate": round(breakdown["retrigger"] / max(1, n_total), 4),
            "neighbor_fp_count": breakdown["neighbor"],
            "neighbor_fp_rate": round(breakdown["neighbor"] / max(1, n_total), 4),
            "timing_miss_count": breakdown["timing_late_early"],
            "release_tail_count": breakdown["release_tail"],
            "other_fp_count": breakdown["other"],
            "extra_onset_breakdown": breakdown,
            # Velocity error
            "mean_vel_err": round(mean_vel_err, 4),
            "vel_bias": round(vel_bias, 4),
            # Emergence indicators
            "fingers_used": sorted(self.fingers_used),
            "wrist_mm_per_note": round((self.total_wrist_travel_m * 1000.0) / n_hit, 1),
        }
