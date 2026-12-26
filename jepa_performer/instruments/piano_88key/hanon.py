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

from jepa_performer.instruments.piano_88key.scene_builder import KEY88_DEFS, MIDI_TO_KEY88, WHITE_PITCH

# Diatonic C-major scale MIDI notes across full 88 keys (A0..C8)
C_MAJOR_WHITE_MIDIS = [k.midi for k in KEY88_DEFS if not k.is_black]
C4_WHITE_IDX = C_MAJOR_WHITE_MIDIS.index(60)  # Index of Middle C4 among 52 white keys (index 23)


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
        horizon_steps: int = 8,
        dt: float = 0.08,
    ) -> np.ndarray:
        """Compact, translation-equivariant egocentric score feature vector for RL / JEPA policy.

        For each lookahead step k in 0..horizon_steps-1 (covering 0.64s ahead):
          - dx_wrist: (target_key_x - wrist_x) / (6 * WHITE_PITCH)  [clamped -2..+2]
          - is_black: 1 if black key else 0
          - is_active: 1 if a note is active at t + k*dt else 0
          - 5 signed distances from each fingertip to target key: (target_x - tip_x[f]) / (3 * WHITE_PITCH)
        Total = horizon_steps * 8 = 64 floats (100% invariant to octave position across all 88 keys!).
        """
        sec_per_beat = 60.0 / bpm
        feats = np.zeros((horizon_steps, 8), dtype=np.float32)
        scale_w = 6.0 * WHITE_PITCH
        scale_f = 3.0 * WHITE_PITCH

        for k in range(horizon_steps):
            t_q = time_sec + k * dt
            beat_q = t_q / sec_per_beat
            hit_note: ScoreNote88 | None = None
            for n in self.notes:
                if n.start_beat <= beat_q < n.end_beat:
                    hit_note = n
                    break
            if hit_note is not None:
                kx = hit_note.x
                feats[k, 0] = float(np.clip((kx - wrist_x) / scale_w, -2.5, 2.5))
                feats[k, 1] = 1.0 if hit_note.is_black else 0.0
                feats[k, 2] = 1.0
                for f in range(5):
                    feats[k, 3 + f] = float(np.clip((kx - float(tip_xs[f])) / scale_f, -2.5, 2.5))
        return feats.reshape(-1)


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


def build_hanon_exercise(
    number: int,
    n_bars_asc: int = 8,
    start_white_idx: int = C4_WHITE_IDX,
    note_beats: float = 0.5,
    bpm: float = 92.0,
) -> Piece88:
    """Build a standard Hanon exercise ascending `n_bars_asc` diatonic steps then descending back."""
    meta = next(p for p in HANON_PATTERNS if p[0] == number)
    num, title_cn, asc_pat, desc_pat = meta
    split = "zero-shot" if num >= 16 else "train"

    notes: list[ScoreNote88] = []
    cursor = 1.0
    gate = 0.80

    # Ascending bars
    for bar in range(n_bars_asc):
        base = start_white_idx + bar
        for deg in asc_pat:
            w_idx = int(np.clip(base + deg, 0, len(C_MAJOR_WHITE_MIDIS) - 1))
            midi = C_MAJOR_WHITE_MIDIS[w_idx]
            notes.append(ScoreNote88(midi=midi, start_beat=cursor, duration_beats=note_beats * gate, velocity=0.76))
            cursor += note_beats

    # Descending bars
    for bar in range(n_bars_asc - 1, -1, -1):
        base = start_white_idx + bar
        for deg in desc_pat:
            w_idx = int(np.clip(base + deg, 0, len(C_MAJOR_WHITE_MIDIS) - 1))
            midi = C_MAJOR_WHITE_MIDIS[w_idx]
            notes.append(ScoreNote88(midi=midi, start_beat=cursor, duration_beats=note_beats * gate, velocity=0.74))
            cursor += note_beats

    # Final tonic resolution note
    final_midi = C_MAJOR_WHITE_MIDIS[int(np.clip(start_white_idx, 0, len(C_MAJOR_WHITE_MIDIS) - 1))]
    notes.append(ScoreNote88(midi=final_midi, start_beat=cursor, duration_beats=1.5, velocity=0.82))

    return Piece88(
        id=f"hanon_{num:02d}",
        title=f"{title_cn} (Hanon #{num})",
        subtitle=f"标准右手哈农 · {'零样本测试集' if split == 'zero-shot' else '训练集'} · {len(notes)} 音符",
        default_bpm=bpm,
        lead_in_beats=1.0,
        notes=notes,
        split=split,
    )


def build_hanon_repertoire(n_bars_asc: int = 8) -> dict[str, Piece88]:
    """Build all 20 standard Hanon Part-I exercises on the 88-key piano."""
    return {f"hanon_{num:02d}": build_hanon_exercise(num, n_bars_asc=n_bars_asc) for num, _, _, _ in HANON_PATTERNS}


@dataclass
class PerformanceTracker88:
    """Tracks F1, note accuracy, and emergence indicators (fingers used, wrist travel per note)."""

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

    def update(
        self,
        time_sec: float,
        pressed_88: np.ndarray,
        note_events: list[Any],
        wrist_x: float | None = None,
        finger_forces: np.ndarray | None = None,
    ) -> dict[str, Any]:
        target_active, _ = self.piece.sample_target_state(time_sec, bpm=self.bpm)
        pred = pressed_88 > 0.5
        targ = target_active > 0.5

        self.tp_frames += int(np.sum(pred & targ))
        self.fp_frames += int(np.sum(pred & (~targ)))
        self.fn_frames += int(np.sum((~pred) & targ))

        if wrist_x is not None:
            if self._prev_wrist_x is not None:
                self.total_wrist_travel_m += abs(float(wrist_x) - self._prev_wrist_x)
            self._prev_wrist_x = float(wrist_x)

        if finger_forces is not None:
            for fi, ff in enumerate(finger_forces):
                if ff > 0.4:
                    self.fingers_used.add(fi)

        sec_per_beat = 60.0 / self.bpm
        tolerance_sec = 0.18
        for ev in note_events:
            if ev.type != "note_on":
                continue
            best_idx = None
            best_err = tolerance_sec + 1.0
            for idx, note in enumerate(self.piece.notes):
                if idx in self._matched_note_indices or note.midi != ev.midi:
                    continue
                err = abs(ev.time - note.start_beat * sec_per_beat)
                if err <= tolerance_sec and err < best_err:
                    best_err = err
                    best_idx = idx
            if best_idx is not None:
                self._matched_note_indices.add(best_idx)
                self.matched_onsets += 1
                self.onset_errors_ms.append(best_err * 1000.0)
            else:
                self.extra_onsets += 1

        return self.summary()

    def summary(self) -> dict[str, Any]:
        precision = self.tp_frames / (self.tp_frames + self.fp_frames) if (self.tp_frames + self.fp_frames) else 1.0
        recall = self.tp_frames / (self.tp_frames + self.fn_frames) if (self.tp_frames + self.fn_frames) else 1.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        mean_err = float(np.mean(self.onset_errors_ms)) if self.onset_errors_ms else 0.0
        n_hit = max(1, self.matched_onsets)
        return {
            "frame_f1": round(f1, 4),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "matched_onsets": self.matched_onsets,
            "total_notes": len(self.piece.notes),
            "extra_onsets": self.extra_onsets,
            "mean_onset_err_ms": round(mean_err, 1),
            "fingers_used": sorted(self.fingers_used),
            "wrist_mm_per_note": round((self.total_wrist_travel_m * 1000.0) / n_hit, 1),
        }
