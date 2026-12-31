"""Dual-hand piano score corpus loader, playability filter, and 4D online augmentation sampler."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.contracts import KeyStrokeCommand
from src.data.primitives import PrimitiveEpisode
from src.data.score_parser import BLACK_PITCH_CLASSES, PIANO_MIDI_MAX, PIANO_MIDI_MIN
from src.env import Piano88Bio22Env

DEFAULT_CORPUS_CONFIG_PATH = Path("configs/data/midi_corpus.yaml")
WHITE_MIDI_LATTICE = np.array(
    [m for m in range(PIANO_MIDI_MIN, PIANO_MIDI_MAX + 1) if (m % 12) not in BLACK_PITCH_CLASSES],
    dtype=np.int32,
)
WHITE_MIDI_TO_IDX = {int(m): idx for idx, m in enumerate(WHITE_MIDI_LATTICE)}


@dataclass(frozen=True)
class CorpusSamplingConfig:
    hand: str
    lead_in_sec: float
    tail_sec: float
    duration_sec: float
    min_notes_in_window: int
    midi_range: tuple[int, int]
    white_keys_only: bool
    allow_white_key_diatonic_snap: bool
    max_black_ratio_in_window: float
    max_polyphony: int
    max_chord_span_semitones: int
    simultaneous_onset_tol_sec: float
    collection_weights: dict[str, float]


@dataclass(frozen=True)
class CorpusAugmentationConfig:
    enabled: bool
    transpose_mode: str
    transpose_steps_range: tuple[int, int]
    tempo_scale_range: tuple[float, float]
    velocity_scale_range: tuple[float, float]
    velocity_shift_range: tuple[float, float]
    velocity_jitter_std: float
    velocity_clip: tuple[float, float]
    min_note_duration_sec: float


@dataclass(frozen=True)
class MidiCorpusConfig:
    corpus_root: str
    index_filename: str
    notes_filename: str
    env_config_path: str
    sampling: CorpusSamplingConfig
    augmentation: CorpusAugmentationConfig
    source_path: str = ""


def load_midi_corpus_config(path: str | Path = DEFAULT_CORPUS_CONFIG_PATH) -> MidiCorpusConfig:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    s = raw["sampling"]
    a = raw["augmentation"]
    return MidiCorpusConfig(
        corpus_root=str(raw["corpus_root"]),
        index_filename=str(raw["index_filename"]),
        notes_filename=str(raw["notes_filename"]),
        env_config_path=str(raw["env_config_path"]),
        sampling=CorpusSamplingConfig(
            hand=str(s["hand"]),
            lead_in_sec=float(s["lead_in_sec"]),
            tail_sec=float(s["tail_sec"]),
            duration_sec=float(s["duration_sec"]),
            min_notes_in_window=int(s["min_notes_in_window"]),
            midi_range=(int(s["midi_range"][0]), int(s["midi_range"][1])),
            white_keys_only=bool(s["white_keys_only"]),
            allow_white_key_diatonic_snap=bool(s["allow_white_key_diatonic_snap"]),
            max_black_ratio_in_window=float(s["max_black_ratio_in_window"]),
            max_polyphony=int(s["max_polyphony"]),
            max_chord_span_semitones=int(s["max_chord_span_semitones"]),
            simultaneous_onset_tol_sec=float(s["simultaneous_onset_tol_sec"]),
            collection_weights={str(k): float(v) for k, v in s["collection_weights"].items()},
        ),
        augmentation=CorpusAugmentationConfig(
            enabled=bool(a["enabled"]),
            transpose_mode=str(a["transpose_mode"]),
            transpose_steps_range=(int(a["transpose_steps_range"][0]), int(a["transpose_steps_range"][1])),
            tempo_scale_range=(float(a["tempo_scale_range"][0]), float(a["tempo_scale_range"][1])),
            velocity_scale_range=(float(a["velocity_scale_range"][0]), float(a["velocity_scale_range"][1])),
            velocity_shift_range=(float(a["velocity_shift_range"][0]), float(a["velocity_shift_range"][1])),
            velocity_jitter_std=float(a["velocity_jitter_std"]),
            velocity_clip=(float(a["velocity_clip"][0]), float(a["velocity_clip"][1])),
            min_note_duration_sec=float(a["min_note_duration_sec"]),
        ),
        source_path=str(p.as_posix()),
    )


def _snap_to_nearest_white(midi: int, lo: int, hi: int) -> int:
    m = int(np.clip(midi, lo, hi))
    if (m % 12) not in BLACK_PITCH_CLASSES:
        return m
    valid = WHITE_MIDI_LATTICE[(WHITE_MIDI_LATTICE >= lo) & (WHITE_MIDI_LATTICE <= hi)]
    idx = int(np.argmin(np.abs(valid - m)))
    return int(valid[idx])


def _transpose_notes(
    notes: np.ndarray,
    steps: int,
    *,
    mode: str,
    midi_range: tuple[int, int],
    white_only: bool,
) -> np.ndarray:
    if len(notes) == 0 or steps == 0:
        return notes
    out = notes.copy()
    lo, hi = midi_range
    midis = out[:, 2].astype(np.int32)
    if mode == "diatonic_white" or white_only:
        w_idx = np.array([WHITE_MIDI_TO_IDX.get(int(m), -1) for m in midis], dtype=np.int32)
        if np.any(w_idx < 0):
            return out
        valid_w_indices = np.where((WHITE_MIDI_LATTICE >= lo) & (WHITE_MIDI_LATTICE <= hi))[0]
        if len(valid_w_indices) == 0:
            return out
        min_wi, max_wi = int(valid_w_indices[0]), int(valid_w_indices[-1])
        lo_shift = min_wi - int(np.min(w_idx))
        hi_shift = max_wi - int(np.max(w_idx))
        if lo_shift > hi_shift:
            return out
        eff_steps = int(np.clip(steps, lo_shift, hi_shift))
        out[:, 2] = WHITE_MIDI_LATTICE[w_idx + eff_steps].astype(np.float32)
    else:
        lo_shift = lo - int(np.min(midis))
        hi_shift = hi - int(np.max(midis))
        if lo_shift > hi_shift:
            return out
        eff_steps = int(np.clip(steps, lo_shift, hi_shift))
        out[:, 2] = (midis + eff_steps).astype(np.float32)
    return out


def _apply_playability_filter(
    notes: np.ndarray,
    *,
    midi_range: tuple[int, int],
    white_only: bool,
    max_polyphony: int,
    max_chord_span_semitones: int,
    simultaneous_onset_tol_sec: float,
) -> np.ndarray:
    """Enforce single-hand span, polyphony, and register bounds while preserving melody voice."""
    if len(notes) == 0:
        return notes
    lo, hi = midi_range
    # Shift entire excerpt by whole octaves if its median pitch lies outside [lo, hi]
    med_p = float(np.median(notes[:, 2]))
    oct_shift = 0
    while med_p + oct_shift < lo + 4:
        oct_shift += 12
    while med_p + oct_shift > hi - 4:
        oct_shift -= 12
    work = notes.copy()
    if oct_shift != 0:
        work[:, 2] += float(oct_shift)

    # Fold individual outlier notes into [lo, hi] by octaves, then snap if white_only
    for i in range(len(work)):
        m = int(round(float(work[i, 2])))
        while m < lo:
            m += 12
        while m > hi:
            m -= 12
        m = int(np.clip(m, lo, hi))
        if white_only:
            m = _snap_to_nearest_white(m, lo, hi)
        work[i, 2] = float(m)

    # Sort and filter simultaneous chords for span and polyphony
    order = np.lexsort((work[:, 2], work[:, 0]))
    work = work[order]
    kept: list[np.ndarray] = []
    n = len(work)
    i = 0
    while i < n:
        j = i + 1
        while j < n and (work[j, 0] - work[i, 0]) <= simultaneous_onset_tol_sec:
            j += 1
        grp = work[i:j]
        # Deduplicate identical pitches within simultaneous onset group
        uniq_by_pitch: dict[int, np.ndarray] = {}
        for row in grp:
            pm = int(round(float(row[2])))
            if pm not in uniq_by_pitch or row[1] > uniq_by_pitch[pm][1]:
                uniq_by_pitch[pm] = row
        rows = sorted(uniq_by_pitch.values(), key=lambda r: float(r[2]), reverse=True)
        # Anchor on top melody pitch; keep inner voices within max_chord_span_semitones
        top_pitch = float(rows[0][2])
        within_span = [r for r in rows if (top_pitch - float(r[2])) <= max_chord_span_semitones]
        selected = within_span[: max(1, max_polyphony)]
        selected.sort(key=lambda r: float(r[2]))
        kept.extend(selected)
        i = j

    if not kept:
        return np.zeros((0, 4), dtype=np.float32)
    out = np.stack(kept, axis=0).astype(np.float32)
    out = out[np.lexsort((out[:, 2], out[:, 0]))]
    return out


class DualHandCorpus:
    """Fast in-memory dual-hand piano score corpus preserving complete RH + LH tracks."""

    def __init__(self, cfg: MidiCorpusConfig) -> None:
        self.cfg = cfg
        root = Path(cfg.corpus_root)
        index_path = root / cfg.index_filename
        notes_path = root / cfg.notes_filename
        if not index_path.exists() or not notes_path.exists():
            raise FileNotFoundError(
                f"Corpus index/notes not found at {root}. Run `python -m src.data.fetch_corpus --config {cfg.source_path or DEFAULT_CORPUS_CONFIG_PATH}` first."
            )
        self._index: dict[str, Any] = json.loads(index_path.read_text(encoding="utf-8"))
        with np.load(notes_path) as data:
            self._arrays: dict[str, np.ndarray] = {k: data[k].astype(np.float32) for k in data.files}

        self.pieces: list[dict[str, Any]] = list(self._index["pieces"])
        self.pieces_by_id: dict[str, dict[str, Any]] = {p["piece_id"]: p for p in self.pieces}
        self._split_col_pool: dict[tuple[str, str], list[str]] = {}
        self._build_pools()

    def _build_pools(self) -> None:
        s = self.cfg.sampling
        for p in self.pieces:
            pid = p["piece_id"]
            notes = self.get_piece_notes(pid, hand=s.hand)
            if len(notes) < s.min_notes_in_window:
                continue
            if s.white_keys_only and not s.allow_white_key_diatonic_snap:
                # Require piece to have at least one white-key-eligible window
                if not self._has_white_window(notes, s.duration_sec - s.lead_in_sec - s.tail_sec):
                    continue
            key = (p["split"], p["collection"])
            self._split_col_pool.setdefault(key, []).append(pid)

    def _has_white_window(self, notes: np.ndarray, active_dur: float) -> bool:
        s = self.cfg.sampling
        is_black = np.isin(notes[:, 2].astype(np.int32) % 12, list(BLACK_PITCH_CLASSES))
        if not np.any(is_black):
            return len(notes) >= s.min_notes_in_window
        onsets = notes[:, 0]
        n = len(notes)
        j = 0
        for i in range(n):
            t_end = onsets[i] + active_dur
            while j < n and onsets[j] <= t_end:
                j += 1
            cnt = j - i
            if cnt >= s.min_notes_in_window:
                b_ratio = float(np.mean(is_black[i:j]))
                if b_ratio <= s.max_black_ratio_in_window:
                    return True
        return False

    def list_pieces(self, *, split: str | None = None, collection: str | None = None) -> list[dict[str, Any]]:
        out = []
        for p in self.pieces:
            if split is not None and p["split"] != split:
                continue
            if collection is not None and p["collection"] != collection:
                continue
            out.append(p)
        return out

    def get_piece_notes(self, piece_id: str, hand: str | None = None) -> np.ndarray:
        """Return (N, 4) float32 [onset_sec, duration_sec, midi, velocity] for 'right', 'left', or 'both'."""
        h = (hand or self.cfg.sampling.hand).lower()
        rh = self._arrays.get(f"{piece_id}__rh", np.zeros((0, 4), dtype=np.float32))
        lh = self._arrays.get(f"{piece_id}__lh", np.zeros((0, 4), dtype=np.float32))
        if h == "right":
            return rh.copy()
        if h == "left":
            return lh.copy()
        if h == "both":
            if len(rh) == 0:
                return lh.copy()
            if len(lh) == 0:
                return rh.copy()
            both = np.concatenate([rh, lh], axis=0)
            return both[np.lexsort((both[:, 2], both[:, 0]))]
        raise ValueError(f"Unknown hand selection: {h!r}")

    def _notes_to_episode(
        self,
        env: Piano88Bio22Env,
        notes: np.ndarray,
        *,
        category: str,
        duration_sec: float,
        lead_in_sec: float,
        tail_sec: float,
    ) -> PrimitiveEpisode:
        cmds: list[KeyStrokeCommand] = []
        min_dur = self.cfg.augmentation.min_note_duration_sec
        max_end = max(lead_in_sec + min_dur, duration_sec - tail_sec * 0.5)
        for row in notes:
            onset = float(row[0]) + lead_in_sec
            if onset >= max_end - min_dur:
                continue
            midi = int(round(float(row[2])))
            if midi not in env.midi_to_key:
                continue
            dur = min(float(row[1]), max_end - onset)
            if dur < min_dur:
                continue
            key_info = env.midi_to_key[midi]
            cmds.append(
                KeyStrokeCommand(
                    key_index=key_info.index,
                    midi=midi,
                    onset_sec=onset,
                    duration_sec=dur,
                    target_velocity=float(np.clip(row[3], 0.05, 1.0)),
                )
            )
        cmds.sort(key=lambda c: (c.onset_sec, c.key_index))
        if cmds:
            first_x = [env.key_x[c.key_index] for c in cmds[: min(3, len(cmds))]]
            init_wx = float(np.mean(first_x))
        else:
            init_wx = float(env.midi_to_key[60].x)
        return PrimitiveEpisode(
            category=category,
            commands=cmds,
            initial_wrist_x=init_wx,
            duration_sec=float(duration_sec),
        )

    def sample_episode(
        self,
        env: Piano88Bio22Env,
        rng: np.random.Generator,
        *,
        split: str = "train",
        duration_sec: float | None = None,
        collection: str | None = None,
    ) -> PrimitiveEpisode:
        """Sample a playable musical excerpt with optional 4D online augmentation."""
        s = self.cfg.sampling
        a = self.cfg.augmentation
        total_dur = s.duration_sec if duration_sec is None else float(duration_sec)
        active_dur = max(0.5, total_dur - s.lead_in_sec - s.tail_sec)
        white_only = s.white_keys_only or (not env.cfg.keyboard.enable_black_keys)

        # Pick eligible collection
        if collection is not None:
            pool = self._split_col_pool.get((split, collection), [])
            if not pool:
                raise ValueError(f"No eligible pieces in split={split!r}, collection={collection!r}")
            chosen_col = collection
        else:
            avail_cols = [c for (sp, c), ids in self._split_col_pool.items() if sp == split and ids]
            if not avail_cols:
                raise ValueError(f"No eligible corpus pieces found for split={split!r}")
            weights = np.array([s.collection_weights.get(c, 0.05) for c in avail_cols], dtype=np.float64)
            if weights.sum() <= 0.0:
                weights = np.ones(len(avail_cols), dtype=np.float64)
            weights /= weights.sum()
            chosen_col = str(rng.choice(avail_cols, p=weights))
            pool = self._split_col_pool[(split, chosen_col)]

        do_aug = a.enabled and (split == "train")
        for _attempt in range(24):
            pid = str(pool[int(rng.integers(0, len(pool)))])
            notes = self.get_piece_notes(pid, hand=s.hand)
            if len(notes) < s.min_notes_in_window:
                continue

            # 1. Tempo scaling (only in train augmentation)
            if do_aug:
                t_scale = float(rng.uniform(a.tempo_scale_range[0], a.tempo_scale_range[1]))
                notes[:, 0] /= t_scale
                notes[:, 1] = np.maximum(a.min_note_duration_sec, notes[:, 1] / t_scale)

            # 2. Candidate window selection
            onsets = notes[:, 0]
            if white_only and not s.allow_white_key_diatonic_snap:
                is_black = np.isin(notes[:, 2].astype(np.int32) % 12, list(BLACK_PITCH_CLASSES))
                valid_starts: list[int] = []
                n = len(notes)
                j = 0
                for i in range(n):
                    t_end = onsets[i] + active_dur
                    while j < n and onsets[j] <= t_end:
                        j += 1
                    if (j - i) >= s.min_notes_in_window:
                        if float(np.mean(is_black[i:j])) <= s.max_black_ratio_in_window:
                            valid_starts.append(i)
                if not valid_starts:
                    continue
                start_idx = valid_starts[int(rng.integers(0, len(valid_starts)))]
                t_win = float(onsets[start_idx])
            else:
                piece_end = float(onsets[-1])
                max_start = max(0.0, piece_end - active_dur * 0.75)
                t_win = float(rng.uniform(0.0, max_start)) if max_start > 0.0 else 0.0

            mask = (onsets >= t_win - 1e-4) & (onsets <= t_win + active_dur)
            excerpt = notes[mask].copy()
            if len(excerpt) < s.min_notes_in_window:
                continue
            excerpt[:, 0] -= float(excerpt[0, 0])

            # 3. Playability filter (register, white-key snap if allowed, span & polyphony)
            excerpt = _apply_playability_filter(
                excerpt,
                midi_range=s.midi_range,
                white_only=white_only,
                max_polyphony=s.max_polyphony,
                max_chord_span_semitones=s.max_chord_span_semitones,
                simultaneous_onset_tol_sec=s.simultaneous_onset_tol_sec,
            )
            if len(excerpt) < s.min_notes_in_window:
                continue

            # 4. Pitch transposition & dynamic envelope augmentation
            if do_aug:
                steps = int(rng.integers(a.transpose_steps_range[0], a.transpose_steps_range[1] + 1))
                excerpt = _transpose_notes(
                    excerpt,
                    steps,
                    mode=a.transpose_mode,
                    midi_range=s.midi_range,
                    white_only=white_only,
                )
                v_scale = float(rng.uniform(a.velocity_scale_range[0], a.velocity_scale_range[1]))
                v_shift = float(rng.uniform(a.velocity_shift_range[0], a.velocity_shift_range[1]))
                v_noise = rng.normal(0.0, a.velocity_jitter_std, size=len(excerpt)).astype(np.float32)
                excerpt[:, 3] = np.clip(
                    excerpt[:, 3] * v_scale + v_shift + v_noise,
                    a.velocity_clip[0],
                    a.velocity_clip[1],
                )

            return self._notes_to_episode(
                env,
                excerpt,
                category=f"corpus:{chosen_col}:{pid}",
                duration_sec=total_dur,
                lead_in_sec=s.lead_in_sec,
                tail_sec=s.tail_sec,
            )

        raise RuntimeError(f"Failed to sample a valid corpus excerpt for split={split!r}, col={chosen_col!r}")

    def build_song_episode(
        self,
        env: Piano88Bio22Env,
        piece_id: str,
        *,
        hand: str | None = None,
        start_sec: float = 0.0,
        max_duration_sec: float | None = None,
        white_keys_only: bool | None = None,
        apply_playability_filter: bool = True,
    ) -> PrimitiveEpisode:
        """Build a deterministic, unaugmented complete-song (or bounded) episode for evaluation/workbench."""
        s = self.cfg.sampling
        meta = self.pieces_by_id[piece_id]
        notes = self.get_piece_notes(piece_id, hand=hand or s.hand)
        if len(notes) == 0:
            raise ValueError(f"Piece {piece_id!r} has no notes for hand={hand or s.hand!r}")

        if start_sec > 0.0:
            notes = notes[notes[:, 0] >= start_sec - 1e-4].copy()
            if len(notes) > 0:
                notes[:, 0] -= start_sec

        if max_duration_sec is not None:
            active_lim = max(0.5, float(max_duration_sec) - s.lead_in_sec - s.tail_sec)
            notes = notes[notes[:, 0] <= active_lim].copy()

        w_only = (s.white_keys_only or (not env.cfg.keyboard.enable_black_keys)) if white_keys_only is None else white_keys_only
        if apply_playability_filter and len(notes) > 0:
            notes = _apply_playability_filter(
                notes,
                midi_range=s.midi_range,
                white_only=w_only,
                max_polyphony=s.max_polyphony,
                max_chord_span_semitones=s.max_chord_span_semitones,
                simultaneous_onset_tol_sec=s.simultaneous_onset_tol_sec,
            )

        if len(notes) == 0:
            raise ValueError(f"Piece {piece_id!r} has no playable notes after filtering.")
        song_end = float(np.max(notes[:, 0] + notes[:, 1]))
        total_dur = song_end + s.lead_in_sec + s.tail_sec
        if max_duration_sec is not None:
            total_dur = min(total_dur, float(max_duration_sec))
        return self._notes_to_episode(
            env,
            notes,
            category=f"song:{meta['collection']}:{piece_id}",
            duration_sec=total_dur,
            lead_in_sec=s.lead_in_sec,
            tail_sec=s.tail_sec,
        )
