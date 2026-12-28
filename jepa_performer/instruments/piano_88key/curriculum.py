"""Procedural Piano Technique Curriculum Generator (100% Synthetic, Zero Fixed-Piece Dependency).

Generates musically valid, 12-key randomized training scores organized by classical piano
pedagogy stages so JEPA / INTACT-Zero naturally masters each technique without memorizing
fixed repertoire (all Hanon No.1-20 & P2 showcase pieces remain strictly held-out evaluation!):

  1. `legato`        : Connected 5-finger runs, diatonic scales & step/skip motifs (gate 0.88-0.94)
  2. `broken_chords` : Alberti & triad broken-chord patterns across chord progressions
  3. `block_chords`  : Simultaneous 2-note intervals (3rds/5ths/6ths) & 3-note triads/inversions
  4. `arpeggios`     : 1-2 octave ascending/descending arpeggios & cross-register glides
"""

from __future__ import annotations

import numpy as np

from jepa_performer.instruments.piano_88key.hanon import KEY_NAMES_12, MAJOR_SCALE_SEMITONES, Piece88, ScoreNote88

MINOR_SCALE_SEMITONES = [0, 2, 3, 5, 7, 8, 10]


def _scale_midi(root_midi: int, degree: int, scale: list[int]) -> int:
    oct_shift, deg_mod = divmod(degree, len(scale))
    return int(np.clip(root_midi + 12 * oct_shift + scale[deg_mod], 24, 104))


def generate_legato_piece(rng: np.random.Generator, bpm: float) -> Piece88:
    """Connected 5-finger / diatonic scale passages across all 12 major & minor keys."""
    root_midi = int(rng.integers(48, 76))  # C3..E5 (all 12 pitch classes)
    scale = MAJOR_SCALE_SEMITONES if rng.random() < 0.75 else MINOR_SCALE_SEMITONES
    gate = float(rng.uniform(0.86, 0.94))
    note_beats = float(rng.choice([0.5, 0.5, 0.75]))

    # Pick a musical diatonic motif (stepwise, turn, thirds, or 5-finger wave) and sequence it
    motifs = [
        [0, 1, 2, 3, 4, 3, 2, 1],
        [0, 2, 1, 3, 2, 4, 3, 2],
        [0, 1, 2, 4, 3, 2, 1, 0],
        [4, 3, 2, 1, 0, 1, 2, 3],
        [0, 2, 3, 4, 5, 4, 3, 2],
        [0, 1, 3, 2, 4, 3, 5, 4],
    ]
    motif = motifs[int(rng.integers(0, len(motifs)))]
    n_bars = int(rng.integers(3, 5))
    shift_dir = int(rng.choice([-1, 1]))

    notes: list[ScoreNote88] = []
    cursor = 1.0
    for bar in range(n_bars):
        base_deg = bar * shift_dir
        for deg in motif:
            m = _scale_midi(root_midi, base_deg + deg, scale)
            vel = float(rng.uniform(0.68, 0.86))
            notes.append(ScoreNote88(midi=m, start_beat=cursor, duration_beats=note_beats * gate, velocity=vel))
            cursor += note_beats

    key_name = KEY_NAMES_12[root_midi % 12]
    return Piece88(
        id="curr_legato",
        title=f"Procedural Legato ({key_name})",
        subtitle="curriculum:legato",
        default_bpm=bpm,
        lead_in_beats=1.0,
        notes=notes,
        split="train",
    )


def generate_broken_chord_piece(rng: np.random.Generator, bpm: float) -> Piece88:
    """Broken chords & Alberti-style patterns over diatonic progressions in all 12 keys."""
    root_midi = int(rng.integers(48, 74))
    scale = MAJOR_SCALE_SEMITONES if rng.random() < 0.75 else MINOR_SCALE_SEMITONES
    gate = float(rng.uniform(0.82, 0.88))
    note_beats = 0.5

    patterns = [
        [0, 2, 4, 2],       # Rising-falling triad
        [0, 4, 2, 4],       # Alberti bass
        [0, 2, 4, 5, 4, 2], # 6th broken chord
        [4, 2, 0, 2],       # Descending triad
        [0, 2, 4, 7, 4, 2], # Octave broken triad
    ]
    pat = patterns[int(rng.integers(0, len(patterns)))]
    prog = [0, 3, 4, 0, 1, 4, 0] if rng.random() < 0.5 else [0, 1, 2, 3, 4, 3, 2, 0]
    n_chords = int(rng.integers(5, min(8, len(prog)) + 1))

    notes: list[ScoreNote88] = []
    cursor = 1.0
    for deg_root in prog[:n_chords]:
        for off in pat:
            m = _scale_midi(root_midi, deg_root + off, scale)
            vel = float(rng.uniform(0.68, 0.86))
            notes.append(ScoreNote88(midi=m, start_beat=cursor, duration_beats=note_beats * gate, velocity=vel))
            cursor += note_beats

    key_name = KEY_NAMES_12[root_midi % 12]
    return Piece88(
        id="curr_broken_chords",
        title=f"Procedural Broken Chords ({key_name})",
        subtitle="curriculum:broken_chords",
        default_bpm=bpm,
        lead_in_beats=1.0,
        notes=notes,
        split="train",
    )


def generate_block_chord_piece(rng: np.random.Generator, bpm: float) -> Piece88:
    """Simultaneous 2-note intervals & 3-note triads/inversions across all 12 keys."""
    root_midi = int(rng.integers(48, 74))
    scale = MAJOR_SCALE_SEMITONES if rng.random() < 0.75 else MINOR_SCALE_SEMITONES
    gate = float(rng.uniform(0.82, 0.90))
    n_events = int(rng.integers(12, 18))

    notes: list[ScoreNote88] = []
    cursor = 1.0
    cur_deg = 0
    for _ in range(n_events):
        ctype = int(rng.integers(0, 5))
        if ctype == 0:
            offs = (0, 2)      # 3rd dyad
        elif ctype == 1:
            offs = (0, 4)      # 5th dyad
        elif ctype == 2:
            offs = (0, 5)      # 6th dyad (exercises thumb-pinky span!)
        elif ctype == 3:
            offs = (0, 2, 4)   # Root-position triad
        else:
            offs = (0, 2, 5)   # 1st/2nd inversion triad
        dur = float(rng.choice([0.75, 1.0, 1.0]))
        vel = float(rng.uniform(0.70, 0.88))
        for off in offs:
            m = _scale_midi(root_midi, cur_deg + off, scale)
            notes.append(ScoreNote88(midi=m, start_beat=cursor, duration_beats=dur * gate, velocity=vel))
        cursor += dur
        cur_deg = int(np.clip(cur_deg + int(rng.choice([-2, -1, 0, 1, 2])), -2, 6))

    key_name = KEY_NAMES_12[root_midi % 12]
    return Piece88(
        id="curr_block_chords",
        title=f"Procedural Block Chords ({key_name})",
        subtitle="curriculum:block_chords",
        default_bpm=bpm,
        lead_in_beats=1.0,
        notes=notes,
        split="train",
    )


def generate_arpeggio_piece(rng: np.random.Generator, bpm: float) -> Piece88:
    """1-to-2 octave ascending & descending arpeggios across all 12 keys."""
    root_midi = int(rng.integers(46, 68))
    scale = MAJOR_SCALE_SEMITONES if rng.random() < 0.75 else MINOR_SCALE_SEMITONES
    gate = float(rng.uniform(0.82, 0.88))
    note_beats = 0.5

    # Ascending 2-octave triad/7th arpeggio then descending back
    use_7th = bool(rng.random() < 0.35)
    arp_up = [0, 2, 4, 6, 7, 9, 11, 13, 14] if use_7th else [0, 2, 4, 7, 9, 11, 14]
    arp_seq = arp_up + list(reversed(arp_up[:-1]))

    notes: list[ScoreNote88] = []
    cursor = 1.0
    for rep in range(2):
        shift = 0 if rep == 0 else int(rng.choice([-1, 1, 2, 3]))
        for deg in arp_seq:
            m = _scale_midi(root_midi, deg + shift, scale)
            vel = float(rng.uniform(0.68, 0.86))
            notes.append(ScoreNote88(midi=m, start_beat=cursor, duration_beats=note_beats * gate, velocity=vel))
            cursor += note_beats

    key_name = KEY_NAMES_12[root_midi % 12]
    return Piece88(
        id="curr_arpeggio",
        title=f"Procedural Arpeggio ({key_name})",
        subtitle="curriculum:arpeggios",
        default_bpm=bpm,
        lead_in_beats=1.0,
        notes=notes,
        split="train",
    )


def sample_curriculum_piece(rng: np.random.Generator, stage_progress: float = 1.0) -> tuple[Piece88, float]:
    """Sample a procedural training piece according to curriculum stage_progress in [0.0, 1.0].

    Early stage emphasizes legato & broken chords; mid/late stages smoothly ramp up block chords
    and wide cross-octave arpeggios across all 12 keys. Zero fixed Hanon pieces are used!
    """
    p = float(np.clip(stage_progress, 0.0, 1.0))
    bpm = float(rng.uniform(74.0, 100.0))

    if p < 0.35:
        weights = [0.50, 0.35, 0.15, 0.00]  # legato, broken, block, arpeggio
    elif p < 0.70:
        weights = [0.35, 0.25, 0.25, 0.15]
    else:
        weights = [0.25, 0.25, 0.30, 0.20]

    choice = int(rng.choice(4, p=weights))
    if choice == 0:
        return generate_legato_piece(rng, bpm), bpm
    if choice == 1:
        return generate_broken_chord_piece(rng, bpm), bpm
    if choice == 2:
        return generate_block_chord_piece(rng, bpm), bpm
    return generate_arpeggio_piece(rng, bpm), bpm
