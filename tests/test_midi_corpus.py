"""Unit tests for dual-hand score parsing, corpus indexing, playability filtering, and augmentation."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from src.data.midi_corpus import (
    CorpusAugmentationConfig,
    CorpusSamplingConfig,
    DualHandCorpus,
    MidiCorpusConfig,
    _apply_playability_filter,
    _transpose_notes,
)
from src.data.score_parser import (
    BLACK_PITCH_CLASSES,
    ParserConfig,
    export_dacapo_hanon_part1_to_midi,
    note_name_to_midi,
    parse_midi_file,
    parse_musicxml_file,
)
from src.env import Piano88Bio22Env, load_env_config


def _test_parser_cfg() -> ParserConfig:
    return ParserConfig(
        default_bpm=120.0,
        min_bpm=40.0,
        max_bpm=220.0,
        default_velocity=0.62,
        min_note_duration_sec=0.04,
        max_note_duration_sec=4.0,
        same_pitch_release_gap_sec=0.02,
        midi_hand_split_pitch=60,
        midi_vel_divisor=127.0,
        midi_ticks_per_beat=480,
        dynamics_velocity_map={"pp": 0.35, "p": 0.46, "mf": 0.65, "f": 0.78, "ff": 0.88},
    )


def test_note_name_to_midi() -> None:
    assert note_name_to_midi("C4") == 60
    assert note_name_to_midi("A4") == 69
    assert note_name_to_midi("F#3") == 54
    assert note_name_to_midi("Bb5") == 82


def test_musicxml_mxl_dual_hand_ties_and_8va(tmp_path: Path) -> None:
    xml_text = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>2</divisions></attributes>
      <direction><direction-type><dynamics><f/></dynamics></direction-type><sound tempo="120"/></direction>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><tie type="start"/><staff>1</staff></note>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><tie type="stop"/><staff>1</staff></note>
      <direction><direction-type><octave-shift type="down" size="8"/></direction-type><staff>1</staff></direction>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>2</duration><staff>1</staff></note>
      <note><chord/><pitch><step>G</step><octave>4</octave></pitch><duration>2</duration><staff>1</staff></note>
      <direction><direction-type><octave-shift type="stop" size="8"/></direction-type><staff>1</staff></direction>
      <backup><duration>6</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><staff>2</staff></note>
      <note><pitch><step>G</step><octave>2</octave></pitch><duration>2</duration><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>
"""
    mxl_path = tmp_path / "sample.mxl"
    with zipfile.ZipFile(mxl_path, "w") as zf:
        zf.writestr("sample.musicxml", xml_text)

    sc = parse_musicxml_file(mxl_path, _test_parser_cfg(), piece_id="test_1", collection="test")
    # RH: tied C4 (dur=1.0s at 120bpm) + 8va chord E5 (76) & G5 (79) at t=1.0s (dur=0.5s)
    assert len(sc.rh_notes) == 3
    assert len(sc.lh_notes) == 2
    assert int(sc.rh_notes[0, 2]) == 60
    assert pytest.approx(float(sc.rh_notes[0, 1]), abs=1e-3) == 1.0
    assert sorted(int(m) for m in sc.rh_notes[1:, 2]) == [76, 79]
    assert pytest.approx(float(sc.rh_notes[1, 3]), abs=1e-3) == 0.78
    # LH preserved completely: C3 (48) and G2 (43)
    assert [int(m) for m in sc.lh_notes[:, 2]] == [48, 43]


def test_dacapo_hanon_dual_track_midi_roundtrip(tmp_path: Path) -> None:
    entry = {
        "number": 20,
        "right": [["E3", "G3", "C4", "E4"], ["E3+C4"]],
        "left": [["E2", "G2", "C3", "E3"], ["E2+C3"]],
    }
    mid_path = tmp_path / "hanon_no20.mid"
    export_dacapo_hanon_part1_to_midi(
        entry,
        mid_path,
        bpm=120.0,
        subdivision_beats=0.25,
        closing_note_beats=2.0,
        note_gate_ratio=0.9,
        default_velocity=0.65,
        ticks_per_beat=480,
    )
    sc = parse_midi_file(mid_path, _test_parser_cfg(), piece_id="hanon_no20", collection="hanon")
    assert len(sc.rh_notes) == 6
    assert len(sc.lh_notes) == 6
    assert int(sc.rh_notes[0, 2]) == 52  # E3
    assert int(sc.lh_notes[0, 2]) == 40  # E2
    # Final chord has 2 simultaneous notes in both hands
    assert sorted(int(m) for m in sc.rh_notes[-2:, 2]) == [52, 60]
    assert sorted(int(m) for m in sc.lh_notes[-2:, 2]) == [40, 48]


def test_playability_filter_and_diatonic_white_transposition() -> None:
    # Simultaneous 4-note chord spanning 16 semitones -> trimmed to top 3 within 12 semitones
    notes = np.array(
        [
            [0.0, 0.4, 55.0, 0.6],
            [0.0, 0.4, 60.0, 0.6],
            [0.0, 0.4, 64.0, 0.6],
            [0.0, 0.4, 71.0, 0.6],
        ],
        dtype=np.float32,
    )
    filtered = _apply_playability_filter(
        notes,
        midi_range=(48, 84),
        white_only=True,
        max_polyphony=3,
        max_chord_span_semitones=12,
        simultaneous_onset_tol_sec=0.025,
    )
    assert len(filtered) == 3
    assert [int(m) for m in filtered[:, 2]] == [60, 64, 71]
    assert int(filtered[-1, 2] - filtered[0, 2]) <= 12

    shifted = _transpose_notes(filtered, 2, mode="diatonic_white", midi_range=(48, 84), white_only=True)
    # C4->E4 (64), E4->G4 (67), B4->D5 (74): all strictly white keys
    assert [int(m) for m in shifted[:, 2]] == [64, 67, 74]
    assert all((int(m) % 12) not in BLACK_PITCH_CLASSES for m in shifted[:, 2])


def test_dual_hand_corpus_sampling_and_full_song_build(tmp_path: Path) -> None:
    # Create synthetic miniature dual-hand corpus on disk
    rh = np.array(
        [[i * 0.25, 0.22, float(m), 0.6] for i, m in enumerate([60, 62, 64, 65, 67, 69, 71, 72, 71, 69, 67, 65, 64, 62, 60])],
        dtype=np.float32,
    )
    lh = rh.copy()
    lh[:, 2] -= 12.0
    np.savez_compressed(tmp_path / "corpus_notes.npz", p1__rh=rh, p1__lh=lh, p2__rh=rh, p2__lh=lh)
    index_obj = {
        "total_pieces": 2,
        "collections": {"hanon": {"total": 2, "train": 1, "eval": 1}},
        "pieces": [
            {"piece_id": "p1", "collection": "hanon", "composer": "Hanon", "title": "No.1", "split": "train", "total_duration_sec": 3.72},
            {"piece_id": "p2", "collection": "hanon", "composer": "Hanon", "title": "No.2", "split": "eval", "total_duration_sec": 3.72},
        ],
    }
    (tmp_path / "corpus_index.json").write_text(json.dumps(index_obj), encoding="utf-8")

    cfg = MidiCorpusConfig(
        corpus_root=str(tmp_path),
        index_filename="corpus_index.json",
        notes_filename="corpus_notes.npz",
        env_config_path="configs/env/piano88_bio22_listening.yaml",
        sampling=CorpusSamplingConfig(
            hand="right",
            lead_in_sec=0.3,
            tail_sec=0.4,
            duration_sec=5.0,
            min_notes_in_window=6,
            midi_range=(48, 84),
            white_keys_only=True,
            allow_white_key_diatonic_snap=False,
            max_black_ratio_in_window=0.0,
            max_polyphony=3,
            max_chord_span_semitones=12,
            simultaneous_onset_tol_sec=0.025,
            collection_weights={"hanon": 1.0},
        ),
        augmentation=CorpusAugmentationConfig(
            enabled=True,
            transpose_mode="diatonic_white",
            transpose_steps_range=(-3, 3),
            tempo_scale_range=(0.8, 1.2),
            velocity_scale_range=(0.8, 1.2),
            velocity_shift_range=(-0.05, 0.05),
            velocity_jitter_std=0.03,
            velocity_clip=(0.25, 0.9),
            min_note_duration_sec=0.05,
        ),
    )
    corpus = DualHandCorpus(cfg)
    assert len(corpus.get_piece_notes("p1", hand="left")) == 15
    assert len(corpus.get_piece_notes("p1", hand="both")) == 30

    env = Piano88Bio22Env(cfg=load_env_config("configs/env/piano88_bio22_listening.yaml"))
    rng = np.random.default_rng(42)
    ep = corpus.sample_episode(env, rng, split="train", duration_sec=5.0)
    assert ep.category == "corpus:hanon:p1"
    assert len(ep.commands) >= 6
    assert all(not env.midi_to_key[c.midi].is_black for c in ep.commands)

    song_ep = corpus.build_song_episode(env, "p2")
    assert song_ep.category == "song:hanon:p2"
    assert len(song_ep.commands) == 15
