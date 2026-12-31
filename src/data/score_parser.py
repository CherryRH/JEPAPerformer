"""Dual-hand MusicXML (.mxl/.musicxml/.xml), MIDI (.mid), and Hanon JSON score parser."""

from __future__ import annotations

import io
import math
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mido
import numpy as np

STEP_TO_SEMITONE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
BLACK_PITCH_CLASSES = frozenset({1, 3, 6, 8, 10})
PIANO_MIDI_MIN = 21
PIANO_MIDI_MAX = 108


@dataclass(frozen=True)
class ParserConfig:
    default_bpm: float
    min_bpm: float
    max_bpm: float
    default_velocity: float
    min_note_duration_sec: float
    max_note_duration_sec: float
    same_pitch_release_gap_sec: float
    midi_hand_split_pitch: int
    midi_vel_divisor: float
    midi_ticks_per_beat: int
    dynamics_velocity_map: dict[str, float]


@dataclass(frozen=True)
class DualHandScore:
    """Lossless dual-hand note representation: columns are [onset_sec, duration_sec, midi, velocity]."""

    piece_id: str
    collection: str
    composer: str
    title: str
    rh_notes: np.ndarray  # (N_rh, 4) float32
    lh_notes: np.ndarray  # (N_lh, 4) float32
    total_duration_sec: float
    metadata: dict[str, Any] = field(default_factory=dict)


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _empty_notes() -> np.ndarray:
    return np.zeros((0, 4), dtype=np.float32)


def note_name_to_midi(name: str) -> int:
    """Convert scientific pitch name such as 'C4', 'F#3', 'Bb5' to MIDI integer."""
    s = name.strip()
    step = s[0].upper()
    rest = s[1:]
    alter = 0
    while rest and rest[0] in ("#", "b", "s", "f"):
        ch = rest[0]
        if ch in ("#", "s"):
            alter += 1
        else:
            alter -= 1
        rest = rest[1:]
    octave = int(rest)
    return 12 * (octave + 1) + STEP_TO_SEMITONE[step] + alter


def _clean_hand_notes(
    raw_notes: list[tuple[float, float, int, float]],
    cfg: ParserConfig,
) -> np.ndarray:
    """Sort notes, clip to 88-key range, clamp durations, and enforce release gap on same-pitch re-attacks."""
    if not raw_notes:
        return _empty_notes()
    filtered = [
        (max(0.0, float(on)), float(dur), int(m), float(np.clip(v, 0.05, 1.0)))
        for on, dur, m, v in raw_notes
        if PIANO_MIDI_MIN <= int(m) <= PIANO_MIDI_MAX and float(dur) > 0.0
    ]
    if not filtered:
        return _empty_notes()
    filtered.sort(key=lambda x: (x[0], x[2]))

    # Deduplicate exact simultaneous identical pitches and enforce same-pitch release gap
    by_pitch: dict[int, list[list[float]]] = {}
    for on, dur, m, v in filtered:
        dur = float(np.clip(dur, cfg.min_note_duration_sec, cfg.max_note_duration_sec))
        bucket = by_pitch.setdefault(m, [])
        if bucket and abs(on - bucket[-1][0]) < 1e-4:
            bucket[-1][1] = max(bucket[-1][1], dur)
            bucket[-1][3] = max(bucket[-1][3], v)
            continue
        if bucket:
            prev = bucket[-1]
            max_end = on - cfg.same_pitch_release_gap_sec
            if prev[0] + prev[1] > max_end:
                prev[1] = max(cfg.min_note_duration_sec, max_end - prev[0])
        bucket.append([on, dur, float(m), v])

    merged = [row for rows in by_pitch.values() for row in rows]
    merged.sort(key=lambda x: (x[0], x[2]))
    return np.asarray(merged, dtype=np.float32)


def _extract_xml_bytes(path: Path) -> bytes:
    if path.suffix.lower() == ".mxl":
        with zipfile.ZipFile(path, "r") as zf:
            if "META-INF/container.xml" in zf.namelist():
                c_root = ET.fromstring(zf.read("META-INF/container.xml"))
                for rf in c_root.iter():
                    if _local_tag(rf.tag) == "rootfile" and "full-path" in rf.attrib:
                        fp = rf.attrib["full-path"]
                        if fp in zf.namelist():
                            return zf.read(fp)
            for name in zf.namelist():
                low = name.lower()
                if "meta-inf" not in low and (low.endswith(".musicxml") or low.endswith(".xml")):
                    return zf.read(name)
        raise ValueError(f"No MusicXML document found inside archive: {path}")
    return path.read_bytes()


def _parse_musicxml_part_notes(
    part_el: ET.Element,
    cfg: ParserConfig,
    initial_bpm: float,
) -> tuple[dict[str, list[tuple[float, float, int, float]]], float]:
    """Parse one MusicXML <part> into staff_id -> list[(onset_sec, dur_sec, midi, vel)]."""
    divisions = 1.0
    bpm = float(np.clip(initial_bpm, cfg.min_bpm, cfg.max_bpm))
    cur_vel = cfg.default_velocity
    measure_start_sec = 0.0
    staff_notes: dict[str, list[tuple[float, float, int, float]]] = {}
    # Active ties keyed by (staff, midi) -> [onset_sec, accumulated_dur_sec, vel]
    open_ties: dict[tuple[str, int], list[float]] = {}
    # Active 8va/8vb octave shifts keyed by staff -> semitone shift (+12 / -12 / 0)
    octave_shifts: dict[str, int] = {}

    for measure in part_el:
        if _local_tag(measure.tag) != "measure":
            continue
        cursor_div = 0.0
        last_note_start_div = 0.0
        max_div_in_measure = 0.0
        sec_per_div = (60.0 / bpm) / max(divisions, 1e-6)

        for child in measure:
            tag = _local_tag(child.tag)
            if tag == "attributes":
                for sub in child:
                    if _local_tag(sub.tag) == "divisions" and sub.text:
                        divisions = max(1.0, float(sub.text))
                        sec_per_div = (60.0 / bpm) / divisions
            elif tag == "direction":
                staff_id = "1"
                for sub in child:
                    st = _local_tag(sub.tag)
                    if st == "staff" and sub.text:
                        staff_id = sub.text.strip()
                for sub in child:
                    st = _local_tag(sub.tag)
                    if st == "sound":
                        if "tempo" in sub.attrib:
                            try:
                                bpm = float(np.clip(float(sub.attrib["tempo"]), cfg.min_bpm, cfg.max_bpm))
                                sec_per_div = (60.0 / bpm) / max(divisions, 1e-6)
                            except ValueError:
                                pass
                        if "dynamics" in sub.attrib:
                            try:
                                dyn_lo = min(cfg.dynamics_velocity_map.values())
                                dyn_hi = max(cfg.dynamics_velocity_map.values())
                                dyn_val = float(sub.attrib["dynamics"]) / 100.0
                                cur_vel = float(np.clip(dyn_val * cfg.default_velocity, dyn_lo, dyn_hi))
                            except ValueError:
                                pass
                    elif st == "direction-type":
                        for dt in sub:
                            dtt = _local_tag(dt.tag)
                            if dtt == "dynamics":
                                for d_el in dt:
                                    dname = _local_tag(d_el.tag).lower()
                                    if dname in cfg.dynamics_velocity_map:
                                        cur_vel = cfg.dynamics_velocity_map[dname]
                            elif dtt == "octave-shift":
                                otype = dt.attrib.get("type", "").lower()
                                osize = int(dt.attrib.get("size", "8"))
                                semitones = 12 if osize <= 8 else 24
                                if otype == "down":
                                    # MusicXML "down" means written notes are shifted down, sounding UP (+12, 8va)
                                    octave_shifts[staff_id] = semitones
                                elif otype == "up":
                                    # MusicXML "up" means sounding DOWN (-12, 8vb)
                                    octave_shifts[staff_id] = -semitones
                                elif otype == "stop":
                                    octave_shifts[staff_id] = 0
            elif tag == "sound":
                if "tempo" in child.attrib:
                    try:
                        bpm = float(np.clip(float(child.attrib["tempo"]), cfg.min_bpm, cfg.max_bpm))
                        sec_per_div = (60.0 / bpm) / max(divisions, 1e-6)
                    except ValueError:
                        pass
            elif tag == "backup":
                dur_el = next((s for s in child if _local_tag(s.tag) == "duration"), None)
                if dur_el is not None and dur_el.text:
                    cursor_div = max(0.0, cursor_div - float(dur_el.text))
            elif tag == "forward":
                dur_el = next((s for s in child if _local_tag(s.tag) == "duration"), None)
                if dur_el is not None and dur_el.text:
                    cursor_div += float(dur_el.text)
                    max_div_in_measure = max(max_div_in_measure, cursor_div)
            elif tag == "note":
                is_grace = any(_local_tag(s.tag) == "grace" for s in child)
                if is_grace:
                    continue
                is_chord = any(_local_tag(s.tag) == "chord" for s in child)
                is_rest = any(_local_tag(s.tag) == "rest" for s in child)
                dur_el = next((s for s in child if _local_tag(s.tag) == "duration"), None)
                dur_div = float(dur_el.text) if (dur_el is not None and dur_el.text) else 0.0
                start_div = last_note_start_div if is_chord else cursor_div
                if not is_chord:
                    last_note_start_div = cursor_div
                    cursor_div += dur_div
                    max_div_in_measure = max(max_div_in_measure, cursor_div)
                if is_rest or dur_div <= 0.0:
                    continue

                pitch_el = next((s for s in child if _local_tag(s.tag) == "pitch"), None)
                if pitch_el is None:
                    continue
                step = next((s.text for s in pitch_el if _local_tag(s.tag) == "step" and s.text), None)
                octave_txt = next((s.text for s in pitch_el if _local_tag(s.tag) == "octave" and s.text), None)
                alter_txt = next((s.text for s in pitch_el if _local_tag(s.tag) == "alter" and s.text), None)
                if step is None or octave_txt is None:
                    continue
                alter = int(round(float(alter_txt))) if alter_txt is not None else 0
                staff_el = next((s for s in child if _local_tag(s.tag) == "staff" and s.text), None)
                staff_id = staff_el.text.strip() if staff_el is not None else "1"
                midi = 12 * (int(octave_txt) + 1) + STEP_TO_SEMITONE[step.upper()] + alter
                midi += octave_shifts.get(staff_id, 0)

                onset_sec = measure_start_sec + start_div * sec_per_div
                dur_sec = dur_div * sec_per_div

                tie_types = {
                    s.attrib.get("type", "").lower()
                    for s in child
                    if _local_tag(s.tag) == "tie"
                }
                tkey = (staff_id, midi)
                if "stop" in tie_types and tkey in open_ties:
                    open_ties[tkey][1] += dur_sec
                    if "start" not in tie_types:
                        t_on, t_dur, t_vel = open_ties.pop(tkey)
                        staff_notes.setdefault(staff_id, []).append((t_on, t_dur, midi, t_vel))
                elif "start" in tie_types:
                    if tkey in open_ties:
                        t_on, t_dur, t_vel = open_ties.pop(tkey)
                        staff_notes.setdefault(staff_id, []).append((t_on, t_dur, midi, t_vel))
                    open_ties[tkey] = [onset_sec, dur_sec, cur_vel]
                else:
                    staff_notes.setdefault(staff_id, []).append((onset_sec, dur_sec, midi, cur_vel))

        measure_start_sec += max_div_in_measure * sec_per_div

    # Flush any unclosed ties cleanly
    for (staff_id, midi), (t_on, t_dur, t_vel) in open_ties.items():
        staff_notes.setdefault(staff_id, []).append((t_on, t_dur, midi, t_vel))

    return staff_notes, bpm


def parse_musicxml_file(
    path: str | Path,
    cfg: ParserConfig,
    *,
    piece_id: str,
    collection: str,
    composer: str = "",
    title: str = "",
) -> DualHandScore:
    """Parse a .mxl/.musicxml/.xml piano score preserving complete RH (staff 1) and LH (staff 2)."""
    p = Path(path)
    root = ET.fromstring(_extract_xml_bytes(p))

    part_names: dict[str, str] = {}
    for sp in root.iter():
        if _local_tag(sp.tag) == "score-part":
            pid = sp.attrib.get("id", "")
            pname = ""
            for ch in sp:
                if _local_tag(ch.tag) == "part-name" and ch.text:
                    pname = ch.text.strip()
            part_names[pid] = pname

    parts = [el for el in root if _local_tag(el.tag) == "part"]
    if not parts:
        return DualHandScore(piece_id, collection, composer, title or p.stem, _empty_notes(), _empty_notes(), 0.0)

    # Extract initial global tempo from first part so multi-part pieces share tempo
    first_tempo = cfg.default_bpm
    for s_el in root.iter():
        if _local_tag(s_el.tag) == "sound" and "tempo" in s_el.attrib:
            try:
                first_tempo = float(np.clip(float(s_el.attrib["tempo"]), cfg.min_bpm, cfg.max_bpm))
                break
            except ValueError:
                pass

    parsed_parts: list[tuple[str, str, dict[str, list[tuple[float, float, int, float]]]]] = []
    for pt in parts:
        pid = pt.attrib.get("id", "")
        st_map, _ = _parse_musicxml_part_notes(pt, cfg, initial_bpm=first_tempo)
        parsed_parts.append((pid, part_names.get(pid, ""), st_map))

    rh_raw: list[tuple[float, float, int, float]] = []
    lh_raw: list[tuple[float, float, int, float]] = []
    is_four_hands = False

    if len(parsed_parts) == 1:
        st_map = parsed_parts[0][2]
        rh_raw = st_map.get("1", [])
        lh_raw = st_map.get("2", [])
    else:
        p1_name = parsed_parts[0][1].lower()
        p2_name = parsed_parts[1][1].lower()
        p1_staves = parsed_parts[0][2]
        p2_staves = parsed_parts[1][2]
        four_hand_hint = (
            "primo" in p1_name
            or "student" in p1_name
            or "secondo" in p2_name
            or "teacher" in p2_name
            or len(p2_staves) >= 2
        )
        if four_hand_hint:
            # Four-hands duet (e.g. Beyer Primo/Secondo): P1 is the primary student piano part.
            is_four_hands = True
            rh_raw = p1_staves.get("1", [])
            lh_raw = p1_staves.get("2", [])
        else:
            # Two separate single-staff parts representing RH (part 1) and LH (part 2)
            rh_raw = [n for lst in p1_staves.values() for n in lst]
            lh_raw = [n for lst in p2_staves.values() for n in lst]

    rh = _clean_hand_notes(rh_raw, cfg)
    lh = _clean_hand_notes(lh_raw, cfg)

    # Shift piece start time to 0.0 if there is leading silence
    starts = []
    if len(rh) > 0:
        starts.append(float(rh[0, 0]))
    if len(lh) > 0:
        starts.append(float(lh[0, 0]))
    if starts:
        t0 = min(starts)
        if t0 > 1e-4:
            if len(rh) > 0:
                rh[:, 0] -= t0
            if len(lh) > 0:
                lh[:, 0] -= t0

    ends = [0.0]
    if len(rh) > 0:
        ends.append(float(np.max(rh[:, 0] + rh[:, 1])))
    if len(lh) > 0:
        ends.append(float(np.max(lh[:, 0] + lh[:, 1])))

    return DualHandScore(
        piece_id=piece_id,
        collection=collection,
        composer=composer,
        title=title or p.stem,
        rh_notes=rh,
        lh_notes=lh,
        total_duration_sec=max(ends),
        metadata={
            "source_format": p.suffix.lower().lstrip("."),
            "num_parts": len(parsed_parts),
            "is_four_hands": is_four_hands,
            "raw_path": str(p.as_posix()),
        },
    )


def parse_midi_file(
    path: str | Path,
    cfg: ParserConfig,
    *,
    piece_id: str,
    collection: str,
    composer: str = "",
    title: str = "",
) -> DualHandScore:
    """Parse a standard MIDI file into DualHandScore, preserving separate RH/LH tracks when present."""
    p = Path(path)
    mid = mido.MidiFile(str(p))
    tpb = max(1, int(mid.ticks_per_beat))

    # Build global tempo map (tick -> tempo_us_per_beat)
    tempo_events: list[tuple[int, int]] = [(0, mido.bpm2tempo(cfg.default_bpm))]
    for tr in mid.tracks:
        abs_tick = 0
        for msg in tr:
            abs_tick += msg.time
            if msg.type == "set_tempo":
                tempo_events.append((abs_tick, int(msg.tempo)))
    tempo_events.sort(key=lambda x: x[0])

    def _tick_to_sec(target_tick: int) -> float:
        sec = 0.0
        prev_tick = 0
        cur_tempo = tempo_events[0][1]
        for tk, tmp in tempo_events:
            if tk >= target_tick:
                break
            if tk > prev_tick:
                sec += mido.tick2second(tk - prev_tick, tpb, cur_tempo)
                prev_tick = tk
            cur_tempo = tmp
        if target_tick > prev_tick:
            sec += mido.tick2second(target_tick - prev_tick, tpb, cur_tempo)
        return sec

    track_note_lists: list[tuple[str, list[tuple[float, float, int, float]]]] = []
    for idx, tr in enumerate(mid.tracks):
        abs_tick = 0
        tr_name = ""
        active: dict[tuple[int, int], tuple[float, float]] = {}
        notes: list[tuple[float, float, int, float]] = []
        for msg in tr:
            abs_tick += msg.time
            if msg.type == "track_name":
                tr_name = str(msg.name)
            elif msg.type == "note_on" and msg.velocity > 0:
                t_sec = _tick_to_sec(abs_tick)
                key = (int(msg.channel), int(msg.note))
                if key in active:
                    on_s, vel_s = active.pop(key)
                    notes.append((on_s, max(cfg.min_note_duration_sec, t_sec - on_s), int(msg.note), vel_s))
                active[key] = (t_sec, float(msg.velocity) / cfg.midi_vel_divisor)
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                key = (int(msg.channel), int(msg.note))
                if key in active:
                    on_s, vel_s = active.pop(key)
                    t_sec = _tick_to_sec(abs_tick)
                    notes.append((on_s, max(cfg.min_note_duration_sec, t_sec - on_s), int(msg.note), vel_s))
        if notes:
            track_note_lists.append((tr_name or f"track_{idx}", notes))

    rh_raw: list[tuple[float, float, int, float]] = []
    lh_raw: list[tuple[float, float, int, float]] = []
    if len(track_note_lists) == 2:
        # Assign higher-register track to RH, lower-register track to LH
        m0 = float(np.mean([n[2] for n in track_note_lists[0][1]]))
        m1 = float(np.mean([n[2] for n in track_note_lists[1][1]]))
        if m0 >= m1:
            rh_raw, lh_raw = track_note_lists[0][1], track_note_lists[1][1]
        else:
            rh_raw, lh_raw = track_note_lists[1][1], track_note_lists[0][1]
    else:
        for _, nlist in track_note_lists:
            for n in nlist:
                if n[2] >= cfg.midi_hand_split_pitch:
                    rh_raw.append(n)
                else:
                    lh_raw.append(n)

    rh = _clean_hand_notes(rh_raw, cfg)
    lh = _clean_hand_notes(lh_raw, cfg)
    starts = []
    if len(rh) > 0:
        starts.append(float(rh[0, 0]))
    if len(lh) > 0:
        starts.append(float(lh[0, 0]))
    if starts:
        t0 = min(starts)
        if t0 > 1e-4:
            if len(rh) > 0:
                rh[:, 0] -= t0
            if len(lh) > 0:
                lh[:, 0] -= t0

    ends = [0.0]
    if len(rh) > 0:
        ends.append(float(np.max(rh[:, 0] + rh[:, 1])))
    if len(lh) > 0:
        ends.append(float(np.max(lh[:, 0] + lh[:, 1])))

    return DualHandScore(
        piece_id=piece_id,
        collection=collection,
        composer=composer,
        title=title or p.stem,
        rh_notes=rh,
        lh_notes=lh,
        total_duration_sec=max(ends),
        metadata={
            "source_format": "mid",
            "num_tracks": len(track_note_lists),
            "raw_path": str(p.as_posix()),
        },
    )


def export_dacapo_hanon_part1_to_midi(
    entry: dict[str, Any],
    out_midi_path: Path,
    *,
    bpm: float,
    subdivision_beats: float,
    closing_note_beats: float,
    note_gate_ratio: float,
    default_velocity: float,
    ticks_per_beat: int,
) -> Path:
    """Convert one dacapo Hanon Part I JSON exercise (RH + LH) into a lossless 2-track MIDI file."""
    mid = mido.MidiFile(ticks_per_beat=ticks_per_beat)
    tempo_track = mido.MidiTrack()
    tempo_track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    mid.tracks.append(tempo_track)

    step_ticks = max(1, int(round(subdivision_beats * ticks_per_beat)))
    gate_ticks = max(1, int(round(step_ticks * note_gate_ratio)))
    close_ticks = max(1, int(round(closing_note_beats * ticks_per_beat)))
    vel_midi = int(np.clip(round(default_velocity * 127.0), 1, 127))

    def _build_hand_track(name: str, bars: list[Any]) -> mido.MidiTrack:
        tr = mido.MidiTrack()
        tr.append(mido.MetaMessage("track_name", name=name, time=0))
        events: list[tuple[int, int, int, int]] = []  # (tick, order, midi, vel)
        cur_tick = 0
        for bar_idx, bar in enumerate(bars):
            is_last_bar = bar_idx == len(bars) - 1
            for item in bar:
                raw_items = item if isinstance(item, list) else [item]
                pitches: list[str] = []
                for elem in raw_items:
                    if isinstance(elem, str):
                        pitches.extend(part.strip() for part in elem.split("+") if part.strip())
                dur_t = close_ticks if (is_last_bar and len(bar) == 1) else gate_ticks
                adv_t = close_ticks if (is_last_bar and len(bar) == 1) else step_ticks
                for pname in pitches:
                    m = note_name_to_midi(pname)
                    events.append((cur_tick, 1, m, vel_midi))
                    events.append((cur_tick + dur_t, 0, m, 0))
                cur_tick += adv_t
        events.sort(key=lambda e: (e[0], e[1], e[2]))
        last_tick = 0
        for tk, _, m, v in events:
            dt = tk - last_tick
            last_tick = tk
            msg_type = "note_on" if v > 0 else "note_off"
            tr.append(mido.Message(msg_type, note=m, velocity=v, time=dt))
        return tr

    mid.tracks.append(_build_hand_track("Right Hand", entry["right"]))
    mid.tracks.append(_build_hand_track("Left Hand", entry["left"]))
    out_midi_path.parent.mkdir(parents=True, exist_ok=True)
    mid.save(str(out_midi_path))
    return out_midi_path


def parse_score_file(
    path: str | Path,
    cfg: ParserConfig,
    *,
    piece_id: str,
    collection: str,
    composer: str = "",
    title: str = "",
) -> DualHandScore:
    """Dispatch MusicXML (.mxl/.musicxml/.xml) or MIDI (.mid/.midi) to the appropriate parser."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext in (".mxl", ".musicxml", ".xml"):
        return parse_musicxml_file(p, cfg, piece_id=piece_id, collection=collection, composer=composer, title=title)
    if ext in (".mid", ".midi"):
        return parse_midi_file(p, cfg, piece_id=piece_id, collection=collection, composer=composer, title=title)
    raise ValueError(f"Unsupported score format: {p}")


def summarize_hand_stats(notes: np.ndarray, simultaneous_tol_sec: float = 0.025) -> dict[str, Any]:
    """Compute polyphony, chord span, pitch range, and black-key ratio statistics for one hand."""
    n = int(len(notes))
    if n == 0:
        return {
            "note_count": 0,
            "black_count": 0,
            "black_ratio": 0.0,
            "pitch_min": 0,
            "pitch_max": 0,
            "max_polyphony": 0,
            "max_chord_span": 0,
            "median_ioi_sec": 0.0,
        }
    midis = notes[:, 2].astype(np.int32)
    onsets = notes[:, 0].astype(np.float64)
    black_cnt = int(sum(1 for m in midis if (int(m) % 12) in BLACK_PITCH_CLASSES))

    # Group nearly simultaneous attacks into chords
    max_poly = 1
    max_span = 0
    chord_onsets: list[float] = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and (onsets[j] - onsets[i]) <= simultaneous_tol_sec:
            j += 1
        grp = midis[i:j]
        max_poly = max(max_poly, len(grp))
        if len(grp) > 1:
            max_span = max(max_span, int(np.max(grp) - np.min(grp)))
        chord_onsets.append(float(onsets[i]))
        i = j

    iois = np.diff(chord_onsets) if len(chord_onsets) > 1 else np.array([0.0])
    med_ioi = float(np.median(iois)) if len(iois) > 0 and not math.isnan(float(np.median(iois))) else 0.0
    return {
        "note_count": n,
        "black_count": black_cnt,
        "black_ratio": round(black_cnt / float(n), 4),
        "pitch_min": int(np.min(midis)),
        "pitch_max": int(np.max(midis)),
        "max_polyphony": int(max_poly),
        "max_chord_span": int(max_span),
        "median_ioi_sec": round(med_ioi, 4),
    }
