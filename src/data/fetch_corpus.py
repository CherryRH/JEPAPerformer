"""Download and index complete dual-hand piano corpora (Hanon, Beyer, Czerny, Sonatina, ASAP)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.data.score_parser import (
    DualHandScore,
    ParserConfig,
    export_dacapo_hanon_part1_to_midi,
    parse_score_file,
    summarize_hand_stats,
)

USER_AGENT = "JEPAPerformer/0.2"


def _http_get(url: str, timeout_sec: int = 25, retries: int = 3) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                return resp.read()
        except Exception as exc:
            last_err = exc
            time.sleep(0.5 * (attempt + 1))
    assert last_err is not None
    raise last_err


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _load_parser_config(raw: dict[str, Any]) -> ParserConfig:
    p = raw["parser"]
    return ParserConfig(
        default_bpm=float(p["default_bpm"]),
        min_bpm=float(p["min_bpm"]),
        max_bpm=float(p["max_bpm"]),
        default_velocity=float(p["default_velocity"]),
        min_note_duration_sec=float(p["min_note_duration_sec"]),
        max_note_duration_sec=float(p["max_note_duration_sec"]),
        same_pitch_release_gap_sec=float(p["same_pitch_release_gap_sec"]),
        midi_hand_split_pitch=int(p["midi_hand_split_pitch"]),
        midi_vel_divisor=float(p["midi_vel_divisor"]),
        midi_ticks_per_beat=int(p["midi_ticks_per_beat"]),
        dynamics_velocity_map={str(k): float(v) for k, v in p["dynamics_velocity_map"].items()},
    )


def _classify_opuslin_collection(score_id: str, default_collection: str) -> str:
    sid = score_id.lower()
    if "hanon" in sid:
        return "hanon"
    if "beyer" in sid:
        return "beyer_101"
    if "czerny_op599" in sid:
        return "czerny_599"
    if "czerny_op849" in sid:
        return "czerny_849"
    if "czerny_op299" in sid:
        return "czerny_299"
    if "beethoven" in sid or "kuhlau" in sid or "sonatina" in sid:
        return "sonatina"
    return default_collection


def _fetch_one_file(
    url: str,
    dest: Path,
    *,
    expected_sha256: str = "",
    timeout_sec: int = 25,
) -> tuple[Path, bool]:
    """Download file if missing (or checksum mismatch); return (dest, downloaded_now)."""
    if dest.exists() and dest.stat().st_size > 0:
        if not expected_sha256 or hashlib.sha256(dest.read_bytes()).hexdigest() == expected_sha256:
            return dest, False
    data = _http_get(url, timeout_sec=timeout_sec)
    if expected_sha256:
        actual = hashlib.sha256(data).hexdigest()
        if actual != expected_sha256:
            raise ValueError(f"SHA-256 mismatch for {dest.name}: expected {expected_sha256[:12]}, got {actual[:12]}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return dest, True


def fetch_and_index_corpus(config_path: str | Path) -> dict[str, Any]:
    with Path(config_path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    root = Path(raw["corpus_root"])
    raw_dir = root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    parser_cfg = _load_parser_config(raw)
    src = raw["sources"]
    n_workers = int(src["download_workers"])
    timeout_sec = int(src["request_timeout_sec"])
    sim_tol = float(raw["sampling"]["simultaneous_onset_tol_sec"])

    # Items to parse: (piece_id, collection, composer, title, local_path, license_str)
    score_jobs: list[tuple[str, str, str, str, Path, str]] = []
    seen_ids: set[str] = set()

    # 1. Hanon Part I (Nos. 1-20) from dacapo -> lossless 2-track MIDI + raw JSON preserved
    hp1 = src["hanon_part1_dacapo"]
    if hp1.get("enabled", True):
        json_dest = raw_dir / "hanon" / "dacapo_part1.json"
        _fetch_one_file(hp1["url"], json_dest, timeout_sec=timeout_sec)
        entries = json.loads(json_dest.read_text(encoding="utf-8"))
        for entry in entries:
            num = int(entry["number"])
            pid = f"hanon_no{num:02d}"
            midi_dest = raw_dir / "hanon" / f"{pid}.mid"
            if not midi_dest.exists():
                export_dacapo_hanon_part1_to_midi(
                    entry,
                    midi_dest,
                    bpm=float(hp1["default_bpm"]),
                    subdivision_beats=float(hp1["subdivision_beats"]),
                    closing_note_beats=float(hp1["closing_note_beats"]),
                    note_gate_ratio=float(hp1["note_gate_ratio"]),
                    default_velocity=float(hp1["default_velocity"]),
                    ticks_per_beat=parser_cfg.midi_ticks_per_beat,
                )
            seen_ids.add(pid)
            score_jobs.append(
                (pid, str(hp1["collection"]), "Hanon", f"Exercise No. {num} (Part I)", midi_dest, "Public Domain")
            )
        print(f"[fetch] Hanon Part I (dacapo): {len(entries)} pieces ready")

    # 2. Opuslin open CC BY 4.0 MusicXML collections (Hanon 21-60, Beyer 1-109, Czerny 599/849/299, Sonatinas)
    op_cfg = src["opuslin_collections"]
    if op_cfg.get("enabled", True):
        dl_tasks: list[tuple[str, str, str, str, str, Path, str, str]] = []
        for m_item in op_cfg["manifests"]:
            m_name = str(m_item["name"])
            def_col = str(m_item["default_collection"])
            m_url = f"{op_cfg['manifest_base_url']}/{m_name}.json"
            manifest = json.loads(_http_get(m_url, timeout_sec=timeout_sec).decode("utf-8"))
            for row in manifest.get("scores", []):
                pid = str(row["id"])
                if pid in seen_ids:
                    continue
                seen_ids.add(pid)
                col = _classify_opuslin_collection(pid, def_col)
                sha = str(row["sha256"])
                ext = Path(row["file"]).suffix.lower().lstrip(".")
                if ext not in ("mxl", "musicxml", "xml", "mid", "midi"):
                    continue
                f_url = f"{op_cfg['file_base_url']}/{sha}.{ext}"
                dest = raw_dir / col / f"{pid}.{ext}"
                dl_tasks.append(
                    (
                        pid,
                        col,
                        str(row.get("composer", "")),
                        str(row.get("nameEn", row.get("name", pid))),
                        f_url,
                        dest,
                        sha,
                        str(row.get("license", "CC BY 4.0")),
                    )
                )

        ok_cnt, err_cnt = 0, 0
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = {
                pool.submit(_fetch_one_file, t[4], t[5], expected_sha256=t[6], timeout_sec=timeout_sec): t
                for t in dl_tasks
            }
            for fut in as_completed(futs):
                t = futs[fut]
                try:
                    dest, _ = fut.result()
                    score_jobs.append((t[0], t[1], t[2], t[3], dest, t[7]))
                    ok_cnt += 1
                except Exception as exc:
                    err_cnt += 1
                    print(f"[fetch] WARN opuslin {t[0]} failed: {exc}")
        print(f"[fetch] Opuslin pedagogical MusicXML: {ok_cnt} ready, {err_cnt} failed")

    # 3. ASAP Classical Piano Dataset (complete dual-hand xml_score.musicxml)
    asap_cfg = src["asap_dataset"]
    if asap_cfg.get("enabled", True):
        meta_bytes = _http_get(asap_cfg["metadata_url"], timeout_sec=timeout_sec)
        reader = csv.DictReader(io.StringIO(meta_bytes.decode("utf-8")))
        unique_scores: dict[str, dict[str, str]] = {}
        for row in reader:
            xml_rel = (row.get("xml_score") or "").strip()
            if xml_rel and xml_rel not in unique_scores:
                unique_scores[xml_rel] = {
                    "composer": (row.get("composer") or "").strip(),
                    "title": (row.get("title") or "").strip(),
                    "folder": (row.get("folder") or "").strip(),
                }
        asap_items = list(unique_scores.items())[: int(asap_cfg["max_pieces"])]
        asap_tasks: list[tuple[str, str, str, str, str, Path, str]] = []
        for xml_rel, info in asap_items:
            pid = "asap_" + _slugify(info["folder"] or xml_rel)
            if pid in seen_ids:
                continue
            seen_ids.add(pid)
            f_url = f"{asap_cfg['raw_base_url']}/{xml_rel}"
            dest = raw_dir / "asap" / xml_rel
            asap_tasks.append(
                (pid, str(asap_cfg["collection"]), info["composer"], info["title"], f_url, dest, "CC BY-NC-SA 4.0")
            )

        ok_cnt, err_cnt = 0, 0
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = {
                pool.submit(_fetch_one_file, t[4], t[5], timeout_sec=timeout_sec): t
                for t in asap_tasks
            }
            for fut in as_completed(futs):
                t = futs[fut]
                try:
                    dest, _ = fut.result()
                    score_jobs.append((t[0], t[1], t[2], t[3], dest, t[6]))
                    ok_cnt += 1
                except Exception as exc:
                    err_cnt += 1
                    print(f"[fetch] WARN asap {t[0]} failed: {exc}")
        print(f"[fetch] ASAP classical MusicXML: {ok_cnt} ready, {err_cnt} failed")

    # 4. Parse all scores preserving COMPLETE RH + LH tracks
    score_jobs.sort(key=lambda x: (x[1], x[0]))
    parsed_scores: list[tuple[DualHandScore, str]] = []
    parse_errors = 0
    for pid, col, comp, title, fpath, lic in score_jobs:
        try:
            sc = parse_score_file(fpath, parser_cfg, piece_id=pid, collection=col, composer=comp, title=title)
            if len(sc.rh_notes) == 0 and len(sc.lh_notes) == 0:
                print(f"[parse] WARN empty score skipped: {pid}")
                continue
            parsed_scores.append((sc, lic))
        except Exception as exc:
            parse_errors += 1
            print(f"[parse] WARN {pid} failed: {exc}")

    # 5. Deterministic piece-level train / eval split per collection
    sp_cfg = raw["split"]
    pinned_eval = set(sp_cfg.get("pinned_eval_ids", []))
    rng = np.random.default_rng(int(sp_cfg["seed"]))
    by_col: dict[str, list[str]] = {}
    for sc, _ in parsed_scores:
        by_col.setdefault(sc.collection, []).append(sc.piece_id)

    eval_ids: set[str] = set()
    for col, pids in sorted(by_col.items()):
        pids_sorted = sorted(pids)
        target_eval = max(int(sp_cfg["min_eval_per_collection"]), int(round(len(pids_sorted) * float(sp_cfg["eval_fraction"]))))
        target_eval = min(target_eval, max(1, len(pids_sorted) // 3))
        col_eval = [p for p in pids_sorted if p in pinned_eval]
        remaining = [p for p in pids_sorted if p not in pinned_eval]
        need = max(0, target_eval - len(col_eval))
        if need > 0 and remaining:
            picked = rng.choice(remaining, size=min(need, len(remaining)), replace=False).tolist()
            col_eval.extend(picked)
        eval_ids.update(col_eval)

    # 6. Serialize unified lossless dual-hand index + NPZ cache
    npz_payload: dict[str, np.ndarray] = {}
    records: list[dict[str, Any]] = []
    col_summary: dict[str, dict[str, int]] = {}

    for sc, lic in parsed_scores:
        split_name = "eval" if sc.piece_id in eval_ids else "train"
        rh_stats = summarize_hand_stats(sc.rh_notes, simultaneous_tol_sec=sim_tol)
        lh_stats = summarize_hand_stats(sc.lh_notes, simultaneous_tol_sec=sim_tol)
        npz_payload[f"{sc.piece_id}__rh"] = sc.rh_notes
        npz_payload[f"{sc.piece_id}__lh"] = sc.lh_notes
        records.append(
            {
                "piece_id": sc.piece_id,
                "collection": sc.collection,
                "composer": sc.composer,
                "title": sc.title,
                "split": split_name,
                "license": lic,
                "total_duration_sec": round(float(sc.total_duration_sec), 4),
                "rh": rh_stats,
                "lh": lh_stats,
                "metadata": sc.metadata,
            }
        )
        cs = col_summary.setdefault(
            sc.collection,
            {"total": 0, "train": 0, "eval": 0, "rh_pure_white": 0, "rh_notes": 0, "lh_notes": 0},
        )
        cs["total"] += 1
        cs[split_name] += 1
        if rh_stats["note_count"] > 0 and rh_stats["black_count"] == 0:
            cs["rh_pure_white"] += 1
        cs["rh_notes"] += rh_stats["note_count"]
        cs["lh_notes"] += lh_stats["note_count"]

    index_path = root / raw["index_filename"]
    notes_path = root / raw["notes_filename"]
    np.savez_compressed(notes_path, **npz_payload)
    index_obj = {
        "total_pieces": len(records),
        "parse_errors": parse_errors,
        "collections": col_summary,
        "pieces": records,
    }
    index_path.write_text(json.dumps(index_obj, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n[corpus] Indexed {len(records)} dual-hand pieces -> {index_path} & {notes_path}")
    for col, cs in sorted(col_summary.items()):
        print(
            f"  {col:12s}: total={cs['total']:3d} (train={cs['train']:3d}, eval={cs['eval']:2d}) | "
            f"rh_pure_white={cs['rh_pure_white']:3d} | rh_notes={cs['rh_notes']:7d} | lh_notes={cs['lh_notes']:7d}"
        )
    return index_obj


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch and index dual-hand piano score corpus.")
    ap.add_argument("--config", type=str, default="configs/data/midi_corpus.yaml")
    args = ap.parse_args()
    fetch_and_index_corpus(args.config)


if __name__ == "__main__":
    main()
