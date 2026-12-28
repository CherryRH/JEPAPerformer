"""FastAPI + WebSocket backend for the 88-Key Hanon JEPA Performer Web Workbench."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from jepa_performer.core.recorder import TrajectoryRecorder
from jepa_performer.instruments.piano_88key.hanon import PerformanceTracker88, build_full_repertoire
from jepa_performer.instruments.piano_88key.scene_builder import WHITE_PITCH
from jepa_performer.instruments.registry import create_instrument, list_instruments


PROJECT_ROOT = Path(__file__).resolve().parents[2]
WEB_DIST_DIR = PROJECT_ROOT / "web" / "dist"
TRAJECTORY_DIR = PROJECT_ROOT / "data" / "trajectories"

CHECKPOINT_PATH = PROJECT_ROOT / "checkpoints" / "piano_88key_jepa_rl.pt"
HISTORY_PATH = PROJECT_ROOT / "checkpoints" / "training_history_88key.json"
EVAL_REPORT_PATH = PROJECT_ROOT / "checkpoints" / "eval_report_88key.json"

REPERTOIRE = build_full_repertoire(n_bars_asc=6)

app = FastAPI(title="JEPA Performer Workbench (88-Key Hanon)", version="0.4.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "version": "0.4.0", "instrument": "piano_88key"}


@app.get("/api/instruments")
def api_instruments() -> dict[str, Any]:
    return {"instruments": list_instruments()}


@app.get("/api/repertoire")
def api_repertoire() -> dict[str, Any]:
    return {"pieces": [piece.to_dict() for piece in REPERTOIRE.values()]}


@app.get("/api/jepa/status")
def api_jepa_status() -> dict[str, Any]:
    status: dict[str, Any] = {
        "instrument_id": "piano_88key",
        "checkpoint_exists": CHECKPOINT_PATH.exists(),
        "checkpoint_path": str(CHECKPOINT_PATH.name),
        "history": None,
        "eval_report": None,
    }
    if HISTORY_PATH.exists():
        try:
            status["history"] = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    if EVAL_REPORT_PATH.exists():
        try:
            status["eval_report"] = json.loads(EVAL_REPORT_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return status


@app.get("/api/trajectories")
def api_trajectories() -> dict[str, Any]:
    if not TRAJECTORY_DIR.exists():
        return {"trajectories": []}
    items = []
    for p in sorted(TRAJECTORY_DIR.glob("*.npz"), key=lambda x: x.stat().st_mtime, reverse=True):
        stat = p.stat()
        try:
            with np.load(p) as data:
                steps = int(data["obs"].shape[0])
                obs_dim = int(data["obs"].shape[1])
                act_dim = int(data["actions"].shape[1])
        except Exception:
            steps, obs_dim, act_dim = 0, 0, 0
        items.append(
            {
                "filename": p.name,
                "size_kb": round(stat.st_size / 1024.0, 1),
                "steps": steps,
                "obs_dim": obs_dim,
                "act_dim": act_dim,
            }
        )
    return {"trajectories": items}


class SimSession:
    """Real-time 88-key MuJoCo + JEPA-RL simulation session bound to one WebSocket client."""

    def __init__(self, instrument_id: str = "piano_88key") -> None:
        self.instrument_id = instrument_id
        self.env: Any = create_instrument(instrument_id)
        self.jepa_policy: Any = None
        self.jepa_error: str | None = None
        self._try_load_jepa_policy()

        self.piece_id = "hanon_01"
        self.piece = REPERTOIRE[self.piece_id]
        self.bpm = self.piece.default_bpm
        self.mode = "jepa" if self.jepa_policy is not None else "idle"
        self.running = False
        self.loop_piece = True
        self.tracker = PerformanceTracker88(piece=self.piece, bpm=self.bpm)
        self.recorder = TrajectoryRecorder(TRAJECTORY_DIR)
        self.last_obs = np.zeros(self.env.spec.obs_dim, dtype=np.float32)
        self.reset()

    def _try_load_jepa_policy(self) -> None:
        if not CHECKPOINT_PATH.exists():
            self.jepa_policy = None
            return
        try:
            from jepa_performer.jepa.eval_88 import JEPARL88InferencePolicy

            policy = JEPARL88InferencePolicy(CHECKPOINT_PATH, device="cpu")
            if policy.cfg.obs_dim != self.env.spec.obs_dim or policy.cfg.act_dim != self.env.spec.act_dim:
                self.jepa_policy = None
                self.jepa_error = f"Checkpoint dims ({policy.cfg.obs_dim}D/{policy.cfg.act_dim}D) do not match env ({self.env.spec.obs_dim}D/{self.env.spec.act_dim}D)"
                return
            self.jepa_policy = policy
            self.jepa_error = None
        except Exception as exc:
            self.jepa_policy = None
            self.jepa_error = str(exc)

    def reset(self) -> None:
        if self.piece.notes:
            fb = self.piece.notes[0].start_beat
            fn = [n for n in self.piece.notes if abs(n.start_beat - fb) < 1e-4]
            init_wx = float(np.mean([n.x for n in fn])) if len(fn) >= 2 else float(fn[0].x + 2.0 * WHITE_PITCH)
        else:
            init_wx = None
        self.last_obs = self.env.reset(initial_wrist_x=init_wx)
        self.tracker.reset(self.piece, self.bpm)

    def select_piece(self, piece_id: str) -> None:
        if piece_id not in REPERTOIRE:
            return
        self.piece_id = piece_id
        self.piece = REPERTOIRE[piece_id]
        self.bpm = self.piece.default_bpm
        self.reset()

    def set_bpm(self, bpm: float) -> None:
        self.bpm = float(np.clip(bpm, 55.0, 165.0))
        self.tracker.bpm = self.bpm

    def set_mode(self, mode: str) -> None:
        if mode not in {"jepa", "idle"}:
            return
        if mode == "jepa" and self.jepa_policy is None:
            self._try_load_jepa_policy()
            if self.jepa_policy is None:
                return
        self.mode = mode
        self.reset()

    def get_init_payload(self) -> dict[str, Any]:
        return {
            "type": "init",
            "spec": self.env.spec.to_dict(),
            "scene": self.env.get_scene_descriptor(),
            "instruments": list_instruments(),
            "repertoire": [p.to_dict() for p in REPERTOIRE.values()],
            "piece": self.piece.to_dict(self.bpm),
            "frame": self.build_frame_payload([]),
        }

    def step_once(self) -> dict[str, Any]:
        sim_t = float(self.env.data.time)
        wx = float(self.env.get_wrist_qpos()[0])
        tips = self.env.get_tip_positions()
        score_feat = self.piece.get_egocentric_score_features(sim_t, self.bpm, wx, tips[:, 0])

        if self.mode == "jepa" and self.jepa_policy is not None:
            action = self.jepa_policy.act(self.last_obs, score_feat, wx, self.env.get_rest_action())
        else:
            action = self.env.get_rest_action()

        result = self.env.step(action)
        self.last_obs = result.obs

        if self.mode == "jepa":
            self.tracker.update(
                result.time,
                result.active_pressed,
                result.note_events,
                wrist_x=wx,
                finger_forces=result.finger_forces,
            )

        if self.recorder.is_recording:
            self.recorder.append(
                obs=result.obs,
                action=action,
                score_window=score_feat,
                key_depths=result.key_depths,
                active_pressed=result.active_pressed,
                sim_time=result.time,
            )

        events = [ev.to_dict() for ev in result.note_events]
        if self.mode == "jepa" and result.time >= self.piece.duration_seconds(self.bpm):
            if self.loop_piece:
                self.reset()
                events.append({"type": "all_notes_off"})
            else:
                self.running = False

        return self.build_frame_payload(events)

    def build_frame_payload(self, note_events: list[dict[str, Any]]) -> dict[str, Any]:
        frame = self.env.get_frame_state()
        sim_t = float(self.env.data.time)
        target_active, _ = self.piece.sample_target_state(sim_t, bpm=self.bpm)

        frame.update(
            {
                "type": "frame",
                "instrument_id": self.instrument_id,
                "running": self.running,
                "mode": self.mode,
                "piece_id": self.piece_id,
                "bpm": self.bpm,
                "loop": self.loop_piece,
                "beat": round(sim_t * (self.bpm / 60.0), 3),
                "duration_sec": round(self.piece.duration_seconds(self.bpm), 3),
                "target_active": [bool(x > 0.5) for x in target_active],
                "note_events": note_events,
                "metrics": self.tracker.summary(),
                "recording": self.recorder.is_recording,
                "recorded_steps": self.recorder.num_steps,
                "jepa_loaded": self.jepa_policy is not None,
                "jepa_latency_ms": round(float(self.jepa_policy.last_latency_ms), 2) if self.jepa_policy is not None else 0.0,
            }
        )
        return frame


@app.websocket("/ws/sim")
async def ws_sim(websocket: WebSocket) -> None:
    await websocket.accept()
    session = SimSession()
    await websocket.send_text(json.dumps(session.get_init_payload()))

    stop_event = asyncio.Event()

    async def sim_loop() -> None:
        dt = 1.0 / session.env.spec.control_hz
        next_tick = time.perf_counter()
        while not stop_event.is_set():
            if session.running:
                payload = session.step_once()
                await websocket.send_text(json.dumps(payload))
                next_tick += dt
                sleep_dur = next_tick - time.perf_counter()
                if sleep_dur > 0:
                    await asyncio.sleep(sleep_dur)
                else:
                    next_tick = time.perf_counter()
                    await asyncio.sleep(0.001)
            else:
                next_tick = time.perf_counter()
                await asyncio.sleep(0.03)

    loop_task = asyncio.create_task(sim_loop())

    try:
        while True:
            raw = await websocket.receive_text()
            msg = json.loads(raw)
            cmd = msg.get("cmd")

            if cmd == "play":
                session.running = True
                await websocket.send_text(json.dumps(session.build_frame_payload([])))
            elif cmd == "pause":
                session.running = False
                await websocket.send_text(json.dumps(session.build_frame_payload([{"type": "all_notes_off"}])))
            elif cmd == "reset":
                session.reset()
                await websocket.send_text(json.dumps(session.build_frame_payload([{"type": "all_notes_off"}])))
            elif cmd == "select_piece":
                session.select_piece(str(msg.get("piece_id", "hanon_01")))
                await websocket.send_text(
                    json.dumps(
                        {
                            "type": "piece_changed",
                            "piece": session.piece.to_dict(session.bpm),
                            "frame": session.build_frame_payload([{"type": "all_notes_off"}]),
                        }
                    )
                )
            elif cmd == "set_bpm":
                session.set_bpm(float(msg.get("bpm", 92.0)))
                await websocket.send_text(
                    json.dumps(
                        {
                            "type": "piece_changed",
                            "piece": session.piece.to_dict(session.bpm),
                            "frame": session.build_frame_payload([]),
                        }
                    )
                )
            elif cmd == "set_loop":
                session.loop_piece = bool(msg.get("loop", True))
            elif cmd == "set_mode":
                session.set_mode(str(msg.get("mode", "jepa")))
                await websocket.send_text(json.dumps(session.build_frame_payload([{"type": "all_notes_off"}])))
            elif cmd == "record_start":
                session.recorder.start(
                    instrument_id=session.instrument_id,
                    piece_id=session.piece_id,
                    bpm=session.bpm,
                    mode=session.mode,
                )
                await websocket.send_text(json.dumps(session.build_frame_payload([])))
            elif cmd == "record_stop":
                saved = session.recorder.stop_and_save()
                await websocket.send_text(
                    json.dumps(
                        {
                            "type": "recording_saved",
                            "result": saved,
                            "frame": session.build_frame_payload([]),
                        }
                    )
                )
    except WebSocketDisconnect:
        pass
    finally:
        stop_event.set()
        loop_task.cancel()
        try:
            await loop_task
        except asyncio.CancelledError:
            pass


if WEB_DIST_DIR.exists():
    assets_dir = WEB_DIST_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(str(WEB_DIST_DIR / "index.html"))
