"""Lightweight trajectory recorder for Stage-2 JEPA dataset generation."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np


class TrajectoryRecorder:
    """Buffers `(obs, action, score_window, key_depths, active_pressed)` into compressed `.npz`."""

    def __init__(self, output_dir: Path | str = "data/trajectories") -> None:
        self.output_dir = Path(output_dir)
        self.is_recording = False
        self.meta: dict[str, Any] = {}
        self._obs: list[np.ndarray] = []
        self._actions: list[np.ndarray] = []
        self._rolls: list[np.ndarray] = []
        self._key_depths: list[np.ndarray] = []
        self._pressed: list[np.ndarray] = []
        self._times: list[float] = []

    def start(self, instrument_id: str, piece_id: str, bpm: float, mode: str) -> None:
        self.is_recording = True
        self.meta = {
            "instrument_id": instrument_id,
            "piece_id": piece_id,
            "bpm": bpm,
            "mode": mode,
            "started_at": time.strftime("%Y%m%d_%H%M%S"),
        }
        self._obs.clear()
        self._actions.clear()
        self._rolls.clear()
        self._key_depths.clear()
        self._pressed.clear()
        self._times.clear()

    def append(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        score_window: np.ndarray,
        key_depths: np.ndarray,
        active_pressed: np.ndarray,
        sim_time: float,
    ) -> None:
        if not self.is_recording:
            return
        self._obs.append(obs.astype(np.float32))
        self._actions.append(action.astype(np.float32))
        self._rolls.append(score_window.astype(np.float32))
        self._key_depths.append(key_depths.astype(np.float32))
        self._pressed.append(active_pressed.astype(np.float32))
        self._times.append(float(sim_time))

    @property
    def num_steps(self) -> int:
        return len(self._obs)

    def stop_and_save(self) -> dict[str, Any]:
        self.is_recording = False
        if not self._obs:
            return {"saved": False, "steps": 0, "path": None}

        self.output_dir.mkdir(parents=True, exist_ok=True)
        fname = f"{self.meta['instrument_id']}_{self.meta['piece_id']}_{self.meta['started_at']}.npz"
        path = self.output_dir / fname

        np.savez_compressed(
            path,
            obs=np.stack(self._obs, axis=0),
            actions=np.stack(self._actions, axis=0),
            score_windows=np.stack(self._rolls, axis=0),
            key_depths=np.stack(self._key_depths, axis=0),
            active_pressed=np.stack(self._pressed, axis=0),
            times=np.array(self._times, dtype=np.float32),
            bpm=np.array([self.meta["bpm"]], dtype=np.float32),
        )
        return {
            "saved": True,
            "steps": len(self._obs),
            "path": str(path),
            "filename": fname,
        }
