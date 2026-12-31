"""Online observation-driven acoustic event tracker reconstructing HeardSound tokens from Markov obs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.contracts.types import HEARD_FEATURE_DIM, HeardSoundConfig, ObsLayout
from src.env.config import EnvConfig


@dataclass
class _TrackedSlotSound:
    rel_x_m: float
    is_black: bool
    onset_sec: float
    velocity: float
    release_sec: float | None = None


class ObsAcousticTracker:
    """Reconstructs symmetric (max_events, 7) HeardSound tokens online from (obs, dt) alone.

    Enables Listening-First controllers to operate through read-only evaluation interfaces
    that pass only `(obs, goal_horizon)` without requiring raw NoteEvent side-channels.
    """

    def __init__(self, env_cfg: EnvConfig, layout: ObsLayout) -> None:
        self.env_cfg = env_cfg
        self.layout = layout
        self.hs_cfg: HeardSoundConfig = env_cfg.heard_sound
        self.dt = 1.0 / env_cfg.simulation.control_hz
        self.n_local = env_cfg.keyboard.local_key_window
        self.prev_pressed = np.zeros(self.n_local, dtype=bool)
        self.records: list[_TrackedSlotSound] = []
        self.time_sec: float = 0.0

    def reset(self) -> None:
        self.prev_pressed[:] = False
        self.records.clear()
        self.time_sec = 0.0

    def _calibrate_vel_from_norm_key_vel(self, norm_kv: float) -> float:
        ev = self.env_cfg.events
        raw_vel = max(0.0, float(norm_kv)) * self.env_cfg.obs_norm.key_vel_scale_rad_s
        span = max(ev.strike_vel_max_rad_s - ev.strike_vel_min_rad_s, 1e-6)
        frac = (raw_vel - ev.strike_vel_min_rad_s) / span
        norm = ev.norm_vel_min + (ev.norm_vel_max - ev.norm_vel_min) * frac
        return float(np.clip(norm, ev.norm_vel_min, ev.norm_vel_max))

    def step_and_encode(self, obs: np.ndarray) -> np.ndarray:
        """Advance acoustic state from current 166D obs and return (max_events, 7) HeardSound tensor."""
        pressed = obs[self.layout.local_pressed] > 0.5
        # obs[local_key_x_rel] is already normalized by key_rel_x_scale_m -> convert back to physical meters
        rel_xs = obs[self.layout.local_key_x_rel] * self.env_cfg.goal_horizon.key_rel_x_scale_m
        is_blks = obs[self.layout.local_key_is_black] > 0.5
        norm_kvs = obs[self.layout.local_key_vels]

        tol_x = 0.45 * self.env_cfg.keyboard.white_pitch_m
        # Detect note_on and note_off transitions across local 15-key window
        for s in range(self.n_local):
            rx = float(rel_xs[s])
            blk = bool(is_blks[s])
            if pressed[s] and not self.prev_pressed[s]:
                # Close any existing open record near this relative position
                for rec in self.records:
                    if rec.release_sec is None and abs(rec.rel_x_m - rx) < tol_x and rec.is_black == blk:
                        rec.release_sec = self.time_sec
                vel = self._calibrate_vel_from_norm_key_vel(float(norm_kvs[s]))
                self.records.append(
                    _TrackedSlotSound(
                        rel_x_m=rx,
                        is_black=blk,
                        onset_sec=self.time_sec,
                        velocity=vel,
                        release_sec=None,
                    )
                )
            elif (not pressed[s]) and self.prev_pressed[s]:
                for rec in reversed(self.records):
                    if rec.release_sec is None and abs(rec.rel_x_m - rx) < tol_x and rec.is_black == blk:
                        rec.release_sec = self.time_sec
                        break

        # Keep open records synced with currently pressed keys if wrist shifted slightly
        active_xs = [(float(rel_xs[s]), bool(is_blks[s])) for s in range(self.n_local) if pressed[s]]
        for rec in self.records:
            if rec.release_sec is None:
                best_match = None
                best_dx = tol_x * 1.6
                for ax, ablk in active_xs:
                    if ablk == rec.is_black and abs(ax - rec.rel_x_m) < best_dx:
                        best_dx = abs(ax - rec.rel_x_m)
                        best_match = ax
                if best_match is not None:
                    rec.rel_x_m = best_match
                else:
                    rec.release_sec = self.time_sec

        self.prev_pressed[:] = pressed
        echo_sec = self.hs_cfg.echo_decay_sec
        self.records = [
            rec for rec in self.records if rec.release_sec is None or (self.time_sec - rec.release_sec) < echo_sec
        ]

        out = np.zeros((self.hs_cfg.max_events, HEARD_FEATURE_DIM), dtype=np.float32)
        audible: list[tuple[int, float, float, _TrackedSlotSound]] = []
        for rec in self.records:
            if rec.release_sec is None:
                audible.append((0, -rec.onset_sec, 1.0, rec))
            else:
                dt_rel = self.time_sec - rec.release_sec
                if 0.0 <= dt_rel < echo_sec and echo_sec > 0.0:
                    audible.append((1, -rec.release_sec, float(1.0 - dt_rel / echo_sec), rec))

        audible.sort(key=lambda item: (item[0], item[1], item[3].rel_x_m))
        for idx, (_, _, sustain, rec) in enumerate(audible[: self.hs_cfg.max_events]):
            since_on = max(0.0, self.time_sec - rec.onset_sec)
            out[idx, 0] = float(rec.rel_x_m / self.hs_cfg.key_rel_x_scale_m)
            out[idx, 1] = self.hs_cfg.black_key_rel_y_norm if rec.is_black else self.hs_cfg.white_key_rel_y_norm
            out[idx, 2] = 1.0 if rec.is_black else 0.0
            out[idx, 3] = float(np.clip(rec.velocity, 0.0, 1.0))
            out[idx, 4] = float(np.clip(since_on / self.hs_cfg.max_since_onset_sec, 0.0, 1.0))
            out[idx, 5] = float(np.clip(sustain, 0.0, 1.0))
            out[idx, 6] = 1.0

        self.time_sec += self.dt
        return out
