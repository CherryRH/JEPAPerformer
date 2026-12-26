"""Evaluate the emergent Zero-Expert 88-Key JEPA-RL policy on Hanon No. 1-20 (incl. Zero-Shot 16-20)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from jepa_performer.instruments.piano_88key.env import Piano88KeyEnv
from jepa_performer.instruments.piano_88key.hanon import PerformanceTracker88, build_hanon_repertoire
from jepa_performer.jepa.train_rl_88 import JEPARL88Config, JEPARLPianoPolicy, decode_policy_action


class JEPARL88InferencePolicy:
    """Fast CPU inference wrapper for the emergent 88-key JEPA-RL policy."""

    def __init__(self, ckpt_path: Path | str = "checkpoints/piano_88key_jepa_rl.pt", device: str = "cpu") -> None:
        self.path = Path(ckpt_path)
        self.device = torch.device(device)
        ckpt = torch.load(self.path, map_location=self.device, weights_only=False)
        self.cfg = JEPARL88Config(**ckpt["cfg"])
        self.model = JEPARLPianoPolicy(self.cfg).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

        self.obs_mean = ckpt["obs_mean"].astype(np.float32)
        self.obs_std = ckpt["obs_std"].astype(np.float32)
        self.n_params = int(ckpt.get("n_params", self.model.count_parameters()))
        self.last_latency_ms = 0.0

    @torch.no_grad()
    def act(
        self,
        obs: np.ndarray,
        score_feat: np.ndarray,
        cur_wrist_x: float,
        rest_action: np.ndarray,
    ) -> np.ndarray:
        t0 = time.perf_counter()
        obs_norm = (obs.astype(np.float32) - self.obs_mean) / self.obs_std
        obs_t = torch.from_numpy(obs_norm).unsqueeze(0).to(self.device)
        sf_t = torch.from_numpy(score_feat.astype(np.float32)).unsqueeze(0).to(self.device)
        raw_act_t, _, _, _ = self.model.get_action_and_value(obs_t, sf_t, deterministic=True)
        ctrl = decode_policy_action(raw_act_t.squeeze(0).cpu().numpy(), cur_wrist_x, rest_action)
        self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
        return ctrl


def evaluate_88(
    ckpt_path: Path | str = "checkpoints/piano_88key_jepa_rl.pt",
    save_report: Path | str = "checkpoints/eval_report_88key.json",
) -> dict[str, Any]:
    env = Piano88KeyEnv(control_hz=50.0)
    rest = env.get_rest_action()
    policy = JEPARL88InferencePolicy(ckpt_path, device="cpu")
    rep = build_hanon_repertoire(n_bars_asc=4)  # 4-bar ascending + 4-bar descending = 65 notes per exercise

    # Evaluate representative train exercises + all 5 Zero-Shot held-out exercises (No. 16-20)
    eval_ids = ["hanon_01", "hanon_02", "hanon_05", "hanon_08", "hanon_16", "hanon_17", "hanon_18", "hanon_19", "hanon_20"]
    results = []
    latencies = []

    for pid in eval_ids:
        piece = rep[pid]
        init_wx = piece.notes[0].x + 0.02
        obs = env.reset(initial_wrist_x=init_wx)
        tracker = PerformanceTracker88(piece=piece, bpm=piece.default_bpm)
        tracker.reset()

        total_steps = int(piece.duration_seconds(piece.default_bpm) * 50.0) + 10
        for _ in range(total_steps):
            wx = float(env.get_wrist_qpos()[0])
            tips = env.get_tip_positions()
            sf = piece.get_egocentric_score_features(float(env.data.time), piece.default_bpm, wx, tips[:, 0])
            action = policy.act(obs, sf, wx, rest)
            latencies.append(policy.last_latency_ms)
            res = env.step(action)
            tracker.update(res.time, res.active_pressed, res.note_events, wrist_x=wx, finger_forces=res.finger_forces)
            obs = res.obs

        m = tracker.summary()
        row = {"piece_id": pid, "title": piece.title, "split": piece.split, **m}
        results.append(row)
        print(
            f"[{piece.split:9s}] {pid} | F1={m['frame_f1']:.4f} | "
            f"notes={m['matched_onsets']:2d}/{m['total_notes']:2d} | extra={m['extra_onsets']:2d} | "
            f"fingers={m['fingers_used']} | wrist={m['wrist_mm_per_note']:5.1f} mm/note"
        )

    mean_f1 = float(np.mean([r["frame_f1"] for r in results]))
    zs_f1 = float(np.mean([r["frame_f1"] for r in results if r["split"] == "zero-shot"]))
    mean_lat = float(np.mean(latencies))
    report = {
        "arch": "piano_jepa_88_rl",
        "checkpoint": str(ckpt_path),
        "n_params": policy.n_params,
        "mean_latency_ms": round(mean_lat, 3),
        "mean_f1": round(mean_f1, 4),
        "zero_shot_f1": round(zs_f1, 4),
        "pieces": results,
    }
    Path(save_report).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n88-Key Emergent Summary: mean F1 = {mean_f1:.4f} | Zero-Shot Hanon 16-20 F1 = {zs_f1:.4f} | CPU latency = {mean_lat:.2f} ms")
    return report


if __name__ == "__main__":
    evaluate_88()
