"""Evaluate 88-Key Piano policies (INTACT-Zero or JEPA-RL) with strict mir_eval-style metrics
and multi-trial random initial wrist perturbation (mean +/- std).

Metrics reported per piece and aggregated across splits:
  - frame_f1 / precision / recall
  - onset_f1_50ms / onset_precision_50ms / onset_recall_50ms (+/- 50 ms strict 1-to-1 matching)
  - mean_onset_err_50ms_ms / onset_bias_50ms_ms
  - mean_offset_err_ms / offset_bias_ms / offset_acc_50ms / offset_acc_tol / note_offset_f1
  - uninterrupted_hold_rate / hold_complete_rate / hit_dur_coverage
  - D2 extra-onset taxonomy: retrigger, timing_late_early, neighbor, release_tail, other
  - retrigger_rate / neighbor_fp_rate
  - mean_vel_err / vel_bias
  - fingers_used / wrist_mm_per_note
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from jepa_performer.instruments.piano_88key.env import Piano88KeyEnv
from jepa_performer.instruments.piano_88key.hands import decode_policy_action_22
from jepa_performer.instruments.piano_88key.hanon import PerformanceTracker88, Piece88, build_full_repertoire
from jepa_performer.instruments.piano_88key.scene_builder import WHITE_PITCH
from jepa_performer.jepa.intact_zero_88 import INTACTZero88Config, PianoINTACTZero88
from jepa_performer.jepa.train_rl_88 import JEPARL88Config, JEPARLPianoPolicy, decode_policy_action

DEFAULT_EVAL_IDS = [
    "hanon_01", "hanon_02", "hanon_05", "hanon_08",
    "hanon_16", "hanon_17", "hanon_18", "hanon_19", "hanon_20",
    "hanon_16_fsharp", "hanon_18_eb", "zs_triads_c", "zs_chords_d", "zs_melody_chords",
]

AGG_KEYS = [
    "frame_f1", "precision", "recall",
    "matched_onsets", "extra_onsets", "mean_onset_err_ms",
    "onset_precision_50ms", "onset_recall_50ms", "onset_f1_50ms",
    "onset_matched_50ms", "onset_extra_50ms",
    "mean_onset_err_50ms_ms", "onset_bias_50ms_ms",
    "mean_offset_err_ms", "offset_bias_ms", "offset_acc_50ms", "offset_acc_tol", "note_offset_f1",
    "mean_dur_coverage", "hit_dur_coverage", "uninterrupted_hold_rate", "hold_complete_rate",
    "retrigger_count", "retrigger_rate", "neighbor_fp_count", "neighbor_fp_rate",
    "timing_miss_count", "release_tail_count", "other_fp_count",
    "mean_vel_err", "vel_bias", "wrist_mm_per_note",
]

STD_KEYS = [
    "frame_f1", "onset_f1_50ms", "note_offset_f1",
    "hit_dur_coverage", "hold_complete_rate",
    "retrigger_rate", "neighbor_fp_rate", "mean_vel_err",
]


class JEPARL88InferencePolicy:
    """Fast CPU inference wrapper supporting 22-DoF & 16-DoF INTACT-Zero and JEPA-RL checkpoints."""

    def __init__(self, ckpt_path: Path | str = "checkpoints/piano_88key_jepa_rl.pt", device: str = "cpu") -> None:
        self.path = Path(ckpt_path)
        self.device = torch.device(device)
        ckpt = torch.load(self.path, map_location=self.device, weights_only=False)
        self.arch = str(ckpt.get("arch", "piano_jepa_88_rl"))
        self.hand_type = str(ckpt.get("hand_type", "bio22" if ckpt["cfg"].get("act_dim", 16) == 22 else "legacy16"))
        if self.arch in {"piano_intact_zero_88", "piano_intact_zero_88_token", "piano_intact_zero_88_token_v2"}:
            self.cfg: Any = INTACTZero88Config(**ckpt["cfg"])
            self.model: Any = PianoINTACTZero88(self.cfg).to(self.device)
        else:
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
        if self.arch in {"piano_intact_zero_88", "piano_intact_zero_88_token", "piano_intact_zero_88_token_v2"}:
            raw_act_t, _ = self.model.act_search_free(obs_t, sf_t)
        else:
            raw_act_t, _, _, _ = self.model.get_action_and_value(obs_t, sf_t, deterministic=True)
        raw_np = raw_act_t.squeeze(0).cpu().numpy()
        if self.cfg.act_dim == 22:
            ctrl = decode_policy_action_22(raw_np, cur_wrist_x, rest_action)
        else:
            ctrl = decode_policy_action(raw_np, cur_wrist_x, rest_action)
        self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
        return ctrl


def _anchor_wrist_x(piece: Piece88) -> float:
    first_beat = piece.notes[0].start_beat
    first_notes = [n for n in piece.notes if abs(n.start_beat - first_beat) < 1e-4]
    return (
        float(np.mean([n.x for n in first_notes]))
        if len(first_notes) >= 2
        else float(first_notes[0].x + 2.0 * WHITE_PITCH)
    )


def _eval_single_trial(
    env: Piano88KeyEnv,
    policy: JEPARL88InferencePolicy,
    rest: np.ndarray,
    piece: Piece88,
    wrist_offset_m: float = 0.0,
) -> tuple[dict[str, Any], list[float]]:
    init_wx = _anchor_wrist_x(piece) + wrist_offset_m
    obs = env.reset(initial_wrist_x=init_wx)
    tracker = PerformanceTracker88(piece=piece, bpm=piece.default_bpm)
    tracker.reset()
    latencies: list[float] = []

    total_steps = int(piece.duration_seconds(piece.default_bpm) * 50.0) + 10
    for _ in range(total_steps):
        wx = float(env.get_wrist_qpos()[0])
        tips = env.get_tip_positions()
        sf = piece.get_egocentric_score_features(float(env.data.time), piece.default_bpm, wx, tips[:, 0])
        action = policy.act(obs, sf, wx, rest)
        latencies.append(policy.last_latency_ms)
        res = env.step(action)
        tracker.update(
            res.time, res.active_pressed, res.note_events,
            wrist_x=wx, finger_forces=res.finger_forces, compute_summary=False,
        )
        obs = res.obs

    return tracker.summary(), latencies


def _aggregate_trials(trial_summaries: list[dict[str, Any]], trial_offsets_mm: list[float]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "total_notes": trial_summaries[0]["total_notes"],
        "n_trials": len(trial_summaries),
        "trial_offsets_mm": [round(float(x), 2) for x in trial_offsets_mm],
    }
    for k in AGG_KEYS:
        vals = [float(t[k]) for t in trial_summaries]
        out[k] = round(float(np.mean(vals)), 4)
    for k in STD_KEYS:
        vals = [float(t[k]) for t in trial_summaries]
        out[f"{k}_std"] = round(float(np.std(vals)), 4)

    # Aggregate breakdown counts (mean across trials)
    bd_keys = ("retrigger", "timing_late_early", "neighbor", "release_tail", "other")
    out["extra_onset_breakdown"] = {
        bk: round(float(np.mean([t["extra_onset_breakdown"][bk] for t in trial_summaries])), 2)
        for bk in bd_keys
    }
    # Union of fingers used across trials
    all_f = sorted({int(f) for t in trial_summaries for f in t["fingers_used"]})
    out["fingers_used"] = all_f
    return out


def _summarize_subset(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    keys = [
        "frame_f1", "onset_f1_50ms", "note_offset_f1",
        "mean_onset_err_50ms_ms", "onset_bias_50ms_ms",
        "hit_dur_coverage", "uninterrupted_hold_rate", "hold_complete_rate",
        "retrigger_rate", "neighbor_fp_rate", "mean_vel_err", "wrist_mm_per_note",
    ]
    sub = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in keys}
    for sk in ("frame_f1", "onset_f1_50ms", "note_offset_f1", "hold_complete_rate"):
        std_key = f"{sk}_std"
        if std_key in rows[0]:
            sub[std_key] = round(float(np.mean([r[std_key] for r in rows])), 4)
    bd_keys = ("retrigger", "timing_late_early", "neighbor", "release_tail", "other")
    bd_tot = {bk: round(float(np.sum([r["extra_onset_breakdown"][bk] for r in rows])), 2) for bk in bd_keys}
    sub["extra_onset_breakdown_total"] = bd_tot
    return sub


def evaluate_88(
    ckpt_path: Path | str = "checkpoints/piano_88key_jepa_rl.pt",
    save_report: Path | str = "checkpoints/eval_report_88key.json",
    n_trials: int = 5,
    wrist_jitter_mm: float = 15.0,
    seed: int = 42,
    eval_ids: list[str] | None = None,
) -> dict[str, Any]:
    policy = JEPARL88InferencePolicy(ckpt_path, device="cpu")
    env = Piano88KeyEnv(control_hz=50.0, hand_type=policy.hand_type)
    rest = env.get_rest_action()
    rep = build_full_repertoire(n_bars_asc=4)  # 4-bar asc + 4-bar desc Hanon + 5 P2 Zero-Shot pieces

    ids = eval_ids or list(DEFAULT_EVAL_IDS)
    rng = np.random.default_rng(seed)

    results: list[dict[str, Any]] = []
    nominal_results: list[dict[str, Any]] = []
    latencies: list[float] = []

    print(
        f"Evaluating {ckpt_path} ({policy.arch}, hand={policy.hand_type}, "
        f"params={policy.n_params/1e6:.2f}M) | trials={n_trials} | jitter=+/-{wrist_jitter_mm:.1f}mm | seed={seed}"
    )

    for pid in ids:
        piece = rep[pid]
        # 1) Dedicated nominal pass (0.0 mm offset) for apples-to-apples comparison with historical single-run logs
        nom_m, nom_lat = _eval_single_trial(env, policy, rest, piece, wrist_offset_m=0.0)
        latencies.extend(nom_lat)
        nominal_results.append({"piece_id": pid, "title": piece.title, "split": piece.split, **nom_m})

        # 2) Seeded multi-trial random initial wrist perturbation
        if n_trials <= 1 or wrist_jitter_mm <= 0.0:
            agg = _aggregate_trials([nom_m], [0.0])
        else:
            offsets_mm = [float(x) for x in rng.uniform(-wrist_jitter_mm, wrist_jitter_mm, size=n_trials)]
            trial_ms = []
            for off_mm in offsets_mm:
                tm, tlat = _eval_single_trial(env, policy, rest, piece, wrist_offset_m=off_mm / 1000.0)
                latencies.extend(tlat)
                trial_ms.append(tm)
            agg = _aggregate_trials(trial_ms, offsets_mm)

        row = {
            "piece_id": pid,
            "title": piece.title,
            "split": piece.split,
            "nominal_frame_f1": nom_m["frame_f1"],
            "nominal_onset_f1_50ms": nom_m["onset_f1_50ms"],
            **agg,
        }
        results.append(row)
        print(
            f"[{piece.split:12s}] {pid:16s} | F1={row['frame_f1']:.3f}±{row['frame_f1_std']:.3f} (nom {nom_m['frame_f1']:.3f}) | "
            f"On50={row['onset_f1_50ms']:.3f}±{row['onset_f1_50ms_std']:.3f} | "
            f"OffF1={row['note_offset_f1']:.3f} | Hold={row['hold_complete_rate']*100:4.1f}% | "
            f"ret={row['retrigger_rate']*100:4.1f}% nbr={row['neighbor_fp_rate']*100:4.1f}% | "
            f"velE={row['mean_vel_err']:.2f} | bias={row['onset_bias_50ms_ms']:+5.1f}ms | w={row['wrist_mm_per_note']:4.1f}mm"
        )

    zs_hanon_rows = [r for r in results if r["split"] == "zero-shot"]
    zs_p2_rows = [r for r in results if r["split"] == "zero-shot-p2"]
    train_rows = [r for r in results if r["split"] == "train"]

    overall_sum = _summarize_subset(results)
    zs_hanon_sum = _summarize_subset(zs_hanon_rows)
    zs_p2_sum = _summarize_subset(zs_p2_rows)
    train_sum = _summarize_subset(train_rows)

    nom_mean_f1 = float(np.mean([r["frame_f1"] for r in nominal_results]))
    nom_zs_hanon = float(np.mean([r["frame_f1"] for r in nominal_results if r["split"] == "zero-shot"]))
    nom_zs_p2 = float(np.mean([r["frame_f1"] for r in nominal_results if r["split"] == "zero-shot-p2"]))
    mean_lat = float(np.mean(latencies))

    # Print aggregate D2 extra-onset taxonomy
    bd = overall_sum["extra_onset_breakdown_total"]
    tot_ex = sum(bd.values()) or 1.0
    print(
        f"\nSummary (jittered mean±std across {n_trials} trials, +/-{wrist_jitter_mm:.1f}mm):\n"
        f"  All 14 pieces   : FrameF1={overall_sum['frame_f1']:.4f}±{overall_sum.get('frame_f1_std',0):.4f} "
        f"(nom {nom_mean_f1:.4f}) | OnsetF1@50ms={overall_sum['onset_f1_50ms']:.4f} | "
        f"NoteOffF1={overall_sum['note_offset_f1']:.4f} | Hold={overall_sum['hold_complete_rate']*100:.1f}% | "
        f"VelErr={overall_sum['mean_vel_err']:.3f}\n"
        f"  ZS Hanon 16-20  : FrameF1={zs_hanon_sum.get('frame_f1',0):.4f}±{zs_hanon_sum.get('frame_f1_std',0):.4f} "
        f"(nom {nom_zs_hanon:.4f}) | OnsetF1@50ms={zs_hanon_sum.get('onset_f1_50ms',0):.4f} | "
        f"Hold={zs_hanon_sum.get('hold_complete_rate',0)*100:.1f}%\n"
        f"  ZS P2 Black/Chd : FrameF1={zs_p2_sum.get('frame_f1',0):.4f}±{zs_p2_sum.get('frame_f1_std',0):.4f} "
        f"(nom {nom_zs_p2:.4f}) | OnsetF1@50ms={zs_p2_sum.get('onset_f1_50ms',0):.4f} | "
        f"Hold={zs_p2_sum.get('hold_complete_rate',0)*100:.1f}%\n"
        f"  D2 Extra Onsets : retrigger={bd['retrigger']:.1f} ({bd['retrigger']/tot_ex*100:.1f}%), "
        f"timing={bd['timing_late_early']:.1f} ({bd['timing_late_early']/tot_ex*100:.1f}%), "
        f"neighbor={bd['neighbor']:.1f} ({bd['neighbor']/tot_ex*100:.1f}%), "
        f"tail={bd['release_tail']:.1f} ({bd['release_tail']/tot_ex*100:.1f}%), "
        f"other={bd['other']:.1f} ({bd['other']/tot_ex*100:.1f}%)\n"
        f"  CPU latency     : {mean_lat:.2f} ms"
    )

    report = {
        "arch": policy.arch,
        "hand_type": policy.hand_type,
        "checkpoint": str(ckpt_path),
        "n_params": policy.n_params,
        "eval_config": {
            "n_trials": n_trials,
            "wrist_jitter_mm": wrist_jitter_mm,
            "seed": seed,
            "onset_tol_ms": 50.0,
            "offset_tol_rule": "max(50ms, 20% duration)",
        },
        "mean_latency_ms": round(mean_lat, 3),
        # Backward-compatible top-level keys (using jittered mean for honest reporting + nominal explicitly recorded)
        "mean_f1": overall_sum["frame_f1"],
        "mean_f1_std": overall_sum.get("frame_f1_std", 0.0),
        "zero_shot_f1": zs_hanon_sum.get("frame_f1", 0.0),
        "zero_shot_f1_std": zs_hanon_sum.get("frame_f1_std", 0.0),
        "zero_shot_p2_f1": zs_p2_sum.get("frame_f1", 0.0),
        "zero_shot_p2_f1_std": zs_p2_sum.get("frame_f1_std", 0.0),
        "nominal_summary": {
            "mean_f1": round(nom_mean_f1, 4),
            "zero_shot_f1": round(nom_zs_hanon, 4),
            "zero_shot_p2_f1": round(nom_zs_p2, 4),
        },
        "subsets": {
            "all": overall_sum,
            "train_hanon": train_sum,
            "zero_shot_hanon": zs_hanon_sum,
            "zero_shot_p2": zs_p2_sum,
        },
        "pieces": results,
    }
    Path(save_report).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="checkpoints/piano_88key_jepa_rl.pt")
    parser.add_argument("--out", type=str, default="checkpoints/eval_report_88key.json")
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--wrist-jitter-mm", type=float, default=15.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    evaluate_88(
        ckpt_path=args.ckpt,
        save_report=args.out,
        n_trials=args.trials,
        wrist_jitter_mm=args.wrist_jitter_mm,
        seed=args.seed,
    )
