"""Read-only Stage B Complete-Song Evaluation Suite on unseen pedagogical & classical repertoire.

Evaluates any Tier-2 controller on held-out complete pieces (strictly from the `eval` split)
measuring acoustic fidelity (Frame F1, Onset F1, Note+Off F1, Extra Ratio, Vel MAE/Corr),
biomechanics (tip separation, overlap, crossing, smoothness), and emergent 5-finger division
of labor (finger usage distribution, normalized Shannon entropy, active finger count).
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import yaml

from src.contracts import KeyStrokeCommand, NoteEvent
from src.controller.config import PolicyArchConfig
from src.controller.policy import GoalConditionedTokenController
from src.data.midi_corpus import DualHandCorpus, load_midi_corpus_config
from src.env import Piano88Bio22Env, load_env_config
from src.listening import ObsAcousticTracker
from src.world_model.config import load_world_model_config
from src.world_model.models import build_world_model

DEFAULT_SONG_EVAL_CONFIG_PATH = Path("configs/eval/songs.yaml")
FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")


@dataclass(frozen=True)
class SongSpec:
    piece_id: str
    group: str


@dataclass(frozen=True)
class SongEvalConfig:
    env_config_path: str
    corpus_config_path: str
    hand: str
    white_keys_only: bool
    max_duration_sec: float
    onset_tol_sec: float
    offset_tol_sec: float
    overlap_threshold_mm: float
    active_finger_share_thresh: float
    finger_assign_x_weight: float
    finger_assign_z_weight: float
    pieces: tuple[SongSpec, ...]


def load_song_eval_config(path: str | Path = DEFAULT_SONG_EVAL_CONFIG_PATH) -> SongEvalConfig:
    with Path(path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    e = raw["eval"]
    pieces = tuple(SongSpec(piece_id=str(item["id"]), group=str(item["group"])) for item in e["pieces"])
    return SongEvalConfig(
        env_config_path=str(raw["env_config_path"]),
        corpus_config_path=str(raw["corpus_config_path"]),
        hand=str(e["hand"]),
        white_keys_only=bool(e["white_keys_only"]),
        max_duration_sec=float(e["max_duration_sec"]),
        onset_tol_sec=float(e["onset_tol_sec"]),
        offset_tol_sec=float(e["offset_tol_sec"]),
        overlap_threshold_mm=float(e["overlap_threshold_mm"]),
        active_finger_share_thresh=float(e["active_finger_share_thresh"]),
        finger_assign_x_weight=float(e["finger_assign_x_weight"]),
        finger_assign_z_weight=float(e["finger_assign_z_weight"]),
        pieces=pieces,
    )


def _assign_striking_finger(
    key_x_pos: float,
    tip_positions: np.ndarray,
    x_weight: float,
    z_weight: float,
) -> int:
    """Identify which of the 5 fingers executed a key onset by nearest (x, low-z) fingertip."""
    dx = np.abs(tip_positions[:, 0] - key_x_pos)
    z_above = np.maximum(0.0, tip_positions[:, 2])
    score = x_weight * dx + z_weight * z_above
    return int(np.argmin(score))


def _score_song_episode(
    commands: list[KeyStrokeCommand],
    note_events: list[NoteEvent],
    onset_fingers: list[int],
    pressed_history: np.ndarray,
    time_history: np.ndarray,
    tip_x_history: np.ndarray,
    act_history: np.ndarray,
    key_is_black: np.ndarray,
    eval_cfg: SongEvalConfig,
) -> dict[str, Any]:
    onsets = [ev for ev in note_events if ev.type == "note_on"]
    used_ev = [False] * len(onsets)

    matched = 0
    onset_errs_ms: list[float] = []
    vel_preds: list[float] = []
    vel_trues: list[float] = []
    offset_ok = 0
    hold_complete = 0
    matched_fingers: list[int] = []

    for cmd in commands:
        best_idx = None
        best_dt = eval_cfg.onset_tol_sec + 1e-6
        for idx, ev in enumerate(onsets):
            if used_ev[idx] or ev.key_index != cmd.key_index:
                continue
            dt = abs(ev.time - cmd.onset_sec)
            if dt <= eval_cfg.onset_tol_sec and dt < best_dt:
                best_dt = dt
                best_idx = idx
        if best_idx is not None:
            used_ev[best_idx] = True
            ev = onsets[best_idx]
            matched += 1
            onset_errs_ms.append((ev.time - cmd.onset_sec) * 1000.0)
            vel_preds.append(float(ev.velocity))
            vel_trues.append(float(cmd.target_velocity))
            if best_idx < len(onset_fingers):
                matched_fingers.append(onset_fingers[best_idx])

            end_t = cmd.onset_sec + cmd.duration_sec
            hold_mask = (time_history >= ev.time + 0.02) & (time_history <= max(ev.time + 0.02, end_t - 0.02))
            if np.any(hold_mask):
                if float(pressed_history[hold_mask, cmd.key_index].mean()) >= 0.85:
                    hold_complete += 1
            else:
                hold_complete += 1

            off_times = [
                e.time for e in note_events if e.type == "note_off" and e.key_index == cmd.key_index and e.time >= ev.time
            ]
            if off_times and abs(off_times[0] - end_t) <= eval_cfg.offset_tol_sec:
                offset_ok += 1

    n_cmd = max(1, len(commands))
    n_pred = len(onsets)
    extra = n_pred - matched
    prec = matched / float(n_pred) if n_pred > 0 else 0.0
    rec = matched / float(n_cmd)
    onset_f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    note_offset_f1 = (
        (2.0 * (offset_ok / float(max(1, n_pred))) * (offset_ok / float(n_cmd)))
        / max(1e-8, (offset_ok / float(max(1, n_pred))) + (offset_ok / float(n_cmd)))
        if offset_ok > 0
        else 0.0
    )

    # Extra onset breakdown (black-key FP)
    black_fp = sum(1 for idx, ev in enumerate(onsets) if (not used_ev[idx]) and bool(key_is_black[ev.key_index]))

    target_roll = np.zeros_like(pressed_history)
    for cmd in commands:
        m = (time_history >= cmd.onset_sec) & (time_history <= cmd.onset_sec + cmd.duration_sec)
        target_roll[m, cmd.key_index] = 1.0
    tp = float(np.sum((pressed_history > 0.5) & (target_roll > 0.5)))
    fp = float(np.sum((pressed_history > 0.5) & (target_roll <= 0.5)))
    fn = float(np.sum((pressed_history <= 0.5) & (target_roll > 0.5)))
    frame_f1 = (2.0 * tp / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) > 0 else 0.0

    vel_mae = float(np.mean(np.abs(np.array(vel_preds) - np.array(vel_trues)))) if vel_preds else 1.0
    if len(vel_preds) >= 3 and np.std(vel_preds) > 1e-4 and np.std(vel_trues) > 1e-4:
        vel_corr = float(np.corrcoef(vel_preds, vel_trues)[0, 1])
    else:
        vel_corr = 0.0

    diffs_mm = np.diff(tip_x_history, axis=-1) * 1000.0
    min_sep = np.min(diffs_mm, axis=-1)
    overlap_rate = float(np.mean(min_sep < eval_cfg.overlap_threshold_mm))
    crossing_rate = float(np.mean(min_sep < 0.0))
    act_smooth = float(np.sqrt(np.mean(np.diff(act_history, axis=0) ** 2))) if len(act_history) > 1 else 0.0

    # Emergent 5-finger diversity on matched strikes (falls back to all strikes if none matched)
    finger_pool = matched_fingers if matched_fingers else onset_fingers
    counts = np.bincount(finger_pool, minlength=5).astype(np.float64)
    total_f = float(counts.sum())
    shares = (counts / total_f) if total_f > 0 else np.zeros(5, dtype=np.float64)
    nonzero = shares[shares > 0]
    entropy_norm = float(-np.sum(nonzero * np.log(nonzero)) / math.log(5.0)) if len(nonzero) > 0 else 0.0
    active_fingers = int(np.sum(shares >= eval_cfg.active_finger_share_thresh))
    max_finger_share = float(np.max(shares)) if total_f > 0 else 1.0

    return {
        "n_notes": int(len(commands)),
        "matched_notes": int(matched),
        "matched_recall": float(rec),
        "frame_f1": frame_f1,
        "onset_f1_50ms": onset_f1,
        "note_offset_f1": note_offset_f1,
        "hold_complete_rate": hold_complete / float(n_cmd),
        "extra_onset_ratio": extra / float(n_cmd),
        "black_fp_count": int(black_fp),
        "onset_abs_err_ms": float(np.mean(np.abs(onset_errs_ms))) if onset_errs_ms else 50.0,
        "vel_mae": vel_mae,
        "vel_corr": vel_corr,
        "min_tip_sep_mean_mm": float(np.mean(min_sep)),
        "min_tip_sep_p05_mm": float(np.percentile(min_sep, 5)),
        "overlap_rate": overlap_rate,
        "crossing_rate": crossing_rate,
        "act_delta_rms": act_smooth,
        "finger_entropy_norm": entropy_norm,
        "active_fingers": float(active_fingers),
        "max_finger_share": max_finger_share,
        "finger_shares": [round(float(x), 4) for x in shares],
    }


def evaluate_controller_on_songs(
    act_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    eval_cfg: SongEvalConfig,
    *,
    on_episode_reset: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Evaluate a Tier-2 controller across all held-out eval songs."""
    env_cfg = load_env_config(eval_cfg.env_config_path)
    corpus_cfg = load_midi_corpus_config(eval_cfg.corpus_config_path)
    corpus = DualHandCorpus(corpus_cfg)
    env = Piano88Bio22Env(cfg=env_cfg)

    by_piece: dict[str, dict[str, Any]] = {}
    by_group_lists: dict[str, list[dict[str, Any]]] = {}
    all_metrics: list[dict[str, Any]] = []
    agg_finger_shares = np.zeros(5, dtype=np.float64)

    for spec in eval_cfg.pieces:
        meta = corpus.pieces_by_id[spec.piece_id]
        if meta["split"] != "eval":
            raise ValueError(f"Piece {spec.piece_id!r} is in split={meta['split']!r}, expected 'eval'!")
        ep = corpus.build_song_episode(
            env,
            spec.piece_id,
            hand=eval_cfg.hand,
            max_duration_sec=eval_cfg.max_duration_sec,
            white_keys_only=eval_cfg.white_keys_only,
        )
        obs = env.reset(initial_wrist_x=ep.initial_wrist_x)
        if on_episode_reset is not None:
            on_episode_reset()

        n_steps = int(round(ep.duration_sec * env.control_hz))
        pressed_hist = np.zeros((n_steps, env_cfg.keyboard.n_keys), dtype=np.float32)
        time_hist = np.zeros(n_steps, dtype=np.float32)
        tip_x_hist = np.zeros((n_steps, 5), dtype=np.float32)
        act_hist = np.zeros((n_steps, env.act_dim), dtype=np.float32)
        events: list[NoteEvent] = []
        onset_fingers: list[int] = []

        for step in range(n_steps):
            goal = env.encode_goal_horizon(ep.commands)
            raw_act = np.clip(np.asarray(act_fn(obs, goal), dtype=np.float32), -1.0, 1.0)
            res = env.step_normalized(raw_act)
            obs = res.obs
            pressed_hist[step] = res.key_pressed
            time_hist[step] = res.time
            tip_x_hist[step] = res.tip_positions[:, 0]
            act_hist[step] = raw_act
            for ev in res.note_events:
                events.append(ev)
                if ev.type == "note_on":
                    f_idx = _assign_striking_finger(
                        float(env.key_x[ev.key_index]),
                        res.tip_positions,
                        eval_cfg.finger_assign_x_weight,
                        eval_cfg.finger_assign_z_weight,
                    )
                    onset_fingers.append(f_idx)

        m = _score_song_episode(
            ep.commands,
            events,
            onset_fingers,
            pressed_hist,
            time_hist,
            tip_x_hist,
            act_hist,
            env.key_is_black,
            eval_cfg,
        )
        by_piece[spec.piece_id] = m
        by_group_lists.setdefault(spec.group, []).append(m)
        all_metrics.append(m)
        agg_finger_shares += np.array(m["finger_shares"], dtype=np.float64)

    scalar_keys = [k for k in all_metrics[0] if k != "finger_shares"]

    def _agg(items: list[dict[str, Any]]) -> dict[str, Any]:
        out = {k: round(float(np.mean([x[k] for x in items])), 4) for k in scalar_keys}
        sh = np.mean([x["finger_shares"] for x in items], axis=0)
        out["finger_shares"] = {FINGER_NAMES[i]: round(float(sh[i]), 4) for i in range(5)}
        return out

    by_group = {g: _agg(lst) for g, lst in by_group_lists.items()}
    overall = _agg(all_metrics)
    return {"overall": overall, "by_group": by_group, "by_piece": by_piece}


def evaluate_checkpoint_on_songs(
    checkpoint_path: str | Path,
    eval_cfg: SongEvalConfig,
) -> dict[str, Any]:
    """Load any Stage B controller checkpoint and evaluate it on the read-only complete-song suite."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    env_cfg = load_env_config(eval_cfg.env_config_path)
    wm_cfg = load_world_model_config(ckpt["wm_config_path"])
    pol_cfg = PolicyArchConfig(**ckpt["policy_cfg"])

    env = Piano88Bio22Env(cfg=env_cfg)
    wm = build_world_model(wm_cfg.model, env.obs_layout, env.act_dim, env_cfg.keyboard.local_key_window)
    wm.load_state_dict(ckpt["wm_state_dict"])
    wm.eval()

    policy = GoalConditionedTokenController(pol_cfg, wm_cfg.model.d_token)
    policy.load_state_dict(ckpt["policy_state_dict"])
    policy.eval()

    obs_mean = ckpt["obs_mean"].astype(np.float32)
    obs_std = ckpt["obs_std"].astype(np.float32)
    x_scale = env_cfg.goal_horizon.key_rel_x_scale_m
    tracker = ObsAcousticTracker(env_cfg, env.obs_layout)
    state: dict[str, Any] = {"hidden": None}

    def _reset() -> None:
        state["hidden"] = policy.init_hidden(1, torch.device("cpu"))
        tracker.reset()

    @torch.no_grad()
    def _act_fn(obs: np.ndarray, goal: np.ndarray) -> np.ndarray:
        if state["hidden"] is None:
            state["hidden"] = policy.init_hidden(1, torch.device("cpu"))
        heard_np = tracker.step_and_encode(obs)
        o_t = torch.from_numpy(((obs - obs_mean) / obs_std).astype(np.float32)).unsqueeze(0)
        g_t = torch.from_numpy(goal.astype(np.float32)).unsqueeze(0)
        h_t = torch.from_numpy(heard_np).unsqueeze(0) if policy.use_heard_sound else None
        z = wm.encode(o_t)
        tip_x_n = (
            torch.from_numpy((obs[env.obs_layout.tip_x_rel] / x_scale).astype(np.float32)).unsqueeze(0)
            if policy.use_pairwise_geom
            else None
        )
        act_t, state["hidden"] = policy.forward_with_state(z, g_t, state["hidden"], tip_x_norm=tip_x_n, heard_sound=h_t)
        return act_t.squeeze(0).numpy()

    return evaluate_controller_on_songs(_act_fn, eval_cfg, on_episode_reset=_reset)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate a Stage B controller on held-out complete songs.")
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--eval-config", type=str, default=str(DEFAULT_SONG_EVAL_CONFIG_PATH))
    ap.add_argument("--json-out", type=str, default="")
    args = ap.parse_args()

    eval_cfg = load_song_eval_config(args.eval_config)
    res = evaluate_checkpoint_on_songs(args.checkpoint, eval_cfg)
    ov = res["overall"]
    print(f"=== Song Eval ({args.checkpoint}) ===")
    print(
        f"Overall: FrameF1={ov['frame_f1']:.4f} | OnsetF1={ov['onset_f1_50ms']:.4f} | "
        f"Note+Off={ov['note_offset_f1']:.4f} | Recall={ov['matched_recall']:.4f} | "
        f"Extra={ov['extra_onset_ratio']:.3f} | VelMAE={ov['vel_mae']:.3f} | "
        f"Cross={ov['crossing_rate']*100:.2f}% | ActRMS={ov['act_delta_rms']:.3f}"
    )
    print(
        f"Fingers: Entropy={ov['finger_entropy_norm']:.3f} | Active(>=5%)={ov['active_fingers']:.2f}/5 | "
        f"MaxShare={ov['max_finger_share']:.3f} | Dist={ov['finger_shares']}"
    )
    for grp, gm in res["by_group"].items():
        print(
            f"  [{grp:16s}] FrameF1={gm['frame_f1']:.4f} OnsetF1={gm['onset_f1_50ms']:.4f} "
            f"Extra={gm['extra_onset_ratio']:.3f} Ent={gm['finger_entropy_norm']:.3f} "
            f"Active={gm['active_fingers']:.2f} Cross={gm['crossing_rate']*100:.1f}%"
        )
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
