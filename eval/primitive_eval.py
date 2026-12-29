"""Read-only Stage B Generalization Evaluation Suite for keyboard motor primitives.

Measures Tier-2 controller generalization across 5 task-agnostic axes:
  - velocity_gradients    (pp-ff force/strike velocity MAE & Pearson correlation)
  - duration_articulation (staccato-legato hold completeness & offset accuracy)
  - chords_polyphony      (simultaneous chords & staggered-release independence)
  - leaps_transitions     (wide hand-position shifts & co-articulation smoothness)
  - mixed_random          (unseen arbitrary combinations under +/-15mm wrist jitter)
plus biomechanical health (min fingertip separation, overlap, crossing, wrist effort).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import yaml

from src.contracts import KeyStrokeCommand, NoteEvent
from src.data.primitives import load_primitives_config, sample_primitive_episode
from src.env import Piano88Bio22Env, load_env_config

DEFAULT_PRIMITIVE_EVAL_CONFIG_PATH = Path("configs/eval/primitives.yaml")


@dataclass(frozen=True)
class PrimitiveEvalConfig:
    env_config_path: str
    primitives_config_path: str
    categories: tuple[str, ...]
    episodes_per_category: int
    base_seed: int
    episode_duration_sec: float
    wrist_jitter_mm: float
    onset_tol_sec: float
    offset_tol_sec: float
    overlap_threshold_mm: float


def load_primitive_eval_config(path: str | Path = DEFAULT_PRIMITIVE_EVAL_CONFIG_PATH) -> PrimitiveEvalConfig:
    with Path(path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    e = raw["eval"]
    return PrimitiveEvalConfig(
        env_config_path=str(raw["env_config_path"]),
        primitives_config_path=str(raw["primitives_config_path"]),
        categories=tuple(str(c) for c in e["categories"]),
        episodes_per_category=int(e["episodes_per_category"]),
        base_seed=int(e["base_seed"]),
        episode_duration_sec=float(e["episode_duration_sec"]),
        wrist_jitter_mm=float(e["wrist_jitter_mm"]),
        onset_tol_sec=float(e["onset_tol_sec"]),
        offset_tol_sec=float(e["offset_tol_sec"]),
        overlap_threshold_mm=float(e["overlap_threshold_mm"]),
    )


def _score_episode(
    commands: list[KeyStrokeCommand],
    note_events: list[NoteEvent],
    pressed_history: np.ndarray,
    time_history: np.ndarray,
    tip_x_history: np.ndarray,
    act_history: np.ndarray,
    eval_cfg: PrimitiveEvalConfig,
) -> dict[str, float]:
    """Compute strict event-level timing, velocity, duration, and biomech metrics."""
    onsets = [ev for ev in note_events if ev.type == "note_on"]
    used_ev = [False] * len(onsets)

    matched = 0
    onset_errs_ms: list[float] = []
    vel_preds: list[float] = []
    vel_trues: list[float] = []
    offset_ok = 0
    hold_complete = 0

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

            # Check hold continuity and offset timing
            end_t = cmd.onset_sec + cmd.duration_sec
            hold_mask = (time_history >= ev.time + 0.02) & (time_history <= max(ev.time + 0.02, end_t - 0.02))
            if np.any(hold_mask):
                hold_frac = float(pressed_history[hold_mask, cmd.key_index].mean())
                if hold_frac >= 0.85:
                    hold_complete += 1
            else:
                hold_complete += 1

            # Find first note_off after onset for this key
            off_times = [e.time for e in note_events if e.type == "note_off" and e.key_index == cmd.key_index and e.time >= ev.time]
            if off_times and abs(off_times[0] - end_t) <= eval_cfg.offset_tol_sec:
                offset_ok += 1

    n_cmd = max(1, len(commands))
    n_pred = len(onsets)
    extra = n_pred - matched
    prec = matched / float(n_pred) if n_pred > 0 else 0.0
    rec = matched / float(n_cmd)
    onset_f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    note_offset_f1 = (2.0 * (offset_ok / float(max(1, n_pred))) * (offset_ok / float(n_cmd))) / max(
        1e-8, (offset_ok / float(max(1, n_pred))) + (offset_ok / float(n_cmd))
    ) if offset_ok > 0 else 0.0

    # Frame F1 against target active piano-roll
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

    # Biomechanics
    diffs_mm = np.diff(tip_x_history, axis=-1) * 1000.0  # (T, 4)
    min_sep = np.min(diffs_mm, axis=-1)
    overlap_rate = float(np.mean(min_sep < eval_cfg.overlap_threshold_mm))
    crossing_rate = float(np.mean(min_sep < 0.0))
    act_smooth = float(np.sqrt(np.mean(np.diff(act_history, axis=0) ** 2))) if len(act_history) > 1 else 0.0

    return {
        "frame_f1": frame_f1,
        "onset_f1_50ms": onset_f1,
        "note_offset_f1": note_offset_f1,
        "hold_complete_rate": hold_complete / float(n_cmd),
        "extra_onset_ratio": extra / float(n_cmd),
        "onset_abs_err_ms": float(np.mean(np.abs(onset_errs_ms))) if onset_errs_ms else 50.0,
        "vel_mae": vel_mae,
        "vel_corr": vel_corr,
        "min_tip_sep_mean_mm": float(np.mean(min_sep)),
        "min_tip_sep_p05_mm": float(np.percentile(min_sep, 5)),
        "overlap_rate": overlap_rate,
        "crossing_rate": crossing_rate,
        "act_delta_rms": act_smooth,
    }


def evaluate_controller(
    act_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    eval_cfg: PrimitiveEvalConfig,
) -> dict[str, Any]:
    """Evaluate any Tier-2 controller `act_fn(obs, goal_horizon) -> raw_act (22D)` across all primitive axes."""
    env_cfg = load_env_config(eval_cfg.env_config_path)
    prim_cfg = load_primitives_config(eval_cfg.primitives_config_path)
    env = Piano88Bio22Env(cfg=env_cfg)

    by_category: dict[str, dict[str, float]] = {}
    all_ep_metrics: list[dict[str, float]] = []

    for c_idx, cat in enumerate(eval_cfg.categories):
        cat_metrics: list[dict[str, float]] = []
        for ep_i in range(eval_cfg.episodes_per_category):
            seed = eval_cfg.base_seed + c_idx * 100 + ep_i
            rng = np.random.default_rng(seed)
            ep = sample_primitive_episode(
                env, prim_cfg, rng, category=cat, duration_sec=eval_cfg.episode_duration_sec
            )
            jitter_m = float(rng.uniform(-eval_cfg.wrist_jitter_mm, eval_cfg.wrist_jitter_mm)) / 1000.0
            obs = env.reset(initial_wrist_x=ep.initial_wrist_x + jitter_m)

            n_steps = int(round(ep.duration_sec * env.control_hz))
            pressed_hist = np.zeros((n_steps, env_cfg.keyboard.n_keys), dtype=np.float32)
            time_hist = np.zeros(n_steps, dtype=np.float32)
            tip_x_hist = np.zeros((n_steps, 5), dtype=np.float32)
            act_hist = np.zeros((n_steps, env.act_dim), dtype=np.float32)
            events: list[NoteEvent] = []

            for step in range(n_steps):
                goal = env.encode_goal_horizon(ep.commands)
                raw_act = np.clip(np.asarray(act_fn(obs, goal), dtype=np.float32), -1.0, 1.0)
                res = env.step_normalized(raw_act)
                obs = res.obs
                pressed_hist[step] = res.key_pressed
                time_hist[step] = res.time
                tip_x_hist[step] = res.tip_positions[:, 0]
                act_hist[step] = raw_act
                events.extend(res.note_events)

            m = _score_episode(ep.commands, events, pressed_hist, time_hist, tip_x_hist, act_hist, eval_cfg)
            cat_metrics.append(m)
            all_ep_metrics.append(m)

        by_category[cat] = {
            k: round(float(np.mean([x[k] for x in cat_metrics])), 4) for k in cat_metrics[0]
        }

    overall = {
        k: round(float(np.mean([x[k] for x in all_ep_metrics])), 4) for k in all_ep_metrics[0]
    }
    return {"overall": overall, "by_category": by_category}
