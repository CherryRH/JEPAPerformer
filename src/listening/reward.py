"""Three-principle Listening-First physical reward computed from real MuJoCo acoustic events."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.contracts.types import KeyStrokeCommand, StepResult
from src.listening.config import ListeningRewardConfig


@dataclass(frozen=True)
class ListeningRewardBreakdown:
    """Decomposed scalar reward for logging, training, and workbench visualization."""

    total: float
    r_sound: float
    r_onset: float
    r_sustain: float
    r_extra: float
    r_reach: float
    r_bio: float


def compute_reach_potential(
    wrist_x: float,
    commands: list[KeyStrokeCommand],
    t_sec: float,
    key_x: np.ndarray,
    lookahead_sec: float,
    cfg: ListeningRewardConfig,
) -> float:
    """Out-of-span potential Phi(s) <= 0; identically 0.0 whenever target lies inside natural hand span."""
    active_xs: list[float] = []
    upcoming_xs: list[float] = []
    for cmd in commands:
        if cmd.onset_sec <= t_sec <= cmd.onset_sec + cmd.duration_sec:
            active_xs.append(float(key_x[cmd.key_index]))
        elif t_sec < cmd.onset_sec <= t_sec + lookahead_sec:
            upcoming_xs.append(float(key_x[cmd.key_index]))

    if active_xs:
        target_x = float(np.mean(active_xs))
    elif upcoming_xs:
        target_x = float(upcoming_xs[0])
    else:
        return 0.0

    excess = max(0.0, abs(target_x - float(wrist_x)) - cfg.reach_half_span_m)
    return float(-excess / max(cfg.reach_scale_m, 1e-6))


def compute_listening_reward(
    commands: list[KeyStrokeCommand],
    matched_cmds: set[int],
    step_result: StepResult,
    prev_wrist_x: float,
    prev_time_sec: float,
    key_x: np.ndarray,
    lookahead_sec: float,
    raw_act: np.ndarray,
    prev_raw_act: np.ndarray,
    rest_act_norm: np.ndarray,
    cfg: ListeningRewardConfig,
) -> ListeningRewardBreakdown:
    """Compute exact real-physics listening reward from acoustic events, reach potential, and macro smoothness.

    Mutates `matched_cmds` in-place to record newly matched target commands so duplicate retriggers
    never earn a second onset reward and are automatically penalized as unwanted extra sounds.
    """
    t_now = float(step_result.time)
    n_keys = len(step_result.key_pressed)

    # 1a. Acoustic onset & loudness match vs unified unwanted sound penalty
    r_onset = 0.0
    r_extra = 0.0
    for ev in step_result.note_events:
        if ev.type != "note_on":
            continue
        hit_idx = None
        best_dt = cfg.onset_tol_sec + 1.0
        for idx, cmd in enumerate(commands):
            if idx in matched_cmds or cmd.key_index != ev.key_index:
                continue
            dt = abs(ev.time - cmd.onset_sec)
            if dt <= cfg.onset_tol_sec and dt < best_dt:
                best_dt = dt
                hit_idx = idx
        if hit_idx is not None:
            matched_cmds.add(hit_idx)
            vel_err = abs(float(ev.velocity) - float(commands[hit_idx].target_velocity))
            r_onset += cfg.w_onset * max(0.0, 1.0 - cfg.w_vel_err * vel_err)
        else:
            r_extra -= cfg.w_extra_onset

    # 1b. Full 88-key sustain & release envelope match (+ optional pre-contact silence margin)
    target_mask = np.zeros(n_keys, dtype=bool)
    lead_mask = np.zeros(n_keys, dtype=bool)
    for cmd in commands:
        if cmd.onset_sec <= t_now <= cmd.onset_sec + cmd.duration_sec:
            target_mask[cmd.key_index] = True
        elif cmd.onset_sec - cfg.precontact_lead_sec <= t_now < cmd.onset_sec:
            lead_mask[cmd.key_index] = True

    ringing_mask = step_result.key_pressed > 0.5
    n_target = int(np.sum(target_mask))
    sustain_hit = float(np.sum(ringing_mask & target_mask)) / float(n_target) if n_target > 0 else 0.0
    sustain_wrong = float(np.sum(ringing_mask & (~target_mask)))
    r_sustain = cfg.w_sustain_hit * sustain_hit - cfg.w_sustain_wrong * sustain_wrong
    if cfg.w_precontact_wrong > 0.0:
        quiet_mask = (~target_mask) & (~lead_mask)
        precontact_pen = float(np.sum(np.square(step_result.key_depths[quiet_mask])))
        r_sustain -= cfg.w_precontact_wrong * precontact_pen

    r_sound = r_onset + r_sustain + r_extra

    # 2. Policy-invariant potential-based macro-reach shaping (0 inside natural hand span)
    phi_prev = compute_reach_potential(prev_wrist_x, commands, prev_time_sec, key_x, lookahead_sec, cfg)
    phi_next = compute_reach_potential(
        float(step_result.wrist_qpos[0]), commands, t_now, key_x, lookahead_sec, cfg
    )
    r_reach = cfg.w_reach * (cfg.reach_gamma * phi_next - phi_prev)

    # 3. Minimal macro biomechanical smoothness + rest-hover effort (+ optional restrained anti-crossing)
    smooth_pen = float(np.mean((raw_act - prev_raw_act) ** 2))
    effort_pen = float(np.mean((raw_act - rest_act_norm) ** 2))
    cross_pen = 0.0
    if cfg.w_crossing > 0.0:
        sep = np.diff(step_result.tip_positions[:, 0])
        cross_pen = float(np.mean(np.maximum(0.0, cfg.min_tip_sep_m - sep) ** 2)) * 1000.0
    r_bio = -(cfg.w_smooth * smooth_pen + cfg.w_rest_effort * effort_pen + cfg.w_crossing * cross_pen)

    total = r_sound + r_reach + r_bio
    return ListeningRewardBreakdown(
        total=float(total),
        r_sound=float(r_sound),
        r_onset=float(r_onset),
        r_sustain=float(r_sustain),
        r_extra=float(r_extra),
        r_reach=float(r_reach),
        r_bio=float(r_bio),
    )
