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


PRIVILEGED_CRITIC_DIM = 16

_STATE_PENDING = 0
_STATE_HOLDING = 1
_STATE_COMPLETED = 2
_STATE_RELEASED = 3
_STATE_MISSED = 4
_STATE_OVERHANG = 5


class HoldNoteJudge:
    """Rhythm-game continuous Hold-Note state-machine judge for real-physics piano RL.

    Every KeyStrokeCommand follows a strict one-way lifecycle:
      PENDING -> HOLDING -> COMPLETED (clean tail release inside ±tail_tol)
                         -> RELEASED  (early release; earns proportional hold credit, then consumed)
                         -> OVERHANG  (held past end + tail_tol; pays per-step overhang penalty)
      PENDING -> MISSED   (passes onset + head_tol unplayed; pays explicit -w_miss)

    Once a note leaves PENDING (whether HOLDING, RELEASED, COMPLETED, or MISSED), any subsequent
    note_on on that key does not match it and is penalized strictly as an unwanted extra strike.
    """

    def __init__(
        self,
        commands: list[KeyStrokeCommand],
        cfg: ListeningRewardConfig,
        key_x: np.ndarray,
        lookahead_sec: float,
    ) -> None:
        self.commands = commands
        self.cfg = cfg
        self.key_x = key_x
        self.lookahead_sec = float(lookahead_sec)
        n = len(commands)
        self.states = np.full(n, _STATE_PENDING, dtype=np.int32)
        self.hold_credit_given = np.zeros(n, dtype=np.float32)
        self.onset_times = np.array([c.onset_sec for c in commands], dtype=np.float64)
        self.durations = np.array([max(c.duration_sec, 1e-3) for c in commands], dtype=np.float64)
        self.end_times = self.onset_times + self.durations
        self.tail_tols = np.minimum(cfg.tail_tol_sec, cfg.tail_max_dur_frac * self.durations)
        self.miss_deadlines = np.minimum(
            self.onset_times + max(cfg.head_tol_sec, cfg.late_tol_sec),
            np.maximum(self.onset_times + cfg.head_tol_sec, self.end_times),
        )
        self.was_late_hit = np.zeros(n, dtype=bool)

        self.combo: int = 0
        self.max_combo: int = 0
        self.n_head_hits: int = 0
        self.n_completed: int = 0
        self.n_early_released: int = 0
        self.n_missed: int = 0
        self.n_extra_onsets: int = 0
        self.full_combo_awarded: bool = False

    def _break_combo(self) -> None:
        self.combo = 0

    def _advance_combo(self) -> float:
        self.combo += 1
        if self.combo > self.max_combo:
            self.max_combo = self.combo
        bonus = 0.0
        if self.cfg.w_combo_step > 0.0 and self.cfg.combo_cap > 0:
            bonus += self.cfg.w_combo_step * min(self.combo, self.cfg.combo_cap) / float(self.cfg.combo_cap)
        if (
            self.cfg.w_phrase_bonus > 0.0
            and self.cfg.phrase_combo_len > 0
            and (self.combo % self.cfg.phrase_combo_len == 0)
        ):
            bonus += self.cfg.w_phrase_bonus
        return bonus

    def step(
        self,
        step_result: StepResult,
        prev_wrist_x: float,
        prev_time_sec: float,
        raw_act: np.ndarray,
        prev_raw_act: np.ndarray,
        rest_act_norm: np.ndarray,
        is_final_step: bool = False,
    ) -> ListeningRewardBreakdown:
        cfg = self.cfg
        t_now = float(step_result.time)
        dt = max(1e-4, t_now - float(prev_time_sec))
        n_keys = len(step_result.key_pressed)

        r_onset = 0.0
        r_sustain = 0.0
        r_extra = 0.0

        # 1-2. Process note events in exact chronological order (tie-break note_off before note_on
        # so rapid same-key repetitions settle tail first, while same-step bounces settle cleanly)
        ordered_events = sorted(
            step_result.note_events,
            key=lambda e: (e.time, 0 if e.type == "note_off" else 1),
        )
        for ev in ordered_events:
            if ev.type == "note_off":
                for idx, cmd in enumerate(self.commands):
                    if cmd.key_index != ev.key_index:
                        continue
                    st = int(self.states[idx])
                    if st == _STATE_HOLDING:
                        t_end = float(self.end_times[idx])
                        t_tol = float(self.tail_tols[idx])
                        err = abs(ev.time - t_end)
                        if err <= t_tol:
                            rem_frac = max(0.0, 1.0 - float(self.hold_credit_given[idx]))
                            r_sustain += cfg.w_hold * rem_frac
                            self.hold_credit_given[idx] = 1.0
                            tail_acc = 1.0 - err / max(t_tol, 1e-6)
                            tail_score = cfg.tail_min_score + (1.0 - cfg.tail_min_score) * tail_acc
                            r_sustain += cfg.w_tail * tail_score
                            self.states[idx] = _STATE_COMPLETED
                            self.n_completed += 1
                            if not self.was_late_hit[idx]:
                                r_sustain += self._advance_combo()
                        else:
                            self.states[idx] = _STATE_RELEASED
                            self.n_early_released += 1
                        break
                    if st == _STATE_OVERHANG:
                        self.states[idx] = _STATE_RELEASED
                        break
            elif ev.type == "note_on":
                hit_idx = None
                best_dt = max(cfg.head_tol_sec, cfg.late_tol_sec) + 1.0
                is_late = False
                for idx, cmd in enumerate(self.commands):
                    if self.states[idx] != _STATE_PENDING or cmd.key_index != ev.key_index:
                        continue
                    signed_dt = ev.time - cmd.onset_sec
                    if -cfg.head_tol_sec <= signed_dt <= cfg.head_tol_sec:
                        if abs(signed_dt) < best_dt or is_late:
                            best_dt = abs(signed_dt)
                            hit_idx = idx
                            is_late = False
                    elif cfg.head_tol_sec < signed_dt <= (float(self.miss_deadlines[idx]) - cmd.onset_sec):
                        if hit_idx is None or (is_late and signed_dt < best_dt):
                            best_dt = signed_dt
                            hit_idx = idx
                            is_late = True
                if hit_idx is not None:
                    vel_err = abs(float(ev.velocity) - float(self.commands[hit_idx].target_velocity))
                    vel_score = max(0.0, 1.0 - cfg.w_vel_err * vel_err)
                    if not is_late:
                        head_acc = 1.0 - best_dt / max(cfg.head_tol_sec, 1e-6)
                        head_score = cfg.head_min_score + (1.0 - cfg.head_min_score) * head_acc
                        r_onset += cfg.w_head * head_score * vel_score
                        self.n_head_hits += 1
                    else:
                        # Late catch: modest positive credit, enters HOLDING (no -16 late-hit cliff!)
                        r_onset += cfg.w_head * cfg.late_head_score * vel_score
                        self.was_late_hit[hit_idx] = True
                        self._break_combo()
                    self.states[hit_idx] = _STATE_HOLDING
                else:
                    r_extra -= cfg.w_extra_onset
                    self.n_extra_onsets += 1
                    self._break_combo()

        # 3. Advance state machine clocks (misses, dense proportional hold credit, overhang)
        ringing_mask = step_result.key_pressed > 0.5
        allowed_ring_mask = np.zeros(n_keys, dtype=bool)
        lead_mask = np.zeros(n_keys, dtype=bool)

        for idx, cmd in enumerate(self.commands):
            st = int(self.states[idx])
            ki = cmd.key_index
            if st == _STATE_PENDING:
                if t_now > float(self.miss_deadlines[idx]):
                    self.states[idx] = _STATE_MISSED
                    self.n_missed += 1
                    r_onset -= cfg.w_miss
                    self._break_combo()
                elif t_now >= self.onset_times[idx] - max(cfg.head_tol_sec, cfg.precontact_lead_sec):
                    lead_mask[ki] = True
            elif st == _STATE_HOLDING:
                t_end = float(self.end_times[idx])
                t_tol = float(self.tail_tols[idx])
                if t_now <= t_end + t_tol:
                    allowed_ring_mask[ki] = True
                    if ringing_mask[ki] and t_now <= t_end + dt:
                        if cfg.w_hold_step > 0.0:
                            r_sustain += cfg.w_hold_step
                        frac_step = min(dt / float(self.durations[idx]), max(0.0, 1.0 - float(self.hold_credit_given[idx])))
                        if frac_step > 0.0:
                            r_sustain += cfg.w_hold * frac_step
                            self.hold_credit_given[idx] += frac_step
                else:
                    # Held past end_sec + tail_tol_sec -> transitions to OVERHANG
                    self.states[idx] = _STATE_OVERHANG
            elif st == _STATE_OVERHANG:
                if not ringing_mask[ki]:
                    self.states[idx] = _STATE_RELEASED

        # 4. Non-target key silence & overhang penalty (zero cliff inside ±tail_tol grace!)
        wrong_ring_count = float(np.sum(ringing_mask & (~allowed_ring_mask)))
        if wrong_ring_count > 0.0:
            r_sustain -= cfg.w_overhang_step * wrong_ring_count
        if cfg.w_precontact_wrong > 0.0:
            quiet_mask = (~allowed_ring_mask) & (~lead_mask)
            r_sustain -= cfg.w_precontact_wrong * float(np.sum(np.square(step_result.key_depths[quiet_mask])))

        # 5. Episode-end Full Combo check (all due notes cleanly cleared, 0 misses, 0 extras)
        if is_final_step and cfg.w_full_combo_bonus > 0.0:
            n_due = 0
            all_clean = (self.n_missed == 0) and (self.n_extra_onsets == 0)
            for idx in range(len(self.commands)):
                if self.onset_times[idx] + cfg.head_tol_sec <= t_now:
                    n_due += 1
                    st = int(self.states[idx])
                    # Active note cut off by episode end counts as clean if still HOLDING
                    if st not in (_STATE_COMPLETED, _STATE_HOLDING):
                        all_clean = False
                        break
            if all_clean and n_due >= cfg.fc_min_notes:
                r_sustain += cfg.w_full_combo_bonus
                self.full_combo_awarded = True

        r_sound = r_onset + r_sustain + r_extra

        # 6. Potential-based out-of-span macro reach shaping
        phi_prev = compute_reach_potential(prev_wrist_x, self.commands, prev_time_sec, self.key_x, self.lookahead_sec, cfg)
        phi_next = compute_reach_potential(
            float(step_result.wrist_qpos[0]), self.commands, t_now, self.key_x, self.lookahead_sec, cfg
        )
        r_reach = cfg.w_reach * (cfg.reach_gamma * phi_next - phi_prev)

        # 7. Lightweight macro smoothness, rest hover, and anti-crossing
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

    def get_privileged_features(
        self,
        t_sec: float,
        wrist_qpos: np.ndarray,
        tip_positions: np.ndarray,
        key_depths: np.ndarray,
        key_pressed: np.ndarray,
    ) -> np.ndarray:
        """Build 16D simulator-privileged state vector for Asymmetric Actor-Critic V(s) training only."""
        cfg = self.cfg
        n_keys = len(key_depths)
        active_mask = np.zeros(n_keys, dtype=bool)
        holding_mask = np.zeros(n_keys, dtype=bool)
        lead_mask = np.zeros(n_keys, dtype=bool)

        n_pending_soon = 0
        n_pending_urgent = 0
        n_holding = 0
        n_overhang = 0
        nearest_dx = 0.0
        nearest_dt = self.lookahead_sec
        found_pending = False
        min_hold_rem = 1.0
        wx = float(wrist_qpos[0])

        for idx, cmd in enumerate(self.commands):
            st = int(self.states[idx])
            ki = cmd.key_index
            if st == _STATE_PENDING:
                dt_on = float(self.onset_times[idx] - t_sec)
                if -cfg.head_tol_sec <= dt_on <= self.lookahead_sec:
                    if not found_pending or dt_on < nearest_dt:
                        found_pending = True
                        nearest_dt = dt_on
                        nearest_dx = float(self.key_x[ki] - wx)
                    if dt_on <= 0.25:
                        n_pending_soon += 1
                    if abs(dt_on) <= cfg.head_tol_sec:
                        n_pending_urgent += 1
                        active_mask[ki] = True
                    if dt_on <= max(cfg.head_tol_sec, cfg.precontact_lead_sec):
                        lead_mask[ki] = True
            elif st == _STATE_HOLDING:
                n_holding += 1
                active_mask[ki] = True
                holding_mask[ki] = True
                rem = max(0.0, float(self.end_times[idx] - t_sec))
                if rem < min_hold_rem:
                    min_hold_rem = rem
            elif st == _STATE_OVERHANG:
                n_overhang += 1

        quiet_mask = (~active_mask) & (~lead_mask)
        act_d_mean = float(key_depths[active_mask].mean()) if np.any(active_mask) else 0.0
        hold_d_min = float(key_depths[holding_mask].min()) if np.any(holding_mask) else 0.0
        quiet_d_max = float(key_depths[quiet_mask].max()) if np.any(quiet_mask) else 0.0
        quiet_d_sq = float(np.sum(np.square(key_depths[quiet_mask])))
        ring_wrong = float(np.sum((key_pressed > 0.5) & (~active_mask)))
        min_sep = float(np.min(np.diff(tip_positions[:, 0])))
        combo_norm = min(self.combo, max(1, cfg.combo_cap)) / float(max(1, cfg.combo_cap))
        fc_alive = 1.0 if (self.n_missed == 0 and self.n_extra_onsets == 0) else 0.0

        return np.array(
            [
                min(n_pending_soon, 4) / 4.0,
                min(n_pending_urgent, 4) / 4.0,
                min(n_holding, 4) / 4.0,
                min(n_overhang, 4) / 4.0,
                act_d_mean,
                hold_d_min,
                quiet_d_max,
                min(quiet_d_sq, 4.0) / 4.0,
                float(np.clip(nearest_dx / max(cfg.reach_scale_m, 1e-6), -2.0, 2.0)),
                float(np.clip(nearest_dt / max(self.lookahead_sec, 1e-6), -1.0, 1.0)),
                float(np.clip(min_hold_rem, 0.0, 1.0)),
                combo_norm,
                fc_alive,
                float(np.clip(float(wrist_qpos[1]) / 0.05, -2.0, 2.0)),
                float(np.clip(min_sep / 0.03, -1.0, 2.0)),
                min(ring_wrong, 4.0) / 4.0,
            ],
            dtype=np.float32,
        )
