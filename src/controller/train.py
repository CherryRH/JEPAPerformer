"""Stage B Dyna Differentiable Latent Imagination trainer for GoalConditionedTokenController."""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from eval.primitive_eval import evaluate_controller, load_primitive_eval_config
from eval.song_eval import evaluate_controller_on_songs, load_song_eval_config
from src.contracts import KeyStrokeCommand, NoteEvent
from src.controller.config import ControllerConfig, ImagLossConfig, load_controller_config
from src.controller.critic import CriticConfig, TwinQLatentCritic
from src.controller.mpc import LatentMPCPlanner, MPCConfig
from src.controller.policy import GoalConditionedTokenController
from src.data.midi_corpus import DualHandCorpus, load_midi_corpus_config
from src.data.primitives import load_primitives_config, sample_primitive_episode
from src.env import Piano88Bio22Env, get_rest_normalized_action, load_env_config
from src.listening import ObsAcousticTracker, compute_listening_reward, load_listening_reward_config
from src.world_model.config import load_world_model_config
from src.world_model.losses import compute_wm_loss
from src.world_model.models import build_world_model
from src.world_model.train import select_device


def build_hindsight_commands(
    events: list[NoteEvent],
    end_time_sec: float,
    min_dur_sec: float = 0.03,
) -> list[KeyStrokeCommand]:
    """Reconstruct exact physical KeyStrokeCommands from real MuJoCo NoteEvents for Hindsight anchoring."""
    active: dict[int, NoteEvent] = {}
    cmds: list[KeyStrokeCommand] = []
    for ev in events:
        if ev.type == "note_on":
            if ev.key_index in active:
                prev = active.pop(ev.key_index)
                dur = ev.time - prev.time
                if dur >= min_dur_sec:
                    cmds.append(
                        KeyStrokeCommand(
                            key_index=prev.key_index,
                            midi=prev.midi,
                            onset_sec=prev.time,
                            duration_sec=dur,
                            target_velocity=prev.velocity,
                        )
                    )
            active[ev.key_index] = ev
        elif ev.type == "note_off" and ev.key_index in active:
            prev = active.pop(ev.key_index)
            dur = ev.time - prev.time
            if dur >= min_dur_sec:
                cmds.append(
                    KeyStrokeCommand(
                        key_index=prev.key_index,
                        midi=prev.midi,
                        onset_sec=prev.time,
                        duration_sec=dur,
                        target_velocity=prev.velocity,
                    )
                )
    for prev in active.values():
        dur = end_time_sec - prev.time
        if dur >= min_dur_sec:
            cmds.append(
                KeyStrokeCommand(
                    key_index=prev.key_index,
                    midi=prev.midi,
                    onset_sec=prev.time,
                    duration_sec=dur,
                    target_velocity=prev.velocity,
                )
            )
    cmds.sort(key=lambda c: (c.onset_sec, c.key_index))
    return cmds


def build_hindsight_clean_mask(
    hs_cmds: list[KeyStrokeCommand],
    ep_times: np.ndarray,
    key_is_black: np.ndarray,
    forbid_black: bool,
    min_retrigger_gap_sec: float,
) -> np.ndarray:
    """Return boolean mask (T,) marking timesteps free of retriggers, adjacent semitone smashes, and forbidden black keys."""
    t_len = len(ep_times)
    clean = np.ones(t_len, dtype=bool)
    dirty_intervals: list[tuple[float, float]] = []

    # 1. Mark forbidden black-key triggers as dirty
    if forbid_black:
        for c in hs_cmds:
            if key_is_black[c.key_index]:
                dirty_intervals.append((c.onset_sec - 0.10, c.onset_sec + c.duration_sec + 0.06))

    # 2. Mark rapid same-key retriggers and adjacent semitone smashes (|k1 - k2| == 1) as dirty
    for i, c1 in enumerate(hs_cmds):
        e1 = c1.onset_sec + c1.duration_sec
        for j in range(i + 1, len(hs_cmds)):
            c2 = hs_cmds[j]
            if c2.onset_sec > e1 + min_retrigger_gap_sec:
                break
            if c1.key_index == c2.key_index and (c2.onset_sec - e1) < min_retrigger_gap_sec:
                dirty_intervals.append((c1.onset_sec - 0.08, c2.onset_sec + c2.duration_sec + 0.06))
            elif abs(c1.key_index - c2.key_index) == 1 and c2.onset_sec <= e1:
                dirty_intervals.append((c1.onset_sec - 0.08, max(e1, c2.onset_sec + c2.duration_sec) + 0.06))

    for t_lo, t_hi in dirty_intervals:
        clean &= ~((ep_times >= t_lo) & (ep_times <= t_hi))
    return clean


def _compute_real_step_reward(
    commands: list[KeyStrokeCommand],
    matched_cmds: set[int],
    res: Any,
    raw_act: np.ndarray,
    prev_act: np.ndarray,
    critic_cfg: CriticConfig,
    min_tip_sep_m: float,
    onset_tol_sec: float = 0.050,
) -> float:
    """Exact real MuJoCo physical reward (zero world-model approximation error)."""
    t_now = float(res.time)
    n_keys = len(res.key_depths)
    target_mask = np.zeros(n_keys, dtype=bool)
    for cmd in commands:
        if cmd.onset_sec <= t_now <= cmd.onset_sec + cmd.duration_sec:
            target_mask[cmd.key_index] = True

    depths = res.key_depths
    r_hit = float(depths[target_mask].mean()) if np.any(target_mask) else 0.0
    r_wrong = float(depths[~target_mask].sum())

    n_matched = 0
    vel_err_sum = 0.0
    n_extra = 0
    for ev in res.note_events:
        if ev.type != "note_on":
            continue
        hit_idx = None
        for idx, cmd in enumerate(commands):
            if idx in matched_cmds or cmd.key_index != ev.key_index:
                continue
            if abs(ev.time - cmd.onset_sec) <= onset_tol_sec:
                hit_idx = idx
                break
        if hit_idx is not None:
            matched_cmds.add(hit_idx)
            n_matched += 1
            vel_err_sum += abs(float(ev.velocity) - float(commands[hit_idx].target_velocity))
        else:
            n_extra += 1

    smooth_pen = float(np.mean((raw_act - prev_act) ** 2))
    sep = np.diff(res.tip_positions[:, 0])
    col_pen = float(np.mean(np.maximum(0.0, min_tip_sep_m - sep) ** 2)) * 1000.0

    return (
        critic_cfg.r_hit * r_hit
        - critic_cfg.r_wrong * r_wrong
        + critic_cfg.r_onset * float(n_matched)
        - critic_cfg.r_vel * vel_err_sum
        - critic_cfg.r_extra * float(n_extra)
        - critic_cfg.r_smooth * smooth_pen
        - critic_cfg.r_col * col_pen
    )


def _compute_local_targets(
    commands: list[KeyStrokeCommand],
    t_sec: float,
    wrist_x: float,
    env: Piano88Bio22Env,
    onset_lead_sec: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute local 15-key supervision targets aligned to the current wrist center."""
    win = env.cfg.keyboard.local_key_window
    half = win // 2
    center_idx = int(np.argmin(np.abs(env.key_x - wrist_x)))

    target_depths = np.zeros(win, dtype=np.float32)
    onset_lead = np.zeros(win, dtype=np.float32)
    target_svel = np.zeros(win, dtype=np.float32)

    active_x_rels: list[float] = []
    upcoming_x_rels: list[float] = []
    x_scale = env.cfg.goal_horizon.key_rel_x_scale_m
    dt_step = env.control_dt

    for cmd in commands:
        end_sec = cmd.onset_sec + cmd.duration_sec
        slot = cmd.key_index - (center_idx - half)
        kx_rel = float((env.key_x[cmd.key_index] - wrist_x) / x_scale)

        if cmd.onset_sec <= t_sec <= end_sec:
            active_x_rels.append(kx_rel)
            if 0 <= slot < win:
                target_depths[slot] = 1.0
                if t_sec <= cmd.onset_sec + 1.5 * dt_step:
                    target_svel[slot] = max(target_svel[slot], float(cmd.target_velocity))
        elif cmd.onset_sec - onset_lead_sec <= t_sec < cmd.onset_sec:
            upcoming_x_rels.append(kx_rel)
            if 0 <= slot < win:
                onset_lead[slot] = 1.0
        elif cmd.onset_sec < t_sec + env.cfg.goal_horizon.lookahead_sec and cmd.onset_sec > t_sec:
            upcoming_x_rels.append(kx_rel)

    if active_x_rels:
        target_dx = float(np.mean(active_x_rels))
    elif upcoming_x_rels:
        target_dx = float(np.mean(upcoming_x_rels[:2]))
    else:
        target_dx = 0.0

    return target_depths, onset_lead, target_svel, target_dx


def _collect_rollout_chunk(args: tuple[Any, ...]) -> dict[str, np.ndarray]:
    (
        env_cfg_path,
        wm_cfg_path,
        ctrl_cfg_path,
        wm_state,
        policy_state,
        obs_mean,
        obs_std,
        seeds,
        noise_std,
    ) = args
    torch.set_num_threads(1)
    env_cfg = load_env_config(env_cfg_path)
    wm_cfg = load_world_model_config(wm_cfg_path)
    ctrl_cfg = load_controller_config(ctrl_cfg_path)
    prim_cfg = load_primitives_config(ctrl_cfg.primitives_config_path)
    corpus: DualHandCorpus | None = None
    if ctrl_cfg.corpus_config_path and ctrl_cfg.corpus_mix_prob > 0.0:
        corpus = DualHandCorpus(load_midi_corpus_config(ctrl_cfg.corpus_config_path))
    listen_rw_cfg = (
        load_listening_reward_config(ctrl_cfg.listening_reward_config_path)
        if ctrl_cfg.listening_reward_config_path
        else None
    )
    rest_act_norm = get_rest_normalized_action(env_cfg)

    env = Piano88Bio22Env(cfg=env_cfg)
    wm = build_world_model(wm_cfg.model, env.obs_layout, env.act_dim, env_cfg.keyboard.local_key_window)
    wm.load_state_dict(wm_state)
    wm.eval()

    policy = GoalConditionedTokenController(ctrl_cfg.policy, wm_cfg.model.d_token)
    policy.load_state_dict(policy_state)
    policy.eval()

    n_steps = int(round(ctrl_cfg.dyna.episode_duration_sec * env.control_hz))
    win = env_cfg.keyboard.local_key_window
    half = win // 2
    max_ev = env_cfg.goal_horizon.max_events
    lead_sec = ctrl_cfg.dyna.onset_lead_steps * env.control_dt

    obs_list, act_list, goal_list, hs_goal_list, hs_clean_list, heard_list = [], [], [], [], [], []
    tip_list, force_list, svel_list, onset_list, ring_list, rew_list = [], [], [], [], [], []
    td_list, lead_list, tsvel_list, tdx_list = [], [], [], []

    for ep_seed in seeds:
        rng = np.random.default_rng(ep_seed)
        use_corpus = corpus is not None and (float(rng.random()) < ctrl_cfg.corpus_mix_prob)
        if use_corpus:
            assert corpus is not None
            ep = corpus.sample_episode(
                env, rng, split="train", duration_sec=ctrl_cfg.dyna.episode_duration_sec
            )
        else:
            ep = sample_primitive_episode(env, prim_cfg, rng, duration_sec=ctrl_cfg.dyna.episode_duration_sec)
        jitter_lim = ctrl_cfg.dyna.reset_wrist_jitter_m
        jitter = float(rng.uniform(-jitter_lim, jitter_lim))
        obs = env.reset(seed=ep_seed, initial_wrist_x=ep.initial_wrist_x + jitter)

        ep_obs = np.zeros((n_steps + 1, env.obs_dim), dtype=np.float32)
        ep_act = np.zeros((n_steps, env.act_dim), dtype=np.float32)
        ep_goal = np.zeros((n_steps + 1, max_ev, ctrl_cfg.policy.goal_dim), dtype=np.float32)
        ep_heard = np.zeros((n_steps + 1, env_cfg.heard_sound.max_events, ctrl_cfg.policy.goal_dim), dtype=np.float32)
        ep_hs_goal = np.zeros((n_steps, max_ev, ctrl_cfg.policy.goal_dim), dtype=np.float32)
        ep_tips = np.zeros((n_steps + 1, 5, 3), dtype=np.float32)
        ep_forces = np.zeros((n_steps + 1, 5), dtype=np.float32)
        ep_svel = np.zeros((n_steps + 1, win), dtype=np.float32)
        ep_onset = np.zeros((n_steps + 1, win), dtype=np.float32)
        ep_ring = np.zeros((n_steps + 1, win), dtype=np.float32)
        ep_rew = np.zeros(n_steps, dtype=np.float32)
        ep_td = np.zeros((n_steps, win), dtype=np.float32)
        ep_lead = np.zeros((n_steps, win), dtype=np.float32)
        ep_tsvel = np.zeros((n_steps, win), dtype=np.float32)
        ep_tdx = np.zeros(n_steps, dtype=np.float32)
        ep_times = np.zeros(n_steps, dtype=np.float32)
        ep_wx = np.zeros(n_steps, dtype=np.float32)
        ep_events: list[NoteEvent] = []
        matched_cmds: set[int] = set()
        prev_raw_act = rest_act_norm.copy() if listen_rw_cfg is not None else np.zeros(env.act_dim, dtype=np.float32)

        ep_obs[0] = obs
        ep_tips[0] = env.get_tip_positions() - np.array([env.get_wrist_qpos()[0], 0.0, 0.0], dtype=np.float32)

        with torch.no_grad():
            hidden = policy.init_hidden(1, torch.device("cpu"))
            x_scale = env_cfg.goal_horizon.key_rel_x_scale_m
            for t in range(n_steps):
                t_sec = float(env.data.time)
                wx = float(env.get_wrist_qpos()[0])
                ep_times[t] = t_sec
                ep_wx[t] = wx
                goal = env.encode_goal_horizon(ep.commands, current_time=t_sec, wrist_x=wx)
                heard = env.encode_heard_sound(current_time=t_sec, wrist_x=wx)
                ep_goal[t] = goal
                ep_heard[t] = heard

                o_norm = torch.from_numpy(((obs - obs_mean) / obs_std).astype(np.float32)).unsqueeze(0)
                g_t = torch.from_numpy(goal).unsqueeze(0)
                h_t = torch.from_numpy(heard).unsqueeze(0) if policy.use_heard_sound else None
                z = wm.encode(o_norm)
                tip_x_n = (
                    torch.from_numpy((obs[env.obs_layout.tip_x_rel] / x_scale).astype(np.float32)).unsqueeze(0)
                    if policy.use_pairwise_geom
                    else None
                )
                act_t, hidden = policy.forward_with_state(z, g_t, hidden, tip_x_norm=tip_x_n, heard_sound=h_t)
                raw_act = act_t.squeeze(0).numpy()
                if noise_std > 0.0:
                    raw_act = np.clip(raw_act + rng.normal(0.0, noise_std, size=raw_act.shape).astype(np.float32), -1.0, 1.0)
                ep_act[t] = raw_act

                res = env.step_normalized(raw_act)
                if listen_rw_cfg is not None:
                    bd = compute_listening_reward(
                        ep.commands,
                        matched_cmds,
                        res,
                        prev_wrist_x=wx,
                        prev_time_sec=t_sec,
                        key_x=env.key_x,
                        lookahead_sec=env_cfg.goal_horizon.lookahead_sec,
                        raw_act=raw_act,
                        prev_raw_act=prev_raw_act,
                        rest_act_norm=rest_act_norm,
                        cfg=listen_rw_cfg,
                    )
                    ep_rew[t] = bd.total
                else:
                    ep_rew[t] = _compute_real_step_reward(
                        ep.commands,
                        matched_cmds,
                        res,
                        raw_act,
                        prev_raw_act,
                        ctrl_cfg.critic,
                        ctrl_cfg.imag_loss.min_tip_sep_m,
                    )
                prev_raw_act = raw_act.copy()

                obs = res.obs
                ep_obs[t + 1] = obs
                wx_next = float(res.wrist_qpos[0])
                ep_tips[t + 1] = res.tip_positions - np.array([wx_next, 0.0, 0.0], dtype=np.float32)
                ep_forces[t + 1] = res.finger_forces
                c_idx = int(np.argmin(np.abs(env.key_x - wx_next)))
                for s in range(win):
                    ki = c_idx - half + s
                    if 0 <= ki < len(res.key_pressed):
                        ep_ring[t + 1, s] = float(res.key_pressed[ki])
                if res.note_events:
                    ep_events.extend(res.note_events)
                    for ev in res.note_events:
                        if ev.type == "note_on":
                            slot = ev.key_index - (c_idx - half)
                            if 0 <= slot < win:
                                ep_svel[t + 1, slot] = max(ep_svel[t + 1, slot], float(ev.velocity))
                                ep_onset[t + 1, slot] = 1.0

                td, ld, tsv, tdx = _compute_local_targets(ep.commands, res.time, wx_next, env, lead_sec)
                ep_td[t] = td
                ep_lead[t] = ld
                ep_tsvel[t] = tsv
                ep_tdx[t] = tdx

            t_end = float(env.data.time)
            wx_end = float(env.get_wrist_qpos()[0])
            ep_goal[n_steps] = env.encode_goal_horizon(ep.commands, current_time=t_end, wrist_x=wx_end)
            ep_heard[n_steps] = env.encode_heard_sound(current_time=t_end, wrist_x=wx_end)

        hs_cmds = build_hindsight_commands(
            ep_events,
            end_time_sec=float(env.data.time),
            min_dur_sec=ctrl_cfg.dyna.hindsight_min_note_dur_sec,
        )
        hs_clean = build_hindsight_clean_mask(
            hs_cmds,
            ep_times,
            env.key_is_black,
            forbid_black=(corpus.cfg.sampling.white_keys_only if use_corpus and corpus is not None else prim_cfg.white_keys_only),
            min_retrigger_gap_sec=ctrl_cfg.dyna.hindsight_min_retrigger_gap_sec,
        )
        for t in range(n_steps):
            ep_hs_goal[t] = env.encode_goal_horizon(hs_cmds, current_time=float(ep_times[t]), wrist_x=float(ep_wx[t]))

        obs_list.append(ep_obs)
        act_list.append(ep_act)
        goal_list.append(ep_goal)
        heard_list.append(ep_heard)
        hs_goal_list.append(ep_hs_goal)
        hs_clean_list.append(hs_clean)
        tip_list.append(ep_tips)
        force_list.append(ep_forces)
        svel_list.append(ep_svel)
        onset_list.append(ep_onset)
        ring_list.append(ep_ring)
        rew_list.append(ep_rew)
        td_list.append(ep_td)
        lead_list.append(ep_lead)
        tsvel_list.append(ep_tsvel)
        tdx_list.append(ep_tdx)

    return {
        "obs": np.stack(obs_list, axis=0),
        "actions": np.stack(act_list, axis=0),
        "goals": np.stack(goal_list, axis=0),
        "heard_sounds": np.stack(heard_list, axis=0),
        "hs_goals": np.stack(hs_goal_list, axis=0),
        "hs_clean": np.stack(hs_clean_list, axis=0),
        "tip_pos_rel": np.stack(tip_list, axis=0),
        "forces": np.stack(force_list, axis=0),
        "local_strike_vel": np.stack(svel_list, axis=0),
        "local_onset": np.stack(onset_list, axis=0),
        "local_ringing": np.stack(ring_list, axis=0),
        "rewards": np.stack(rew_list, axis=0),
        "target_depths": np.stack(td_list, axis=0),
        "onset_lead": np.stack(lead_list, axis=0),
        "target_strike_vel": np.stack(tsvel_list, axis=0),
        "target_dx": np.stack(tdx_list, axis=0),
    }


def _synthesize_imagined_heard_tokens(
    probes: dict[str, torch.Tensor],
    key_x_norm: torch.Tensor,
    key_is_black: torch.Tensor,
    max_events: int,
    key_on_threshold: float = 0.56,
    prev_depths: torch.Tensor | None = None,
) -> torch.Tensor:
    """Convert imagined WM probes (detached) into symmetric (B, max_events, 7) HeardSound tokens."""
    if "local_ringing_prob" in probes and "local_onset_prob" in probes:
        ring_p = probes["local_ringing_prob"].detach()  # (B, 15)
        on_p = probes["local_onset_prob"].detach()      # (B, 15)
    else:
        cur_d = probes["local_depths"].detach()         # (B, 15)
        ring_p = (cur_d >= key_on_threshold).float()
        if prev_depths is not None:
            on_p = ((cur_d >= key_on_threshold) & (prev_depths < key_on_threshold)).float()
        else:
            on_p = torch.zeros_like(ring_p)
    svel = probes["local_strike_vel"].detach()          # (B, 15)
    score = torch.maximum(ring_p, on_p)
    bsz, n_keys = score.shape
    k = min(max_events, n_keys)
    top_scores, top_idx = torch.topk(score, k=k, dim=-1)  # (B, k)

    rx = torch.gather(key_x_norm, 1, top_idx)
    blk = torch.gather(key_is_black, 1, top_idx)
    vel = torch.gather(svel, 1, top_idx)
    rg = torch.gather(ring_p, 1, top_idx)
    on = torch.gather(on_p, 1, top_idx)
    valid = (top_scores > 0.45).float()
    since_on = (1.0 - on).clamp(0.0, 1.0) * 0.15

    out = torch.zeros(bsz, max_events, 7, device=ring_p.device, dtype=ring_p.dtype)
    out[:, :k, 0] = rx * valid
    out[:, :k, 1] = blk * valid
    out[:, :k, 2] = blk * valid
    out[:, :k, 3] = vel * valid
    out[:, :k, 4] = since_on * valid
    out[:, :k, 5] = rg * valid
    out[:, :k, 6] = valid
    return out


def compute_imagination_loss(
    wm: torch.nn.Module,
    policy: GoalConditionedTokenController,
    obs0_norm: torch.Tensor,
    goal_seq: torch.Tensor,
    target_depths: torch.Tensor,
    onset_lead: torch.Tensor,
    target_svel: torch.Tensor,
    target_dx: torch.Tensor,
    loss_cfg: ImagLossConfig,
    prev_act0: torch.Tensor | None = None,
    hist_obs_norm: torch.Tensor | None = None,
    hist_goals: torch.Tensor | None = None,
    key_rel_x_scale_m: float = 0.1652,
    tip_x_norm0: torch.Tensor | None = None,
    hist_tip_x_norm: torch.Tensor | None = None,
    rest_act_norm: torch.Tensor | None = None,
    heard0: torch.Tensor | None = None,
    hist_heard: torch.Tensor | None = None,
    local_key_x_norm0: torch.Tensor | None = None,
    local_key_is_black0: torch.Tensor | None = None,
    critic: TwinQLatentCritic | None = None,
    w_policy_q: float = 0.0,
    key_on_threshold: float = 0.56,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Differentiable H-step latent imagination loss optimizing GoalConditionedTokenController."""
    bsz, horizon, _, _ = goal_seq.shape
    device = obs0_norm.device

    with torch.no_grad():
        hidden = policy.init_hidden(bsz, device, obs0_norm.dtype)
        if policy.use_gru and hist_obs_norm is not None and hist_goals is not None and hist_obs_norm.shape[1] > 0:
            for k in range(hist_obs_norm.shape[1]):
                z_k = wm.encode(hist_obs_norm[:, k])
                if policy.use_pairwise_geom:
                    tx_k = (
                        hist_tip_x_norm[:, k]
                        if hist_tip_x_norm is not None
                        else wm.predict_probes(z_k)["tip_pos_rel"][:, :, 0] / key_rel_x_scale_m
                    )
                else:
                    tx_k = None
                hs_k = hist_heard[:, k] if (policy.use_heard_sound and hist_heard is not None) else None
                _, hidden = policy.forward_with_state(z_k, hist_goals[:, k], hidden, tip_x_norm=tx_k, heard_sound=hs_k)
        z = wm.encode(obs0_norm)

    steps = torch.arange(horizon, device=device, dtype=torch.float32)
    h_w = (loss_cfg.horizon_decay ** steps)
    h_w = h_w / h_w.mean()

    l_hit_acc = torch.tensor(0.0, device=device)
    l_wrong_acc = torch.tensor(0.0, device=device)
    l_onset_hit_acc = torch.tensor(0.0, device=device)
    l_onset_false_acc = torch.tensor(0.0, device=device)
    l_svel_acc = torch.tensor(0.0, device=device)
    l_hold_vel_acc = torch.tensor(0.0, device=device)
    l_wrist_acc = torch.tensor(0.0, device=device)
    l_col_acc = torch.tensor(0.0, device=device)
    l_smooth_acc = torch.tensor(0.0, device=device)
    l_abd_acc = torch.tensor(0.0, device=device)
    l_effort_acc = torch.tensor(0.0, device=device)

    prev_act: torch.Tensor | None = prev_act0
    abd_indices = (5, 7, 10, 13, 16, 19)
    cur_heard: torch.Tensor | None = heard0 if policy.use_heard_sound else None
    max_heard_ev = heard0.shape[1] if heard0 is not None else goal_seq.shape[2]
    prev_depth_det: torch.Tensor | None = (
        wm.predict_probes(z)["local_depths"].detach()
        if (policy.use_heard_sound and local_key_x_norm0 is not None and local_key_is_black0 is not None)
        else None
    )
    q_val_t = torch.tensor(0.0, device=device)

    for h in range(horizon):
        if policy.use_pairwise_geom:
            if h == 0 and tip_x_norm0 is not None:
                tx_h = tip_x_norm0
            else:
                tx_h = wm.predict_probes(z)["tip_pos_rel"][:, :, 0].detach() / key_rel_x_scale_m
        else:
            tx_h = None
        act, hidden = policy.forward_with_state(z, goal_seq[:, h], hidden, tip_x_norm=tx_h, heard_sound=cur_heard)
        if h == 0 and critic is not None and w_policy_q > 0.0:
            q_val_t = critic.forward_policy_value(z, goal_seq[:, 0], act, heard_sound=heard0).mean()
        z = wm.predict_step(z, act)
        probes = wm.predict_probes(z)
        w = h_w[h]

        if (
            policy.use_heard_sound
            and local_key_x_norm0 is not None
            and local_key_is_black0 is not None
        ):
            cur_heard = _synthesize_imagined_heard_tokens(
                probes,
                local_key_x_norm0,
                local_key_is_black0,
                max_heard_ev,
                key_on_threshold=key_on_threshold,
                prev_depths=prev_depth_det,
            )
            prev_depth_det = probes["local_depths"].detach()

        pred_d = probes["local_depths"]
        td = target_depths[:, h]
        lead = onset_lead[:, h]

        hit_mask = td > 0.5
        wrong_mask = (~hit_mask) & (lead < 0.5)
        sv_mask = target_svel[:, h] > loss_cfg.strike_vel_target_thresh

        if loss_cfg.use_acoustic_probes and "local_ringing_logits" in probes and "local_onset_logits" in probes:
            ring_logits = probes["local_ringing_logits"]
            on_logits = probes["local_onset_logits"]
            if torch.any(hit_mask):
                l_hit = F.binary_cross_entropy_with_logits(
                    ring_logits[hit_mask], torch.ones_like(ring_logits[hit_mask])
                )
            else:
                l_hit = torch.tensor(0.0, device=device)

            if torch.any(wrong_mask):
                per_key_ring_off = F.binary_cross_entropy_with_logits(
                    ring_logits, torch.zeros_like(ring_logits), reduction="none"
                )
                l_wrong = (per_key_ring_off * wrong_mask.float()).sum(dim=-1).mean()
            else:
                l_wrong = torch.tensor(0.0, device=device)

            if loss_cfg.w_onset_hit > 0.0 and torch.any(sv_mask):
                l_on_hit = F.binary_cross_entropy_with_logits(
                    on_logits[sv_mask], torch.ones_like(on_logits[sv_mask])
                )
            else:
                l_on_hit = torch.tensor(0.0, device=device)

            no_onset_mask = (~sv_mask) & (lead < 0.5)
            if loss_cfg.w_onset_false > 0.0 and torch.any(no_onset_mask):
                per_key_no_on = F.binary_cross_entropy_with_logits(
                    on_logits, torch.zeros_like(on_logits), reduction="none"
                )
                l_on_false = (per_key_no_on * no_onset_mask.float()).sum(dim=-1).mean()
            else:
                l_on_false = torch.tensor(0.0, device=device)
        else:
            if torch.any(hit_mask):
                l_hit = F.relu(loss_cfg.target_press_depth - pred_d[hit_mask]).pow(2).mean()
            else:
                l_hit = torch.tensor(0.0, device=device)

            if torch.any(wrong_mask):
                if loss_cfg.wrong_key_sum:
                    per_key_wrong = pred_d.pow(2)
                    if loss_cfg.wrong_barrier_weight > 0.0:
                        per_key_wrong = per_key_wrong + loss_cfg.wrong_barrier_weight * F.relu(
                            pred_d - loss_cfg.wrong_barrier_thresh
                        )
                    l_wrong = (per_key_wrong * wrong_mask.float()).sum(dim=-1).mean()
                else:
                    l_wrong = pred_d[wrong_mask].pow(2).mean()
            else:
                l_wrong = torch.tensor(0.0, device=device)
            l_on_hit = torch.tensor(0.0, device=device)
            l_on_false = torch.tensor(0.0, device=device)

        if torch.any(sv_mask):
            l_svel = F.smooth_l1_loss(
                probes["local_strike_vel"][sv_mask],
                target_svel[:, h][sv_mask],
                beta=loss_cfg.strike_vel_smooth_beta,
            )
        else:
            l_svel = torch.tensor(0.0, device=device)

        # Hold-phase key velocity damping
        hold_steady_mask = hit_mask & (~sv_mask)
        if loss_cfg.w_hold_vel > 0.0 and torch.any(hold_steady_mask):
            l_hold_vel = probes["local_key_vels"][hold_steady_mask].pow(2).mean()
        else:
            l_hold_vel = torch.tensor(0.0, device=device)

        # Wrist alignment: out-of-span deadzone (zero attractor when target is inside natural hand span)
        tdx_h = target_dx[:, h]
        if loss_cfg.wrist_deadzone_dx > 0.0:
            excess_dx = torch.sign(tdx_h) * F.relu(tdx_h.abs() - loss_cfg.wrist_deadzone_dx)
            out_of_span = (tdx_h.abs() > loss_cfg.wrist_deadzone_dx).float()
            desired_wx = torch.clamp(excess_dx * loss_cfg.wrist_dx_gain, -1.0, 1.0)
            l_wrist = (F.smooth_l1_loss(act[:, 0], desired_wx, reduction="none") * out_of_span).mean()
        else:
            desired_wx = torch.clamp(tdx_h * loss_cfg.wrist_dx_gain, -1.0, 1.0)
            l_wrist = F.smooth_l1_loss(act[:, 0], desired_wx)

        # Anti-collision hinge on adjacent fingertip X-separation
        tip_x = probes["tip_pos_rel"][:, :, 0]  # (B, 5)
        sep = tip_x[:, 1:] - tip_x[:, :-1]      # (B, 4)
        l_col = F.relu(loss_cfg.min_tip_sep_m - sep).pow(2).mean() * 1000.0

        l_abd = act[:, abd_indices].pow(2).mean()
        l_effort = (act - rest_act_norm).pow(2).mean() if rest_act_norm is not None else act.pow(2).mean()
        l_smooth = (act - prev_act).pow(2).mean() if prev_act is not None else torch.tensor(0.0, device=device)
        prev_act = act

        l_hit_acc = l_hit_acc + w * l_hit
        l_wrong_acc = l_wrong_acc + w * l_wrong
        l_onset_hit_acc = l_onset_hit_acc + w * l_on_hit
        l_onset_false_acc = l_onset_false_acc + w * l_on_false
        l_svel_acc = l_svel_acc + w * l_svel
        l_hold_vel_acc = l_hold_vel_acc + w * l_hold_vel
        l_wrist_acc = l_wrist_acc + w * l_wrist
        l_col_acc = l_col_acc + w * l_col
        l_smooth_acc = l_smooth_acc + w * l_smooth
        l_abd_acc = l_abd_acc + w * l_abd
        l_effort_acc = l_effort_acc + w * l_effort

    inv_h = 1.0 / float(horizon)
    l_hit_m = l_hit_acc * inv_h
    l_wrong_m = l_wrong_acc * inv_h
    l_onset_hit_m = l_onset_hit_acc * inv_h
    l_onset_false_m = l_onset_false_acc * inv_h
    l_svel_m = l_svel_acc * inv_h
    l_hold_vel_m = l_hold_vel_acc * inv_h
    l_wrist_m = l_wrist_acc * inv_h
    l_col_m = l_col_acc * inv_h
    l_smooth_m = l_smooth_acc * inv_h
    l_abd_m = l_abd_acc * inv_h
    l_effort_m = l_effort_acc * inv_h

    total = (
        loss_cfg.w_hit * l_hit_m
        + loss_cfg.w_wrong * l_wrong_m
        + loss_cfg.w_onset_hit * l_onset_hit_m
        + loss_cfg.w_onset_false * l_onset_false_m
        + loss_cfg.w_strike_vel * l_svel_m
        + loss_cfg.w_hold_vel * l_hold_vel_m
        + loss_cfg.w_wrist_align * l_wrist_m
        + loss_cfg.w_collision * l_col_m
        + loss_cfg.w_smooth * l_smooth_m
        + loss_cfg.w_abd_reg * l_abd_m
        + loss_cfg.w_effort * l_effort_m
        - w_policy_q * q_val_t
    )

    stats = {
        "total": float(total.item()),
        "hit": float(l_hit_m.item()),
        "wrong": float(l_wrong_m.item()),
        "on_hit": float(l_onset_hit_m.item()),
        "on_false": float(l_onset_false_m.item()),
        "svel": float(l_svel_m.item()),
        "wrist": float(l_wrist_m.item()),
        "col": float(l_col_m.item()),
        "smooth": float(l_smooth_m.item()),
        "q_val": float(q_val_t.item()),
    }
    return total, stats


def train_controller(cfg: ControllerConfig, device: torch.device | None = None) -> dict[str, Any]:
    torch.manual_seed(cfg.dyna.seed)
    np.random.seed(cfg.dyna.seed)
    dev = select_device() if device is None else device

    env_cfg = load_env_config(cfg.env_config_path)
    wm_cfg = load_world_model_config(cfg.wm_config_path)
    eval_cfg = load_primitive_eval_config(cfg.eval_config_path)
    env = Piano88Bio22Env(cfg=env_cfg)
    rest_act_norm_t = torch.from_numpy(get_rest_normalized_action(env_cfg)).to(dev).unsqueeze(0)

    ckpt = torch.load(cfg.wm_checkpoint_path, map_location="cpu", weights_only=False)
    obs_mean = ckpt["obs_mean"].astype(np.float32)
    obs_std = ckpt["obs_std"].astype(np.float32)

    wm = build_world_model(wm_cfg.model, env.obs_layout, env.act_dim, env_cfg.keyboard.local_key_window).to(dev)
    policy = GoalConditionedTokenController(cfg.policy, wm_cfg.model.d_token).to(dev)

    init_ckpt: dict[str, Any] | None = None
    if cfg.init_checkpoint_path and Path(cfg.init_checkpoint_path).exists():
        init_ckpt = torch.load(cfg.init_checkpoint_path, map_location="cpu", weights_only=False)
        obs_mean = init_ckpt["obs_mean"].astype(np.float32)
        obs_std = init_ckpt["obs_std"].astype(np.float32)
        wm.load_state_dict(init_ckpt["wm_state_dict"])
        policy.load_state_dict(init_ckpt["policy_state_dict"])
        print(f"[{cfg.exp_name}] warm-started WM + Policy from {cfg.init_checkpoint_path}")
    else:
        wm.load_state_dict(ckpt["model_state_dict"])
    critic: TwinQLatentCritic | None = None
    opt_critic: torch.optim.Optimizer | None = None
    if cfg.critic.enabled:
        critic = TwinQLatentCritic(wm_cfg.model.d_token, cfg.policy.goal_dim, env.act_dim, cfg.critic).to(dev)
        if init_ckpt is not None and "critic_state_dict" in init_ckpt:
            critic.load_state_dict(init_ckpt["critic_state_dict"])
            print(f"[{cfg.exp_name}] warm-started Critic from {cfg.init_checkpoint_path}")
        opt_critic = torch.optim.AdamW(critic.parameters(), lr=cfg.critic.lr, weight_decay=cfg.dyna.imag_weight_decay)

    opt_wm = torch.optim.AdamW(wm.parameters(), lr=cfg.dyna.wm_lr, weight_decay=wm_cfg.train.weight_decay)
    opt_hs = torch.optim.AdamW(policy.parameters(), lr=cfg.dyna.hindsight_lr, weight_decay=cfg.dyna.imag_weight_decay)
    opt_pol = torch.optim.AdamW(policy.parameters(), lr=cfg.dyna.imag_lr, weight_decay=cfg.dyna.imag_weight_decay)

    c_params = critic.count_parameters() if critic is not None else 0
    print(
        f"[{cfg.exp_name}] wm_params={wm.count_parameters():,} policy_params={policy.count_parameters():,} "
        f"critic_params={c_params:,} rounds={cfg.dyna.rounds} device={dev}"
    )

    stage_a_data = None
    if cfg.dyna.stage_a_mix_episodes > 0 and Path(cfg.stage_a_train_path).exists():
        stage_a_data = dict(np.load(cfg.stage_a_train_path))

    replay: dict[str, np.ndarray] | None = None
    t_start = time.perf_counter()
    eval_history: list[dict[str, Any]] = []
    out_dir = Path(cfg.checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    song_eval_cfg = load_song_eval_config(cfg.song_eval_config_path) if cfg.song_eval_config_path else None
    best_score = -1e9
    best_round = 0
    best_payload: dict[str, Any] | None = None
    best_eval_entry: dict[str, Any] | None = None

    def _build_payload(wm_sd: dict[str, Any], pol_sd: dict[str, Any], crit_sd: dict[str, Any] | None) -> dict[str, Any]:
        pl: dict[str, Any] = {
            "exp_name": cfg.exp_name,
            "wm_state_dict": wm_sd,
            "policy_state_dict": pol_sd,
            "policy_cfg": asdict(cfg.policy),
            "obs_mean": obs_mean,
            "obs_std": obs_std,
            "wm_config_path": cfg.wm_config_path,
            "env_config_path": cfg.env_config_path,
        }
        if crit_sd is not None:
            pl["critic_state_dict"] = crit_sd
            pl["critic_cfg"] = asdict(cfg.critic)
            pl["mpc_cfg"] = asdict(cfg.mpc)
        return pl

    for r in range(1, cfg.dyna.rounds + 1):
        frac = (r - 1) / float(max(1, cfg.dyna.rounds - 1))
        noise_std = cfg.dyna.noise_std_start + frac * (cfg.dyna.noise_std_end - cfg.dyna.noise_std_start)
        lr_scale = (
            cfg.dyna.lr_min_ratio + 0.5 * (1.0 - cfg.dyna.lr_min_ratio) * (1.0 + math.cos(math.pi * frac))
            if cfg.dyna.lr_min_ratio < 1.0
            else 1.0
        )
        for opt, base_lr in (
            (opt_wm, cfg.dyna.wm_lr),
            (opt_hs, cfg.dyna.hindsight_lr),
            (opt_pol, cfg.dyna.imag_lr),
        ):
            for pg in opt.param_groups:
                pg["lr"] = base_lr * lr_scale
        if opt_critic is not None:
            for pg in opt_critic.param_groups:
                pg["lr"] = cfg.critic.lr * lr_scale
        seeds = [cfg.dyna.seed + r * 1000 + i for i in range(cfg.dyna.episodes_per_round)]

        wm_cpu_state = {k: v.detach().cpu() for k, v in wm.state_dict().items()}
        pol_cpu_state = {k: v.detach().cpu() for k, v in policy.state_dict().items()}

        n_workers = max(1, min(cfg.dyna.workers, len(seeds)))
        if n_workers == 1:
            batch_data = _collect_rollout_chunk(
                (cfg.env_config_path, cfg.wm_config_path, cfg.source_path, wm_cpu_state, pol_cpu_state, obs_mean, obs_std, seeds, noise_std)
            )
        else:
            chunks: list[list[int]] = [[] for _ in range(n_workers)]
            for idx, s in enumerate(seeds):
                chunks[idx % n_workers].append(s)
            task_args = [
                (
                    cfg.env_config_path,
                    cfg.wm_config_path,
                    cfg.source_path,
                    wm_cpu_state,
                    pol_cpu_state,
                    obs_mean,
                    obs_std,
                    ch,
                    noise_std,
                )
                for ch in chunks
                if ch
            ]
            with ProcessPoolExecutor(max_workers=n_workers) as pool:
                parts = list(pool.map(_collect_rollout_chunk, task_args))
            batch_data = {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}

        if replay is None:
            replay = batch_data
        else:
            replay = {
                k: np.concatenate([replay[k], batch_data[k]], axis=0)[-cfg.dyna.replay_max_episodes :]
                for k in replay
            }

        # 1. Co-adapt World Model on replay buffer (+ Stage A exploration anchor if enabled)
        n_ep, t_plus_1, _ = replay["obs"].shape
        hw = cfg.dyna.wm_rollout_horizon
        sw = cfg.dyna.wm_window_stride
        lo = env.obs_layout
        fscale = env_cfg.obs_norm.force_scale_n
        wo0, wof, wac, wd, wkv, wsv, wtip, wf, won, wrg = [], [], [], [], [], [], [], [], [], []
        wd0, wkv0, wtip0, wf0, wrg0 = [], [], [], [], []

        def _append_wm_episodes(src: dict[str, np.ndarray], ep_indices: list[int]) -> None:
            src_t1 = src["obs"].shape[1]
            has_on = "local_onset" in src
            has_rg = "local_ringing" in src
            for e in ep_indices:
                for t0 in range(0, src_t1 - 1 - hw, sw):
                    o0_r = src["obs"][e, t0]
                    of_r = src["obs"][e, t0 + 1 : t0 + 1 + hw]
                    wo0.append((o0_r - obs_mean) / obs_std)
                    wof.append((of_r - obs_mean) / obs_std)
                    wac.append(src["actions"][e, t0 : t0 + hw])
                    wd.append(of_r[:, lo.local_depths])
                    wkv.append(of_r[:, lo.local_key_vels])
                    sv_seq = src["local_strike_vel"][e, t0 + 1 : t0 + 1 + hw]
                    wsv.append(sv_seq)
                    wtip.append(src["tip_pos_rel"][e, t0 + 1 : t0 + 1 + hw])
                    wf.append(np.clip(src["forces"][e, t0 + 1 : t0 + 1 + hw] / fscale, 0.0, 1.0))
                    won.append(src["local_onset"][e, t0 + 1 : t0 + 1 + hw] if has_on else (sv_seq > 0.01).astype(np.float32))
                    wrg.append(src["local_ringing"][e, t0 + 1 : t0 + 1 + hw] if has_rg else of_r[:, lo.local_pressed].astype(np.float32))
                    wd0.append(o0_r[lo.local_depths])
                    wkv0.append(o0_r[lo.local_key_vels])
                    wtip0.append(src["tip_pos_rel"][e, t0])
                    wf0.append(np.clip(src["forces"][e, t0] / fscale, 0.0, 1.0))
                    wrg0.append(src["local_ringing"][e, t0] if has_rg else o0_r[lo.local_pressed].astype(np.float32))

        _append_wm_episodes(replay, list(range(n_ep)))
        if stage_a_data is not None:
            rng_mix = np.random.default_rng(cfg.dyna.seed + r * 31)
            n_sa = stage_a_data["obs"].shape[0]
            pick = rng_mix.choice(n_sa, size=min(cfg.dyna.stage_a_mix_episodes, n_sa), replace=False).tolist()
            _append_wm_episodes(stage_a_data, pick)

        wm_ds = TensorDataset(
            torch.from_numpy(np.stack(wo0, axis=0).astype(np.float32)),
            torch.from_numpy(np.stack(wof, axis=0).astype(np.float32)),
            torch.from_numpy(np.stack(wac, axis=0).astype(np.float32)),
            torch.from_numpy(np.stack(wd, axis=0).astype(np.float32)),
            torch.from_numpy(np.stack(wkv, axis=0).astype(np.float32)),
            torch.from_numpy(np.stack(wsv, axis=0).astype(np.float32)),
            torch.from_numpy(np.stack(wtip, axis=0).astype(np.float32)),
            torch.from_numpy(np.stack(wf, axis=0).astype(np.float32)),
            torch.from_numpy(np.stack(won, axis=0).astype(np.float32)),
            torch.from_numpy(np.stack(wrg, axis=0).astype(np.float32)),
            torch.from_numpy(np.stack(wd0, axis=0).astype(np.float32)),
            torch.from_numpy(np.stack(wkv0, axis=0).astype(np.float32)),
            torch.from_numpy(np.stack(wtip0, axis=0).astype(np.float32)),
            torch.from_numpy(np.stack(wf0, axis=0).astype(np.float32)),
            torch.from_numpy(np.stack(wrg0, axis=0).astype(np.float32)),
        )
        wm_loader = DataLoader(wm_ds, batch_size=cfg.dyna.wm_batch_size, shuffle=True, drop_last=True)
        wm.train()
        wm_loss_val = 0.0
        for _ in range(cfg.dyna.wm_epochs_per_round):
            for batch in wm_loader:
                o0, of, ac, td, tkv, tsv, ttip, tf, ton, trg, d0, kv0, tip0, f0, rg0 = [x.to(dev) for x in batch]
                h0_t = {
                    "local_depths": d0,
                    "local_key_vels": kv0,
                    "tip_pos_rel": tip0,
                    "forces_norm": f0,
                    "local_ringing": rg0,
                }
                loss, _ = compute_wm_loss(
                    wm, o0, of, ac, td, tkv, tsv, ttip, tf, wm_cfg.loss,
                    h0_targets=h0_t, true_onset=ton, true_ringing=trg,
                )
                opt_wm.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(wm.parameters(), cfg.dyna.grad_clip_norm)
                opt_wm.step()
                wm.update_target_encoder(cfg.dyna.ema_tau)
                wm_loss_val = float(loss.item())

        # 1b. Pre-Imagination Lightweight Hindsight Physics Anchoring (exact real NoteEvent -> real_act)
        hs_loss_val = 0.0
        x_scale = env_cfg.goal_horizon.key_rel_x_scale_m
        if cfg.dyna.hindsight_epochs_per_round > 0:
            h_hs = cfg.dyna.hindsight_horizon
            s_hs = max(2, h_hs // 2)
            ho, htx, hg, hhs, ha = [], [], [], [], []
            for e in range(n_ep):
                for t0 in range(0, t_plus_1 - 1 - h_hs, s_hs):
                    if cfg.dyna.hindsight_filter_clean and not bool(np.all(replay["hs_clean"][e, t0 : t0 + h_hs])):
                        continue
                    o_raw_seq = replay["obs"][e, t0 : t0 + h_hs]
                    ho.append((o_raw_seq - obs_mean) / obs_std)
                    htx.append(o_raw_seq[:, lo.tip_x_rel] / x_scale)
                    hg.append(replay["hs_goals"][e, t0 : t0 + h_hs])
                    hhs.append(replay["heard_sounds"][e, t0 : t0 + h_hs])
                    ha.append(replay["actions"][e, t0 : t0 + h_hs])
            if len(ho) >= cfg.dyna.imag_batch_size:
                hs_ds = TensorDataset(
                    torch.from_numpy(np.stack(ho, axis=0).astype(np.float32)),
                    torch.from_numpy(np.stack(htx, axis=0).astype(np.float32)),
                    torch.from_numpy(np.stack(hg, axis=0).astype(np.float32)),
                    torch.from_numpy(np.stack(hhs, axis=0).astype(np.float32)),
                    torch.from_numpy(np.stack(ha, axis=0).astype(np.float32)),
                )
                hs_loader = DataLoader(hs_ds, batch_size=cfg.dyna.imag_batch_size, shuffle=True, drop_last=True)
                wm.eval()
                policy.train()
                hs_sum, hs_cnt = 0.0, 0
                for _ in range(cfg.dyna.hindsight_epochs_per_round):
                    for ob_seq, tx_seq, g_seq, hs_seq, a_seq in hs_loader:
                        ob_seq, tx_seq, g_seq = ob_seq.to(dev), tx_seq.to(dev), g_seq.to(dev)
                        hs_seq, a_seq = hs_seq.to(dev), a_seq.to(dev)
                        with torch.no_grad():
                            z_seq = wm.encode(ob_seq)
                        hidden = policy.init_hidden(ob_seq.shape[0], dev, ob_seq.dtype)
                        preds = []
                        for step_i in range(h_hs):
                            tx_i = tx_seq[:, step_i] if policy.use_pairwise_geom else None
                            hs_i = hs_seq[:, step_i] if policy.use_heard_sound else None
                            a_hat, hidden = policy.forward_with_state(
                                z_seq[:, step_i], g_seq[:, step_i], hidden, tip_x_norm=tx_i, heard_sound=hs_i
                            )
                            preds.append(a_hat)
                        pred_seq = torch.stack(preds, dim=1)
                        loss_hs = F.smooth_l1_loss(pred_seq, a_seq)
                        opt_hs.zero_grad()
                        loss_hs.backward()
                        torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.dyna.grad_clip_norm)
                        opt_hs.step()
                        hs_sum += float(loss_hs.item())
                        hs_cnt += 1
                hs_loss_val = hs_sum / max(1, hs_cnt)

        # 1c. Train Twin-Q Latent Critic on exact real MuJoCo rewards (Symlog Two-Hot when distributional)
        critic_loss_val = 0.0
        if critic is not None and opt_critic is not None:
            o_t = (replay["obs"][:, :-1].reshape(-1, env.obs_dim) - obs_mean) / obs_std
            o_tp1 = (replay["obs"][:, 1:].reshape(-1, env.obs_dim) - obs_mean) / obs_std
            tx_tp1 = replay["obs"][:, 1:, lo.tip_x_rel].reshape(-1, 5) / x_scale
            g_t = replay["goals"][:, :-1].reshape(-1, env_cfg.goal_horizon.max_events, cfg.policy.goal_dim)
            g_tp1 = replay["goals"][:, 1:].reshape(-1, env_cfg.goal_horizon.max_events, cfg.policy.goal_dim)
            h_t = replay["heard_sounds"][:, :-1].reshape(-1, env_cfg.heard_sound.max_events, cfg.policy.goal_dim)
            h_tp1 = replay["heard_sounds"][:, 1:].reshape(-1, env_cfg.heard_sound.max_events, cfg.policy.goal_dim)
            a_t = replay["actions"].reshape(-1, env.act_dim)
            r_t = replay["rewards"].reshape(-1)

            c_ds = TensorDataset(
                torch.from_numpy(o_t.astype(np.float32)),
                torch.from_numpy(o_tp1.astype(np.float32)),
                torch.from_numpy(tx_tp1.astype(np.float32)),
                torch.from_numpy(g_t.astype(np.float32)),
                torch.from_numpy(g_tp1.astype(np.float32)),
                torch.from_numpy(h_t.astype(np.float32)),
                torch.from_numpy(h_tp1.astype(np.float32)),
                torch.from_numpy(a_t.astype(np.float32)),
                torch.from_numpy(r_t.astype(np.float32)),
            )
            c_loader = DataLoader(c_ds, batch_size=cfg.dyna.imag_batch_size, shuffle=True, drop_last=True)
            wm.eval()
            policy.eval()
            critic.train()
            c_sum, c_cnt = 0.0, 0
            for _ in range(cfg.critic.epochs_per_round):
                for ob0, ob1, tx1, gl0, gl1, hs0, hs1, act0, rew0 in c_loader:
                    ob0, ob1, tx1 = ob0.to(dev), ob1.to(dev), tx1.to(dev)
                    gl0, gl1, hs0, hs1 = gl0.to(dev), gl1.to(dev), hs0.to(dev), hs1.to(dev)
                    act0, rew0 = act0.to(dev), rew0.to(dev)
                    with torch.no_grad():
                        z0_c = wm.encode(ob0)
                        z1_c = wm.encode(ob1)
                        tx1_arg = tx1 if policy.use_pairwise_geom else None
                        hs1_pol = hs1 if policy.use_heard_sound else None
                        a1_c, _ = policy.forward_with_state(z1_c, gl1, None, tip_x_norm=tx1_arg, heard_sound=hs1_pol)
                        q_next = critic.target_min_q(z1_c, gl1, a1_c, heard_sound=hs1)
                        y_tgt = rew0 + cfg.critic.gamma * q_next
                    loss_c = critic.compute_loss(z0_c, gl0, act0, y_tgt, heard_sound=hs0)
                    opt_critic.zero_grad()
                    loss_c.backward()
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), cfg.dyna.grad_clip_norm)
                    opt_critic.step()
                    critic.update_target(cfg.critic.tau)
                    c_sum += float(loss_c.item())
                    c_cnt += 1
            critic_loss_val = c_sum / max(1, c_cnt)

        # 2. Optimize Controller via Differentiable Latent Imagination (+ Real-Env Critic if enabled)
        hi = cfg.dyna.imag_horizon
        si = cfg.dyna.imag_window_stride
        k_hist = cfg.policy.history_warmup_steps if cfg.policy.use_gru else 0
        io0, itx0, ikx0, ikb0, ipa0, ig, ihs0, itd, ild, itsv, itdx = [], [], [], [], [], [], [], [], [], [], []
        ih_obs, ih_tx, ih_g, ih_hs = [], [], [], []
        for e in range(n_ep):
            for t0 in range(k_hist, t_plus_1 - 1 - hi, si):
                o0_r = replay["obs"][e, t0]
                io0.append((o0_r - obs_mean) / obs_std)
                itx0.append(o0_r[lo.tip_x_rel] / x_scale)
                ikx0.append(o0_r[lo.local_key_x_rel] / x_scale)
                ikb0.append(o0_r[lo.local_key_is_black])
                ipa0.append(replay["actions"][e, t0 - 1] if t0 > 0 else np.zeros(env.act_dim, dtype=np.float32))
                ig.append(replay["goals"][e, t0 : t0 + hi])
                ihs0.append(replay["heard_sounds"][e, t0])
                itd.append(replay["target_depths"][e, t0 : t0 + hi])
                ild.append(replay["onset_lead"][e, t0 : t0 + hi])
                itsv.append(replay["target_strike_vel"][e, t0 : t0 + hi])
                itdx.append(replay["target_dx"][e, t0 : t0 + hi])
                if k_hist > 0:
                    h_raw = replay["obs"][e, t0 - k_hist : t0]
                    ih_obs.append((h_raw - obs_mean) / obs_std)
                    ih_tx.append(h_raw[:, lo.tip_x_rel] / x_scale)
                    ih_g.append(replay["goals"][e, t0 - k_hist : t0])
                    ih_hs.append(replay["heard_sounds"][e, t0 - k_hist : t0])

        tensors = [
            torch.from_numpy(np.stack(io0, axis=0).astype(np.float32)),
            torch.from_numpy(np.stack(itx0, axis=0).astype(np.float32)),
            torch.from_numpy(np.stack(ikx0, axis=0).astype(np.float32)),
            torch.from_numpy(np.stack(ikb0, axis=0).astype(np.float32)),
            torch.from_numpy(np.stack(ipa0, axis=0).astype(np.float32)),
            torch.from_numpy(np.stack(ig, axis=0).astype(np.float32)),
            torch.from_numpy(np.stack(ihs0, axis=0).astype(np.float32)),
            torch.from_numpy(np.stack(itd, axis=0).astype(np.float32)),
            torch.from_numpy(np.stack(ild, axis=0).astype(np.float32)),
            torch.from_numpy(np.stack(itsv, axis=0).astype(np.float32)),
            torch.from_numpy(np.stack(itdx, axis=0).astype(np.float32)),
        ]
        if k_hist > 0:
            tensors.append(torch.from_numpy(np.stack(ih_obs, axis=0).astype(np.float32)))
            tensors.append(torch.from_numpy(np.stack(ih_tx, axis=0).astype(np.float32)))
            tensors.append(torch.from_numpy(np.stack(ih_g, axis=0).astype(np.float32)))
            tensors.append(torch.from_numpy(np.stack(ih_hs, axis=0).astype(np.float32)))

        imag_ds = TensorDataset(*tensors)
        imag_loader = DataLoader(imag_ds, batch_size=cfg.dyna.imag_batch_size, shuffle=True, drop_last=True)

        wm.eval()
        for p in wm.parameters():
            p.requires_grad = False
        if critic is not None:
            critic.eval()
            for p in critic.parameters():
                p.requires_grad = False
        policy.train()
        agg_im: dict[str, float] = {}
        n_im = 0
        use_critic_for_actor = (
            critic is not None and cfg.critic.w_policy_q > 0.0 and r > cfg.critic.warmup_rounds
        )
        for _ in range(cfg.dyna.imag_epochs_per_round):
            for batch in imag_loader:
                batch_dev = [x.to(dev) for x in batch]
                o0, tx0, kx0, kb0, pa0, gs, hs0, td, ld, tsv, tdx = batch_dev[:11]
                h_obs = batch_dev[11] if k_hist > 0 else None
                h_tx = batch_dev[12] if k_hist > 0 else None
                h_g = batch_dev[13] if k_hist > 0 else None
                h_hs = batch_dev[14] if k_hist > 0 else None
                loss, st = compute_imagination_loss(
                    wm, policy, o0, gs, td, ld, tsv, tdx, cfg.imag_loss,
                    prev_act0=pa0, hist_obs_norm=h_obs, hist_goals=h_g,
                    key_rel_x_scale_m=x_scale, tip_x_norm0=tx0, hist_tip_x_norm=h_tx,
                    rest_act_norm=rest_act_norm_t,
                    heard0=hs0, hist_heard=h_hs,
                    local_key_x_norm0=kx0, local_key_is_black0=kb0,
                    critic=critic if use_critic_for_actor else None,
                    w_policy_q=cfg.critic.w_policy_q if use_critic_for_actor else 0.0,
                    key_on_threshold=env_cfg.keyboard.key_on_threshold,
                )
                opt_pol.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.dyna.grad_clip_norm)
                opt_pol.step()
                for k, v in st.items():
                    agg_im[k] = agg_im.get(k, 0.0) + v
                n_im += 1
        for p in wm.parameters():
            p.requires_grad = True
        for p in wm.target_encoder.parameters():
            p.requires_grad = False
        if critic is not None:
            for p in critic.parameters():
                p.requires_grad = True
            for m in (critic.target_goal_proj, critic.target_heard_proj, critic.target_q1, critic.target_q2):
                if m is not None:
                    for p in m.parameters():
                        p.requires_grad = False

        im_m = {k: round(v / max(1, n_im), 4) for k, v in agg_im.items()}
        q_str = f" q_loss={critic_loss_val:.3f} q={im_m.get('q_val', 0.0):.2f}" if critic is not None else ""
        rew_str = f" r_mean={float(batch_data['rewards'].mean()):.3f}" if cfg.listening_reward_config_path else ""
        print(
            f"  round {r:02d}/{cfg.dyna.rounds} | wm={wm_loss_val:.3f} hs={hs_loss_val:.4f}{q_str}{rew_str} "
            f"imag={im_m['total']:.3f} (hit={im_m['hit']:.3f} wrong={im_m['wrong']:.3f} "
            f"svel={im_m['svel']:.3f} col={im_m['col']:.3f})"
        )

        if r % cfg.dyna.eval_every_rounds == 0 or r == cfg.dyna.rounds:
            wm_eval = build_world_model(wm_cfg.model, env.obs_layout, env.act_dim, env_cfg.keyboard.local_key_window)
            wm_eval.load_state_dict({k: v.detach().cpu() for k, v in wm.state_dict().items()})
            wm_eval.eval()
            pol_eval = GoalConditionedTokenController(cfg.policy, wm_cfg.model.d_token)
            pol_eval.load_state_dict({k: v.detach().cpu() for k, v in policy.state_dict().items()})
            pol_eval.eval()

            eval_steps_per_ep = int(round(eval_cfg.episode_duration_sec * env.control_hz))
            tracker = ObsAcousticTracker(env_cfg, lo) if pol_eval.use_heard_sound else None
            eval_state: dict[str, Any] = {"step": 0, "hidden": None}

            @torch.no_grad()
            def _act_fn(obs_np: np.ndarray, goal_np: np.ndarray) -> np.ndarray:
                if eval_state["step"] % eval_steps_per_ep == 0:
                    eval_state["hidden"] = pol_eval.init_hidden(1, torch.device("cpu"))
                    if tracker is not None:
                        tracker.reset()
                on = torch.from_numpy(((obs_np - obs_mean) / obs_std).astype(np.float32)).unsqueeze(0)
                gt = torch.from_numpy(goal_np.astype(np.float32)).unsqueeze(0)
                hs_t = (
                    torch.from_numpy(tracker.step_and_encode(obs_np)).unsqueeze(0)
                    if tracker is not None
                    else None
                )
                z_e = wm_eval.encode(on)
                tx_n = (
                    torch.from_numpy((obs_np[lo.tip_x_rel] / x_scale).astype(np.float32)).unsqueeze(0)
                    if pol_eval.use_pairwise_geom
                    else None
                )
                act_t, next_h = pol_eval.forward_with_state(
                    z_e, gt, eval_state["hidden"], tip_x_norm=tx_n, heard_sound=hs_t
                )
                eval_state["hidden"] = next_h
                eval_state["step"] += 1
                return act_t.squeeze(0).numpy()

            ev_rep = evaluate_controller(_act_fn, eval_cfg)
            ov = ev_rep["overall"]
            print(
                f"    [EVAL r{r:02d}] FrameF1={ov['frame_f1']:.4f} OnsetF1={ov['onset_f1_50ms']:.4f} "
                f"NoteOffF1={ov['note_offset_f1']:.4f} VelMAE={ov['vel_mae']:.3f} VelCorr={ov['vel_corr']:.3f} "
                f"Sep={ov['min_tip_sep_mean_mm']:.1f}mm Cross={ov['crossing_rate']*100:.2f}% lr_s={lr_scale:.2f}"
            )
            song_rep: dict[str, Any] = {}
            if song_eval_cfg is not None:
                song_tracker = ObsAcousticTracker(env_cfg, lo) if pol_eval.use_heard_sound else None
                song_state: dict[str, Any] = {"hidden": None}

                def _song_reset() -> None:
                    song_state["hidden"] = pol_eval.init_hidden(1, torch.device("cpu"))
                    if song_tracker is not None:
                        song_tracker.reset()

                @torch.no_grad()
                def _song_act_fn(obs_np: np.ndarray, goal_np: np.ndarray) -> np.ndarray:
                    if song_state["hidden"] is None:
                        song_state["hidden"] = pol_eval.init_hidden(1, torch.device("cpu"))
                    on = torch.from_numpy(((obs_np - obs_mean) / obs_std).astype(np.float32)).unsqueeze(0)
                    gt = torch.from_numpy(goal_np.astype(np.float32)).unsqueeze(0)
                    hs_t = (
                        torch.from_numpy(song_tracker.step_and_encode(obs_np)).unsqueeze(0)
                        if song_tracker is not None
                        else None
                    )
                    z_e = wm_eval.encode(on)
                    tx_n = (
                        torch.from_numpy((obs_np[lo.tip_x_rel] / x_scale).astype(np.float32)).unsqueeze(0)
                        if pol_eval.use_pairwise_geom
                        else None
                    )
                    act_t, song_state["hidden"] = pol_eval.forward_with_state(
                        z_e, gt, song_state["hidden"], tip_x_norm=tx_n, heard_sound=hs_t
                    )
                    return act_t.squeeze(0).numpy()

                song_rep = evaluate_controller_on_songs(_song_act_fn, song_eval_cfg, on_episode_reset=_song_reset)
                sov = song_rep["overall"]
                print(
                    f"    [SONG r{r:02d}] FrameF1={sov['frame_f1']:.4f} OnsetF1={sov['onset_f1_50ms']:.4f} "
                    f"NoteOff={sov['note_offset_f1']:.4f} Rec={sov['matched_recall']:.3f} "
                    f"Extra={sov['extra_onset_ratio']:.3f} Cross={sov['crossing_rate']*100:.2f}% "
                    f"Ent={sov['finger_entropy_norm']:.3f} Act={sov['active_fingers']:.1f}/5"
                )

            prim_score = 0.5 * (float(ov["frame_f1"]) + float(ov["onset_f1_50ms"]))
            if song_rep:
                sov = song_rep["overall"]
                song_score = 0.5 * (float(sov["frame_f1"]) + float(sov["onset_f1_50ms"]))
                w_s = float(np.clip(cfg.dyna.best_eval_song_weight, 0.0, 1.0))
                comp_score = (1.0 - w_s) * prim_score + w_s * song_score
            else:
                comp_score = prim_score

            entry = {"round": r, "eval": ev_rep, "song_eval": song_rep, "composite_score": round(comp_score, 4)}
            eval_history.append(entry)
            if cfg.dyna.select_best_checkpoint and comp_score > best_score:
                best_score = comp_score
                best_round = r
                best_eval_entry = entry
                crit_cpu = {k: v.detach().cpu().clone() for k, v in critic.state_dict().items()} if critic is not None else None
                best_payload = _build_payload(
                    {k: v.detach().cpu().clone() for k, v in wm.state_dict().items()},
                    {k: v.detach().cpu().clone() for k, v in policy.state_dict().items()},
                    crit_cpu,
                )
                torch.save(best_payload, out_dir / "controller_best.pt")
                print(f"    [BEST r{r:02d}] score={best_score:.4f} -> saved controller_best.pt")

    train_sec = round(time.perf_counter() - t_start, 2)

    mpc_eval_report: dict[str, Any] = {}
    if cfg.mpc.enabled and critic is not None:
        wm_eval = build_world_model(wm_cfg.model, env.obs_layout, env.act_dim, env_cfg.keyboard.local_key_window)
        wm_eval.load_state_dict({k: v.detach().cpu() for k, v in wm.state_dict().items()})
        wm_eval.eval()
        pol_eval = GoalConditionedTokenController(cfg.policy, wm_cfg.model.d_token)
        pol_eval.load_state_dict({k: v.detach().cpu() for k, v in policy.state_dict().items()})
        pol_eval.eval()
        crit_eval = TwinQLatentCritic(wm_cfg.model.d_token, cfg.policy.goal_dim, env.act_dim, cfg.critic)
        crit_eval.load_state_dict({k: v.detach().cpu() for k, v in critic.state_dict().items()})
        crit_eval.eval()

        planner = LatentMPCPlanner(wm_eval, pol_eval, crit_eval, cfg.mpc, env_cfg.goal_horizon.key_rel_x_scale_m)
        eval_steps_per_ep = int(round(eval_cfg.episode_duration_sec * env.control_hz))
        mpc_state: dict[str, Any] = {"step": 0, "hidden": None, "prev_act": None}

        @torch.no_grad()
        def _mpc_act_fn(obs_np: np.ndarray, goal_np: np.ndarray) -> np.ndarray:
            if mpc_state["step"] % eval_steps_per_ep == 0:
                mpc_state["hidden"] = pol_eval.init_hidden(1, torch.device("cpu"))
                mpc_state["prev_act"] = None
            on = torch.from_numpy(((obs_np - obs_mean) / obs_std).astype(np.float32)).unsqueeze(0)
            gt = torch.from_numpy(goal_np.astype(np.float32)).unsqueeze(0)
            z_e = wm_eval.encode(on)
            tx_n = (
                torch.from_numpy((obs_np[env.obs_layout.tip_x_rel] / env_cfg.goal_horizon.key_rel_x_scale_m).astype(np.float32)).unsqueeze(0)
                if pol_eval.use_pairwise_geom
                else None
            )
            act_t, next_h = planner.plan_step(z_e, gt, mpc_state["hidden"], tx_n, mpc_state["prev_act"])
            mpc_state["hidden"] = next_h
            mpc_state["prev_act"] = act_t
            mpc_state["step"] += 1
            return act_t.squeeze(0).numpy()

        mpc_eval_report = evaluate_controller(_mpc_act_fn, eval_cfg)
        ov_m = mpc_eval_report["overall"]
        print(
            f"    [EVAL MPC N={cfg.mpc.n_candidates} H={cfg.mpc.horizon}] "
            f"FrameF1={ov_m['frame_f1']:.4f} OnsetF1={ov_m['onset_f1_50ms']:.4f} "
            f"NoteOffF1={ov_m['note_offset_f1']:.4f} Extra={ov_m['extra_onset_ratio']:.2f} "
            f"VelMAE={ov_m['vel_mae']:.3f} VelCorr={ov_m['vel_corr']:.3f} Cross={ov_m['crossing_rate']*100:.2f}%"
        )

    last_payload = _build_payload(
        wm.state_dict(),
        policy.state_dict(),
        critic.state_dict() if critic is not None else None,
    )
    torch.save(last_payload, out_dir / "controller_last.pt")
    if cfg.dyna.select_best_checkpoint and best_payload is not None:
        torch.save(best_payload, out_dir / "controller.pt")
        chosen_entry = best_eval_entry
    else:
        torch.save(last_payload, out_dir / "controller.pt")
        chosen_entry = eval_history[-1] if eval_history else None

    report = {
        "exp_name": cfg.exp_name,
        "train_sec": train_sec,
        "selected_round": best_round if (cfg.dyna.select_best_checkpoint and best_payload is not None) else cfg.dyna.rounds,
        "best_score": round(best_score, 4) if best_payload is not None else None,
        "final_eval": chosen_entry["eval"] if chosen_entry else {},
        "final_song_eval": chosen_entry.get("song_eval", {}) if chosen_entry else {},
        "last_eval": eval_history[-1]["eval"] if eval_history else {},
        "last_song_eval": eval_history[-1].get("song_eval", {}) if eval_history else {},
        "mpc_eval": mpc_eval_report,
        "eval_history": eval_history,
    }
    with (out_dir / "eval_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"[{cfg.exp_name}] finished in {train_sec}s -> {out_dir / 'eval_report.json'}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage B Embodied Controller via Latent Imagination.")
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    cfg = load_controller_config(args.config)
    train_controller(cfg)


if __name__ == "__main__":
    main()
