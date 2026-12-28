"""Diagnostic Experiments D1-D6 from docs/RESEARCH_BOTTLENECKS.md.

Tests every core hypothesis quantitatively against the current 88-key checkpoint
(default: checkpoints/piano_88key_jepa_rl.pt, bio22 INTACT-Zero v4):
  - D1: Imagination vs Reality rollout gap (depth MAE, contact-boundary, hysteresis averaging, probe vs dynamics error)
  - D2: Extra-onset taxonomy across representative pieces (retrigger, timing, neighbor, tail, other)
  - D3: Actuator step-to-note-on & release latency per finger (white & black keys)
  - D4: Coordinate frame mismatch rate: center_idx(wx_real) != center_idx(wx_imag) & |dx_cmd - dx_real|
  - D5: Inverse dynamics I_eta decodability: frozen I_eta vs fresh k=1 (mixed/consistent EMA) vs k=4 multi-step intent
  - D6: Intent distribution shift: ||Delta_z_goal|| vs ||Delta_z_phys||, Mahalanobis & k-NN OOD %, encoder drift

Outputs JSON report to checkpoints/diagnostics_88key.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from jepa_performer.instruments.piano_88key.env import LOCAL_KEY_WINDOW, NOTE_OFF_DEPTH, NOTE_ON_DEPTH, Piano88KeyEnv
from jepa_performer.instruments.piano_88key.hands import (
    SLICE_LOCAL_DEPTHS,
    decode_policy_action_22,
)
from jepa_performer.instruments.piano_88key.hanon import (
    KEY88_XS,
    PerformanceTracker88,
    build_full_repertoire,
)
from jepa_performer.instruments.piano_88key.scene_builder import KEY88_DEFS, MIDI_TO_KEY88, WHITE_PITCH
from jepa_performer.jepa.eval_88 import JEPARL88InferencePolicy, _anchor_wrist_x
from jepa_performer.jepa.intact_zero_88 import (
    collect_self_supervised_babbling,
    select_best_device,
)

DIAG_PIECES = [
    "hanon_01", "hanon_08", "hanon_16", "hanon_18",
    "hanon_16_fsharp", "hanon_18_eb", "zs_triads_c", "zs_chords_d", "zs_melody_chords",
]


def _extract_local_depths(depths_88: np.ndarray, wrist_x: float) -> np.ndarray:
    center_idx = int(np.argmin(np.abs(KEY88_XS - wrist_x)))
    half = LOCAL_KEY_WINDOW // 2
    out = np.zeros(LOCAL_KEY_WINDOW, dtype=np.float32)
    for j in range(LOCAL_KEY_WINDOW):
        ki = center_idx - half + j
        if 0 <= ki < 88:
            out[j] = depths_88[ki]
    return out


def _snapshot_env(env: Piano88KeyEnv) -> dict[str, Any]:
    return {
        "qpos": env.data.qpos.copy(),
        "qvel": env.data.qvel.copy(),
        "ctrl": env.data.ctrl.copy(),
        "time": float(env.data.time),
        "pressed": env._key_pressed.copy(),
        "peak_vel": env._key_peak_vel.copy(),
        "forces": env._last_finger_forces.copy(),
    }


def _restore_env(env: Piano88KeyEnv, snap: dict[str, Any]) -> None:
    env.data.qpos[:] = snap["qpos"]
    env.data.qvel[:] = snap["qvel"]
    env.data.ctrl[:] = snap["ctrl"]
    env.data.time = snap["time"]
    env._key_pressed[:] = snap["pressed"]
    env._key_peak_vel[:] = snap["peak_vel"]
    env._last_finger_forces[:] = snap["forces"]
    mujoco.mj_forward(env.model, env.data)


def run_d3_actuator_latency(hand_type: str = "bio22") -> dict[str, Any]:
    """D3: Measure pure physics step response latency (command -> contact -> note_on -> release) per finger."""
    env = Piano88KeyEnv(control_hz=50.0, hand_type=hand_type)
    rest = env.get_rest_action()

    # White key E4 (MIDI 64), Black key F#4 (MIDI 66)
    test_keys = [("white_E4", 64, -0.48, 0.0), ("black_F#4", 66, 0.95, 0.50)]
    results: dict[str, Any] = {}

    for label, midi, wy_norm, wz_norm in test_keys:
        kdef = MIDI_TO_KEY88[midi]
        per_finger = {}
        for fi in range(5):
            # Step 1: Compute exact kinematic wrist_x alignment in hover (zero collision artifacts)
            env.reset(initial_wrist_x=kdef.x)
            hover_raw = np.zeros(env.spec.act_dim, dtype=np.float32)
            hover_raw[1] = wy_norm
            hover_raw[2] = wz_norm
            if fi == 0:
                hover_raw[6] = -0.35
                hover_raw[8] = -0.65
            else:
                base = 10 + 3 * (fi - 1)
                hover_raw[base + 1] = -0.70

            ctrl_h = decode_policy_action_22(hover_raw, kdef.x, rest)
            env.data.qpos[env._wrist_qpos_adr[0]] = kdef.x
            env.data.qpos[env._wrist_qpos_adr[1]] = ctrl_h[1]
            env.data.qpos[env._wrist_qpos_adr[2]] = ctrl_h[2]
            for idx, adr in enumerate(env._finger_qpos_adr):
                env.data.qpos[adr] = ctrl_h[5 + idx]
            mujoco.mj_forward(env.model, env.data)
            target_wx = float(np.clip(kdef.x + (kdef.x - float(env.get_tip_positions()[fi, 0])), -0.58, 0.58))
            ctrl_h[0] = target_wx
            env.reset(initial_wrist_x=target_wx)
            env.data.qpos[env._wrist_qpos_adr[1]] = ctrl_h[1]
            env.data.qpos[env._wrist_qpos_adr[2]] = ctrl_h[2]
            for idx, adr in enumerate(env._finger_qpos_adr):
                env.data.qpos[adr] = ctrl_h[5 + idx]
            env.data.ctrl[:] = ctrl_h
            mujoco.mj_forward(env.model, env.data)
            for _ in range(10):
                env.step(ctrl_h)

            # Now issue full strike step command & measure sub-step (2ms) timings!
            strike_raw = hover_raw.copy()
            if fi == 0:
                strike_raw[6] = 1.0
                strike_raw[8] = 1.0
                strike_raw[9] = 0.25
            else:
                base = 10 + 3 * (fi - 1)
                strike_raw[base + 1] = 1.0
                strike_raw[base + 2] = 0.15

            ctrl_strike = decode_policy_action_22(strike_raw, target_wx, rest)
            env.data.ctrl[:] = ctrl_strike
            t0 = float(env.data.time)
            t_contact_ms = None
            t_note_on_ms = None
            note_on_vel = None
            peak_depth = 0.0
            t_peak_ms = 0.0
            k_idx = kdef.index

            for _ in range(150):  # 300 ms at 2ms physics dt
                mujoco.mj_step(env.model, env.data)
                dt_ms = (float(env.data.time) - t0) * 1000.0
                d = float(env._get_key_depths()[k_idx])
                if t_contact_ms is None and d > 0.02:
                    t_contact_ms = round(dt_ms, 1)
                if d > peak_depth:
                    peak_depth = d
                    t_peak_ms = round(dt_ms, 1)
                evs: list[Any] = []
                env._detect_substep_events(evs)
                for ev in evs:
                    if ev.type == "note_on" and ev.midi == midi and t_note_on_ms is None:
                        t_note_on_ms = round(dt_ms, 1)
                        note_on_vel = round(float(ev.velocity), 3)

            # Release step: return to hover and measure time until note_off (depth <= NOTE_OFF_DEPTH)
            ctrl_rel = decode_policy_action_22(hover_raw, target_wx, rest)
            env.data.ctrl[:] = ctrl_rel
            t_rel0 = float(env.data.time)
            t_note_off_ms = None
            if peak_depth >= NOTE_ON_DEPTH:
                for _ in range(150):
                    mujoco.mj_step(env.model, env.data)
                    dt_ms = (float(env.data.time) - t_rel0) * 1000.0
                    evs = []
                    env._detect_substep_events(evs)
                    for ev in evs:
                        if ev.type == "note_off" and ev.midi == midi and t_note_off_ms is None:
                            t_note_off_ms = round(dt_ms, 1)
                            break
                    if t_note_off_ms is not None:
                        break

            per_finger[f"f{fi}"] = {
                "t_contact_ms": t_contact_ms,
                "t_note_on_ms": t_note_on_ms,
                "t_peak_ms": t_peak_ms,
                "peak_depth": round(peak_depth, 3),
                "note_on_vel": note_on_vel,
                "t_note_off_ms": t_note_off_ms,
            }
        results[label] = per_finger

    # Compute summary averages over successful strikes
    white_on = [v["t_note_on_ms"] for v in results["white_E4"].values() if v["t_note_on_ms"] is not None]
    black_on = [v["t_note_on_ms"] for v in results["black_F#4"].values() if v["t_note_on_ms"] is not None]
    all_off = [
        v["t_note_off_ms"]
        for grp in results.values()
        for v in grp.values()
        if v["t_note_off_ms"] is not None
    ]
    results["summary"] = {
        "white_mean_note_on_ms": round(float(np.mean(white_on)), 1) if white_on else None,
        "black_mean_note_on_ms": round(float(np.mean(black_on)), 1) if black_on else None,
        "white_hit_fingers": len(white_on),
        "black_hit_fingers": len(black_on),
        "mean_note_off_ms": round(float(np.mean(all_off)), 1) if all_off else None,
    }
    return results


@torch.no_grad()
def collect_rollouts_with_snapshots(
    policy: JEPARL88InferencePolicy,
    env: Piano88KeyEnv,
    piece_ids: list[str],
    snapshot_stride: int = 8,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Run nominal rollouts across diagnostic pieces, collecting D2 metrics, snapshots, and raw transition data."""
    rep = build_full_repertoire(n_bars_asc=4)
    rest = env.get_rest_action()
    model = policy.model
    obs_mean = policy.obs_mean
    obs_std = policy.obs_std

    d2_pieces: dict[str, Any] = {}
    snapshots: list[dict[str, Any]] = []

    all_obs, all_nobs, all_act, all_sf = [], [], [], []
    all_z_enc, all_z_tgt, all_z_next_tgt, all_dz_goal = [], [], [], []
    all_group: list[str] = []
    ep_starts, ep_lengths = [], []
    cursor = 0

    for pid in piece_ids:
        piece = rep[pid]
        init_wx = _anchor_wrist_x(piece)
        obs = env.reset(initial_wrist_x=init_wx)
        tracker = PerformanceTracker88(piece=piece, bpm=piece.default_bpm)
        tracker.reset()
        T = int(piece.duration_seconds(piece.default_bpm) * 50.0) + 10

        grp = "p2_chords" if "chords" in pid or "triads" in pid else (
            "p2_black" if "fsharp" in pid or "_eb" in pid else "c_hanon"
        )

        ep_obs, ep_nobs, ep_act, ep_sf = [], [], [], []
        ep_wx, ep_depths88, ep_snaps = [], [], []
        for step in range(T):
            t_sec = float(env.data.time)
            wx = float(env.get_wrist_qpos()[0])
            tips = env.get_tip_positions()
            sf = piece.get_egocentric_score_features(t_sec, piece.default_bpm, wx, tips[:, 0])

            if step % snapshot_stride == 0 and step + 8 < T:
                ep_snaps.append((step, _snapshot_env(env)))

            obs_norm = (obs - obs_mean) / obs_std
            obs_t = torch.from_numpy(obs_norm).unsqueeze(0)
            sf_t = torch.from_numpy(sf).unsqueeze(0)
            z_e = model.encoder(obs_t)
            z_tg = model.target_encoder(obs_t)
            raw_act_t, dz_g = model.act_from_latent(z_e, sf_t)
            raw_a = raw_act_t.squeeze(0).numpy()

            ctrl = decode_policy_action_22(raw_a, wx, rest)
            res = env.step(ctrl)
            tracker.update(
                res.time, res.active_pressed, res.note_events,
                wrist_x=wx, finger_forces=res.finger_forces, compute_summary=False,
            )

            nobs_norm = (res.obs - obs_mean) / obs_std
            z_ntg = model.target_encoder(torch.from_numpy(nobs_norm).unsqueeze(0))

            ep_obs.append(obs.copy())
            ep_nobs.append(res.obs.copy())
            ep_act.append(raw_a.copy())
            ep_sf.append(sf.copy())
            ep_wx.append(wx)
            ep_depths88.append(res.key_depths.copy())

            all_z_enc.append(z_e.squeeze(0).numpy())
            all_z_tgt.append(z_tg.squeeze(0).numpy())
            all_z_next_tgt.append(z_ntg.squeeze(0).numpy())
            all_dz_goal.append(dz_g.squeeze(0).numpy())
            all_group.append(grp)
            obs = res.obs

        for step, snap in ep_snaps:
            snapshots.append({
                "pid": pid,
                "grp": grp,
                "step": step,
                "snap": snap,
                "obs_0": ep_obs[step],
                "sf_seq_real": np.stack(ep_sf[step : step + 8], axis=0),
                "wx_real_seq": np.array(ep_wx[step : step + 8], dtype=np.float32),
                "depths88_real_seq": np.stack(ep_depths88[step : step + 8], axis=0),
            })

        L = len(ep_obs)
        ep_starts.append(cursor)
        ep_lengths.append(L)
        cursor += L
        all_obs.append(np.stack(ep_obs, axis=0))
        all_nobs.append(np.stack(ep_nobs, axis=0))
        all_act.append(np.stack(ep_act, axis=0))
        all_sf.append(np.stack(ep_sf, axis=0))
        d2_pieces[pid] = tracker.summary()

    rollout_data = {
        "obs": np.concatenate(all_obs, axis=0),
        "next_obs": np.concatenate(all_nobs, axis=0),
        "actions": np.concatenate(all_act, axis=0),
        "score_feats": np.concatenate(all_sf, axis=0),
        "z_enc": np.stack(all_z_enc, axis=0),
        "z_tgt": np.stack(all_z_tgt, axis=0),
        "z_next_tgt": np.stack(all_z_next_tgt, axis=0),
        "dz_goal": np.stack(all_dz_goal, axis=0),
        "group": np.array(all_group),
        "ep_starts": np.array(ep_starts, dtype=np.int32),
        "ep_lengths": np.array(ep_lengths, dtype=np.int32),
    }
    return d2_pieces, snapshots, rollout_data


@torch.no_grad()
def run_d1_and_d4(
    policy: JEPARL88InferencePolicy,
    env: Piano88KeyEnv,
    snapshots: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """D1: Imagination vs Reality error per horizon h=1..8.
    D4: center_idx(wx_real[h]) != center_idx(wx_imag[h]) frame mismatch rate!
    """
    model = policy.model
    obs_mean = policy.obs_mean
    obs_std = policy.obs_std
    rest = env.get_rest_action()
    H = 8

    # Per-horizon accumulators
    err_all = [[] for _ in range(H)]
    err_contact = [[] for _ in range(H)]
    err_probe_oracle = [[] for _ in range(H)]
    err_big_move = [[] for _ in range(H)]
    imag_hyst_cnt = [0] * H
    real_hyst_cnt = [0] * H
    tp_h, fp_h, fn_h = [0] * H, [0] * H, [0] * H
    tot_frames = [0] * H

    # D4 accumulators (real vs imagined-actual & real vs cmd-cum)
    mismatch_actual_all = [0] * H
    mismatch_cmd_all = [0] * H
    mismatch_by_grp: dict[str, list[int]] = {"c_hanon": [0] * H, "p2_black": [0] * H, "p2_chords": [0] * H}
    cnt_by_grp: dict[str, int] = {"c_hanon": 0, "p2_black": 0, "p2_chords": 0}
    wx_err_cmd_mm = [[] for _ in range(H)]
    wx_drift_real_mm = [[] for _ in range(H)]
    wx_cmd_vs_imag_actual_mm = [[] for _ in range(H)]

    for item in snapshots:
        grp = item["grp"]
        cnt_by_grp[grp] += 1
        obs_0_norm = (item["obs_0"] - obs_mean) / obs_std
        z = model.encoder(torch.from_numpy(obs_0_norm).unsqueeze(0))
        sf_seq = item["sf_seq_real"]
        wx_real_seq = item["wx_real_seq"]
        wx_0 = float(wx_real_seq[0])

        # 1) Model's imagination rollout (exact same path as compute_imagination_loss!)
        imag_acts = []
        imag_d_seq = []
        for h in range(H):
            a_h, _ = model.act_from_latent(z, torch.from_numpy(sf_seq[h]).unsqueeze(0))
            z = model.predictor.step(z, a_h)
            d_h, _v_h, _tx_h = model.predict_probes(z)
            imag_acts.append(a_h.squeeze(0).numpy())
            imag_d_seq.append(d_h.squeeze(0).numpy())

        # 2) Replay the EXACT imagined actions into MuJoCo from snap
        _restore_env(env, item["snap"])
        wx_cmd = wx_0
        for h in range(H):
            wx_before = float(env.get_wrist_qpos()[0])
            raw_a = imag_acts[h]
            wx_cmd = float(np.clip(wx_cmd + raw_a[0] * 0.022, -0.60, 0.60))
            ctrl = decode_policy_action_22(raw_a, wx_before, rest)
            res = env.step(ctrl)
            wx_after = float(env.get_wrist_qpos()[0])

            # Probe oracle on TRUE next state (separates probe error from dynamics error!)
            nobs_norm = (res.obs - obs_mean) / obs_std
            z_true = model.encoder(torch.from_numpy(nobs_norm).unsqueeze(0))
            d_oracle, _, _ = model.predict_probes(z_true)
            d_oracle_np = d_oracle.squeeze(0).numpy()

            d_real = res.obs[SLICE_LOCAL_DEPTHS]
            d_hat = imag_d_seq[h]
            abs_e = np.abs(d_hat - d_real)

            err_all[h].append(float(abs_e.mean()))
            err_probe_oracle[h].append(float(np.abs(d_oracle_np - d_real).mean()))

            contact_mask = (d_real > 0.05) | (d_hat > 0.05)
            if contact_mask.any():
                err_contact[h].append(float(abs_e[contact_mask].mean()))

            if abs(wx_after - wx_0) > 0.010:
                err_big_move[h].append(float(abs_e.mean()))

            imag_hyst_cnt[h] += int(np.sum((d_hat >= NOTE_OFF_DEPTH) & (d_hat <= NOTE_ON_DEPTH)))
            real_hyst_cnt[h] += int(np.sum((d_real >= NOTE_OFF_DEPTH) & (d_real <= NOTE_ON_DEPTH)))

            p_bin = d_hat >= NOTE_ON_DEPTH
            r_bin = d_real >= NOTE_ON_DEPTH
            tp_h[h] += int(np.sum(p_bin & r_bin))
            fp_h[h] += int(np.sum(p_bin & (~r_bin)))
            fn_h[h] += int(np.sum((~p_bin) & r_bin))
            tot_frames[h] += int(LOCAL_KEY_WINDOW)

            # D4: center_idx mismatch checks
            c_real = int(np.argmin(np.abs(KEY88_XS - float(wx_real_seq[h]))))
            c_imag_actual = int(np.argmin(np.abs(KEY88_XS - wx_after)))
            c_imag_cmd = int(np.argmin(np.abs(KEY88_XS - wx_cmd)))
            if c_real != c_imag_actual:
                mismatch_actual_all[h] += 1
                mismatch_by_grp[grp][h] += 1
            if c_real != c_imag_cmd:
                mismatch_cmd_all[h] += 1

            wx_err_cmd_mm[h].append(abs(wx_cmd - float(wx_real_seq[h])) * 1000.0)
            wx_drift_real_mm[h].append(abs(wx_after - float(wx_real_seq[h])) * 1000.0)
            wx_cmd_vs_imag_actual_mm[h].append(abs(wx_cmd - wx_after) * 1000.0)

    n_s = max(1, len(snapshots))
    d1_by_h = []
    d4_by_h = []
    for h in range(H):
        prec = tp_h[h] / (tp_h[h] + fp_h[h]) if (tp_h[h] + fp_h[h]) else 1.0
        rec = tp_h[h] / (tp_h[h] + fn_h[h]) if (tp_h[h] + fn_h[h]) else 1.0
        pf1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        d1_by_h.append({
            "h": h + 1,
            "dt_ms": (h + 1) * 20,
            "depth_mae_all": round(float(np.mean(err_all[h])), 5),
            "depth_mae_contact": round(float(np.mean(err_contact[h])), 5) if err_contact[h] else 0.0,
            "depth_mae_big_move": round(float(np.mean(err_big_move[h])), 5) if err_big_move[h] else 0.0,
            "probe_oracle_mae": round(float(np.mean(err_probe_oracle[h])), 5),
            "pressed_f1": round(pf1, 4),
            "imag_hyst_pct": round(100.0 * imag_hyst_cnt[h] / max(1, tot_frames[h]), 3),
            "real_hyst_pct": round(100.0 * real_hyst_cnt[h] / max(1, tot_frames[h]), 3),
        })
        d4_by_h.append({
            "h": h + 1,
            "dt_ms": (h + 1) * 20,
            "mismatch_actual_pct": round(100.0 * mismatch_actual_all[h] / n_s, 2),
            "mismatch_cmd_pct": round(100.0 * mismatch_cmd_all[h] / n_s, 2),
            "wx_real_vs_cmd_mm": round(float(np.mean(wx_err_cmd_mm[h])), 2),
            "wx_real_vs_imag_actual_mm": round(float(np.mean(wx_drift_real_mm[h])), 2),
            "wx_cmd_lag_vs_actual_mm": round(float(np.mean(wx_cmd_vs_imag_actual_mm[h])), 2),
        })

    # D4 by piece group at h=4 (80ms) and h=8 (160ms)
    d4_grp = {}
    for g, cnt in cnt_by_grp.items():
        if cnt == 0:
            continue
        d4_grp[g] = {
            "n_snapshots": cnt,
            "mismatch_h4_pct": round(100.0 * mismatch_by_grp[g][3] / cnt, 2),
            "mismatch_h8_pct": round(100.0 * mismatch_by_grp[g][7] / cnt, 2),
        }

    return {"n_snapshots": len(snapshots), "by_horizon": d1_by_h}, {
        "n_snapshots": len(snapshots),
        "by_horizon": d4_by_h,
        "by_group": d4_grp,
    }


def _train_inv_probe(
    z_tr: torch.Tensor, dz_tr: torch.Tensor, a_tr: torch.Tensor,
    z_va: torch.Tensor, dz_va: torch.Tensor, a_va: torch.Tensor,
    device: torch.device, epochs: int = 35,
) -> dict[str, float]:
    out_dim = a_tr.shape[-1]
    in_dim = z_tr.shape[-1] + dz_tr.shape[-1]
    net = nn.Sequential(
        nn.Linear(in_dim, 256), nn.LayerNorm(256), nn.SiLU(),
        nn.Linear(256, 256), nn.LayerNorm(256), nn.SiLU(),
        nn.Linear(256, out_dim), nn.Tanh(),
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(z_tr, dz_tr, a_tr), batch_size=256, shuffle=True)
    for _ in range(epochs):
        net.train()
        for zb, dzb, ab in loader:
            zb, dzb, ab = zb.to(device), dzb.to(device), ab.to(device)
            pred = net(torch.cat([zb, dzb], dim=-1))
            loss = F.smooth_l1_loss(pred, ab)
            opt.zero_grad()
            loss.backward()
            opt.step()

    net.eval()
    with torch.no_grad():
        pv = net(torch.cat([z_va.to(device), dz_va.to(device)], dim=-1)).cpu()
        mae = float((pv - a_va).abs().mean().item())
        ss_res = float(((pv - a_va) ** 2).sum().item())
        ss_tot = float(((a_va - a_va.mean(dim=0, keepdim=True)) ** 2).sum().item())
        r2 = 1.0 - ss_res / max(1e-8, ss_tot)
        # Split R^2 on wrist (0..4) vs fingers (5..21)
        a_va_0 = a_va[:, :22] if a_va.shape[-1] >= 22 else a_va
        pv_0 = pv[:, :22] if pv.shape[-1] >= 22 else pv
        mae_wrist = float((pv_0[:, :5] - a_va_0[:, :5]).abs().mean().item())
        mae_fingers = float((pv_0[:, 5:] - a_va_0[:, 5:]).abs().mean().item())
    return {
        "val_mae": round(mae, 4),
        "val_r2": round(r2, 4),
        "val_mae_wrist": round(mae_wrist, 4),
        "val_mae_fingers": round(mae_fingers, 4),
    }


def run_d5_inverse_decodability(
    policy: JEPARL88InferencePolicy,
    babble: dict[str, np.ndarray],
    rollout: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """D5: Compare frozen I_eta vs fresh k=1 (mixed/consistent EMA) vs k=4 multi-step inverse dynamics."""
    model = policy.model.to(device)
    model.eval()
    obs_mean = policy.obs_mean
    obs_std = policy.obs_std

    def _collect_pairs(data: dict[str, Any], k_max: int = 4) -> dict[str, torch.Tensor]:
        obs_norm = (data["obs"] - obs_mean) / obs_std
        nobs_norm = (data["next_obs"] - obs_mean) / obs_std
        act = data["actions"]
        z_e_list, z_t_list, dz_mix1, dz_ema1, dz_ema4, a0_list, a4_list = [], [], [], [], [], [], []

        with torch.no_grad():
            all_on = torch.from_numpy(obs_norm).to(device)
            all_nn = torch.from_numpy(nobs_norm).to(device)
            ze_all = torch.cat([model.encoder(all_on[i:i+1024]).cpu() for i in range(0, len(all_on), 1024)], dim=0)
            zt_all = torch.cat([model.target_encoder(all_on[i:i+1024]).cpu() for i in range(0, len(all_on), 1024)], dim=0)
            znt_all = torch.cat([model.target_encoder(all_nn[i:i+1024]).cpu() for i in range(0, len(all_nn), 1024)], dim=0)

        for s, l in zip(data["ep_starts"], data["ep_lengths"]):
            si, li = int(s), int(l)
            if li <= k_max:
                continue
            for off in range(0, li - k_max, 2):  # stride 2 for speed & diversity
                idx = si + off
                z_e_list.append(ze_all[idx])
                z_t_list.append(zt_all[idx])
                dz_mix1.append(znt_all[idx] - ze_all[idx])
                dz_ema1.append(zt_all[idx + 1] - zt_all[idx])
                dz_ema4.append(znt_all[idx + k_max - 1] - zt_all[idx])
                a0_list.append(torch.from_numpy(act[idx]))
                a4_list.append(torch.from_numpy(act[idx : idx + k_max].reshape(-1)))

        return {
            "z_e": torch.stack(z_e_list),
            "z_t": torch.stack(z_t_list),
            "dz_mix1": torch.stack(dz_mix1),
            "dz_ema1": torch.stack(dz_ema1),
            "dz_ema4": torch.stack(dz_ema4),
            "a0": torch.stack(a0_list),
            "a4": torch.stack(a4_list),
        }

    def _eval_frozen_i(pairs: dict[str, torch.Tensor]) -> dict[str, float]:
        with torch.no_grad():
            ze = pairs["z_e"].to(device)
            dz = pairs["dz_mix1"].to(device)
            pv = torch.cat([torch.tanh(model.intent_to_action(ze[i:i+1024], dz[i:i+1024])).cpu() for i in range(0, len(ze), 1024)], dim=0)
            a0 = pairs["a0"]
            mae = float((pv - a0).abs().mean().item())
            ss_res = float(((pv - a0) ** 2).sum().item())
            ss_tot = float(((a0 - a0.mean(dim=0, keepdim=True)) ** 2).sum().item())
            return {
                "mae": round(mae, 4),
                "r2": round(1.0 - ss_res / max(1e-8, ss_tot), 4),
                "mae_wrist": round(float((pv[:, :5] - a0[:, :5]).abs().mean().item()), 4),
                "mae_fingers": round(float((pv[:, 5:] - a0[:, 5:]).abs().mean().item()), 4),
            }

    p_bab = _collect_pairs(babble)
    p_rol = _collect_pairs(rollout)
    results: dict[str, Any] = {
        "n_babble_pairs": int(p_bab["a0"].shape[0]),
        "n_rollout_pairs": int(p_rol["a0"].shape[0]),
        "frozen_I_on_babble": _eval_frozen_i(p_bab),
        "frozen_I_on_rollout": _eval_frozen_i(p_rol),
    }

    # Fresh probes on rollout data (80/20 random split)
    N = p_rol["a0"].shape[0]
    perm = torch.randperm(N, generator=torch.Generator().manual_seed(42))
    n_tr = int(0.8 * N)
    tr_i, va_i = perm[:n_tr], perm[n_tr:]

    results["fresh_k1_mixed_enc"] = _train_inv_probe(
        p_rol["z_e"][tr_i], p_rol["dz_mix1"][tr_i], p_rol["a0"][tr_i],
        p_rol["z_e"][va_i], p_rol["dz_mix1"][va_i], p_rol["a0"][va_i], device,
    )
    results["fresh_k1_consistent_ema"] = _train_inv_probe(
        p_rol["z_t"][tr_i], p_rol["dz_ema1"][tr_i], p_rol["a0"][tr_i],
        p_rol["z_t"][va_i], p_rol["dz_ema1"][va_i], p_rol["a0"][va_i], device,
    )
    results["fresh_k4_to_a0"] = _train_inv_probe(
        p_rol["z_t"][tr_i], p_rol["dz_ema4"][tr_i], p_rol["a0"][tr_i],
        p_rol["z_t"][va_i], p_rol["dz_ema4"][va_i], p_rol["a0"][va_i], device,
    )
    results["fresh_k4_to_chunk"] = _train_inv_probe(
        p_rol["z_t"][tr_i], p_rol["dz_ema4"][tr_i], p_rol["a4"][tr_i],
        p_rol["z_t"][va_i], p_rol["dz_ema4"][va_i], p_rol["a4"][va_i], device,
    )

    model.to("cpu")
    return results


def run_d6_intent_shift(
    policy: JEPARL88InferencePolicy,
    babble: dict[str, np.ndarray],
    rollout: dict[str, Any],
) -> dict[str, Any]:
    """D6: Measure distribution shift between G_omega's Delta_z_goal and real Delta_z_phys."""
    model = policy.model
    model.eval()
    obs_mean = policy.obs_mean
    obs_std = policy.obs_std

    with torch.no_grad():
        b_on = torch.from_numpy((babble["obs"] - obs_mean) / obs_std)
        b_nn = torch.from_numpy((babble["next_obs"] - obs_mean) / obs_std)
        b_ze = model.encoder(b_on).numpy()
        b_zt = model.target_encoder(b_on).numpy()
        b_znt = model.target_encoder(b_nn).numpy()

    dz_bab_mix = b_znt - b_ze       # Exact distribution I_eta was trained on!
    dz_bab_ema = b_znt - b_zt       # Consistent EMA delta
    dz_rol_mix = rollout["z_next_tgt"] - rollout["z_enc"]
    dz_rol_ema = rollout["z_next_tgt"] - rollout["z_tgt"]
    dz_goal = rollout["dz_goal"]
    groups = rollout["group"]

    # Encoder drift: ||z_tgt(s_t) - z_enc(s_t)|| vs ||z_tgt(s_{t+1}) - z_tgt(s_t)||
    drift_bab = np.linalg.norm(b_zt - b_ze, axis=-1)
    phys_bab = np.linalg.norm(dz_bab_ema, axis=-1) + 1e-8
    drift_rol = np.linalg.norm(rollout["z_tgt"] - rollout["z_enc"], axis=-1)
    phys_rol = np.linalg.norm(dz_rol_ema, axis=-1) + 1e-8

    # Fit regularized Mahalanobis metric on babbling dz_bab_mix
    mu = dz_bab_mix.mean(axis=0, keepdims=True)
    cov = np.cov(dz_bab_mix, rowvar=False)
    cov_reg = cov + 1e-3 * np.eye(cov.shape[0])
    cov_inv = np.linalg.inv(cov_reg)

    def _mahal(x: np.ndarray) -> np.ndarray:
        xc = x - mu
        return np.sqrt(np.maximum(0.0, np.sum((xc @ cov_inv) * xc, axis=-1)))

    # Reference quantiles on babbling
    rng = np.random.default_rng(0)
    idx_ref = rng.choice(len(dz_bab_mix), size=min(2000, len(dz_bab_mix)), replace=False)
    m_ref = _mahal(dz_bab_mix[idx_ref])
    q95 = float(np.quantile(m_ref, 0.95))
    q99 = float(np.quantile(m_ref, 0.99))

    # k-NN distance (k=5) in Euclidean space against a 2000-point babbling reference bank
    ref_bank = dz_bab_mix[idx_ref]
    ref_norm2 = np.sum(ref_bank ** 2, axis=-1, keepdims=True).T

    def _knn5(x: np.ndarray) -> np.ndarray:
        # Process in chunks for low RAM
        out = np.empty(len(x), dtype=np.float32)
        for i in range(0, len(x), 512):
            xb = x[i : i + 512]
            d2 = np.maximum(0.0, np.sum(xb ** 2, axis=-1, keepdims=True) + ref_norm2 - 2.0 * (xb @ ref_bank.T))
            part = np.partition(d2, kth=5, axis=-1)[:, 1:6]  # skip self if identical
            out[i : i + 512] = np.sqrt(part).mean(axis=-1)
        return out

    knn_ref = _knn5(ref_bank[:1000])
    knn_q95 = float(np.quantile(knn_ref, 0.95))

    def _summarize_goal(mask: np.ndarray) -> dict[str, float]:
        g = dz_goal[mask]
        p = dz_rol_mix[mask]
        g_norm = np.linalg.norm(g, axis=-1)
        p_norm = np.linalg.norm(p, axis=-1) + 1e-8
        cos = np.sum(g * p, axis=-1) / ((g_norm + 1e-8) * p_norm)
        m_g = _mahal(g)
        k_g = _knn5(g)
        return {
            "n": int(mask.sum()),
            "goal_norm_mean": round(float(g_norm.mean()), 3),
            "phys_norm_mean": round(float(p_norm.mean()), 3),
            "norm_ratio": round(float((g_norm / p_norm).mean()), 3),
            "cos_with_real_dz": round(float(cos.mean()), 3),
            "mahal_mean": round(float(m_g.mean()), 2),
            "mahal_gt_p95_pct": round(100.0 * float((m_g > q95).mean()), 1),
            "mahal_gt_p99_pct": round(100.0 * float((m_g > q99).mean()), 1),
            "knn5_mean": round(float(k_g.mean()), 3),
            "knn5_gt_p95_pct": round(100.0 * float((k_g > knn_q95).mean()), 1),
        }

    all_mask = np.ones(len(dz_goal), dtype=bool)
    return {
        "babble_ref": {
            "dz_norm_mean": round(float(np.linalg.norm(dz_bab_mix, axis=-1).mean()), 3),
            "mahal_p95": round(q95, 2),
            "mahal_p99": round(q99, 2),
            "knn5_p95": round(knn_q95, 3),
        },
        "encoder_drift": {
            "babble_drift_mean": round(float(drift_bab.mean()), 3),
            "babble_drift_over_phys": round(float((drift_bab / phys_bab).mean()), 3),
            "rollout_drift_mean": round(float(drift_rol.mean()), 3),
            "rollout_drift_over_phys": round(float((drift_rol / phys_rol).mean()), 3),
        },
        "goal_vs_phys": {
            "all": _summarize_goal(all_mask),
            "c_hanon": _summarize_goal(groups == "c_hanon"),
            "p2_black": _summarize_goal(groups == "p2_black"),
            "p2_chords": _summarize_goal(groups == "p2_chords"),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default="checkpoints/piano_88key_jepa_rl.pt")
    parser.add_argument("--out", type=str, default="checkpoints/diagnostics_88key.json")
    parser.add_argument("--snapshot-stride", type=int, default=8)
    args = parser.parse_args()

    t0 = time.perf_counter()
    policy = JEPARL88InferencePolicy(args.ckpt, device="cpu")
    env = Piano88KeyEnv(control_hz=50.0, hand_type=policy.hand_type)
    torch_dev = select_best_device()
    print(f"=== Running D1-D6 Diagnostics on {args.ckpt} (hand={policy.hand_type}, train_dev={torch_dev}) ===")

    # D3: Actuator latency
    print("\n--- D3: Actuator Step Latency (2ms physics resolution) ---")
    d3 = run_d3_actuator_latency(hand_type=policy.hand_type)
    print(f"  Summary: {d3['summary']}")
    for klabel in ("white_E4", "black_F#4"):
        vals = ", ".join(
            f"{fk}:{v['t_note_on_ms']}ms(off {v['t_note_off_ms']}ms,d={v['peak_depth']:.2f})"
            for fk, v in d3[klabel].items()
        )
        print(f"  {klabel:9s}: {vals}")

    # Collect rollouts + snapshots + D2
    print("\n--- D2: Extra-Onset Taxonomy (nominal 0mm across 9 representative pieces) ---")
    d2, snapshots, rollout_data = collect_rollouts_with_snapshots(
        policy, env, DIAG_PIECES, snapshot_stride=args.snapshot_stride
    )
    for pid, s in d2.items():
        bd = s["extra_onset_breakdown"]
        print(
            f"  {pid:16s} | F1={s['frame_f1']:.3f} On50={s['onset_f1_50ms']:.3f} Hold={s['hold_complete_rate']*100:4.1f}% "
            f"| bias={s['onset_bias_50ms_ms']:+5.1f}ms | ex50={s['onset_extra_50ms']:3d} "
            f"(ret={bd['retrigger']}, tim={bd['timing_late_early']}, nbr={bd['neighbor']}, tail={bd['release_tail']}, oth={bd['other']})"
        )

    # D1 & D4: Imagination vs Reality + Coordinate Frame Mismatch
    print(f"\n--- D1 & D4: Imagination vs Reality & Frame Mismatch ({len(snapshots)} snapshots) ---")
    d1, d4 = run_d1_and_d4(policy, env, snapshots)
    for r1, r4 in zip(d1["by_horizon"], d4["by_horizon"]):
        print(
            f"  h={r1['h']} ({r1['dt_ms']:3d}ms) | mae={r1['depth_mae_all']:.4f} "
            f"(cnt={r1['depth_mae_contact']:.4f}, oracle={r1['probe_oracle_mae']:.4f}) "
            f"pF1={r1['pressed_f1']:.3f} hyst={r1['imag_hyst_pct']:.2f}%/{r1['real_hyst_pct']:.2f}% "
            f"| mis_act={r4['mismatch_actual_pct']:5.1f}% mis_cmd={r4['mismatch_cmd_pct']:5.1f}% "
            f"wxErr={r4['wx_real_vs_cmd_mm']:4.1f}mm"
        )
    print(f"  D4 by group: {d4['by_group']}")

    # Collect fresh babbling sample for D5 & D6
    print("\n--- D5: Inverse Dynamics I_eta Decodability (babbling vs rollout, k=1 vs k=4) ---")
    babble = collect_self_supervised_babbling(
        n_episodes=32, steps_per_ep=240, hand_type=policy.hand_type, num_workers=8, seed=777
    )
    d5 = run_d5_inverse_decodability(policy, babble, rollout_data, device=torch_dev)
    for k, v in d5.items():
        if isinstance(v, dict):
            print(f"  {k:24s}: {v}")

    print("\n--- D6: Intent Distribution Shift (Delta_z_goal vs real Delta_z_phys) ---")
    d6 = run_d6_intent_shift(policy, babble, rollout_data)
    print(f"  babble_ref   : {d6['babble_ref']}")
    print(f"  encoder_drift: {d6['encoder_drift']}")
    for g, v in d6["goal_vs_phys"].items():
        print(f"  goal[{g:9s}]: {v}")

    report = {
        "checkpoint": args.ckpt,
        "hand_type": policy.hand_type,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "D1_imagination_gap": d1,
        "D2_extra_onset_taxonomy": d2,
        "D3_actuator_latency": d3,
        "D4_coordinate_mismatch": d4,
        "D5_inverse_decodability": d5,
        "D6_intent_shift": d6,
    }
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved diagnostics -> {args.out} in {report['elapsed_sec']}s")


if __name__ == "__main__":
    main()
