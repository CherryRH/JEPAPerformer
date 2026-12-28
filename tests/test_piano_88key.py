"""Physics, knuckle-connectivity, and Hanon repertoire tests for the 88-key piano."""

from __future__ import annotations

import mujoco
import numpy as np

from jepa_performer.instruments.piano_88key.env import Piano88KeyEnv
from jepa_performer.instruments.piano_88key.hanon import build_hanon_repertoire


def test_88key_rest_pose_and_dimensions() -> None:
    env = Piano88KeyEnv(control_hz=50.0, hand_type="bio22")
    obs = env.reset()
    assert obs.shape == (136,)
    assert env.spec.act_dim == 22
    assert len(env.spec.channels) == 88

    rest = env.get_rest_action()
    for _ in range(30):
        res = env.step(rest)
        assert len(res.note_events) == 0
        assert float(np.max(res.key_depths)) < 0.05


def test_all_five_fingers_abduction_stays_connected_to_palm() -> None:
    """Verify all 5 fingers' Z-hinge abduction splays tips laterally WITHOUT detaching knuckles from palm."""
    env = Piano88KeyEnv(control_hz=50.0, hand_type="bio22")
    env.reset()

    palm_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "hand_mount")
    f0_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "finger_0_meta")
    f2_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "finger_2_prox")
    f4_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "finger_4_prox")

    rest_d0 = float(np.linalg.norm(env.data.xpos[f0_id] - env.data.xpos[palm_id]))
    rest_d2 = float(np.linalg.norm(env.data.xpos[f2_id] - env.data.xpos[palm_id]))
    rest_d4 = float(np.linalg.norm(env.data.xpos[f4_id] - env.data.xpos[palm_id]))
    rest_tips = env.get_tip_positions().copy()

    # Command outward abduction on thumb (idx 5), middle finger left splay (idx 13), and pinky right splay (idx 19)
    act = env.get_rest_action()
    act[5] = 0.42
    act[13] = 0.25
    act[19] = -0.40
    for _ in range(25):
        env.step(act)

    assert abs(float(np.linalg.norm(env.data.xpos[f0_id] - env.data.xpos[palm_id])) - rest_d0) < 1e-4
    assert abs(float(np.linalg.norm(env.data.xpos[f2_id] - env.data.xpos[palm_id])) - rest_d2) < 1e-4
    assert abs(float(np.linalg.norm(env.data.xpos[f4_id] - env.data.xpos[palm_id])) - rest_d4) < 1e-4

    splayed_tips = env.get_tip_positions()
    assert (rest_tips[0, 0] - splayed_tips[0, 0]) > 0.015, "Thumb failed to splay left"
    assert (rest_tips[2, 0] - splayed_tips[2, 0]) > 0.010, "Middle finger failed to splay left"
    assert (splayed_tips[4, 0] - rest_tips[4, 0]) > 0.015, "Pinky failed to splay right"


def test_hanon_repertoire_structure() -> None:
    rep = build_hanon_repertoire(n_bars_asc=4)
    assert len(rep) == 20
    assert rep["hanon_01"].split == "train"
    assert rep["hanon_15"].split == "train"
    assert rep["hanon_16"].split == "zero-shot"
    assert rep["hanon_20"].split == "zero-shot"
    assert [n.name for n in rep["hanon_01"].notes[:8]] == ["C4", "E4", "F4", "G4", "A4", "G4", "F4", "E4"]


def test_translation_equivariant_obs_and_unified_jepa_rl_forward() -> None:
    import torch
    from jepa_performer.instruments.piano_88key.scene_builder import MIDI_TO_KEY88
    from jepa_performer.jepa.train_rl_88 import JEPARL88Config, JEPARLPianoPolicy

    env = Piano88KeyEnv(control_hz=50.0)
    obs_c3 = env.reset(initial_wrist_x=MIDI_TO_KEY88[48].x)
    obs_c5 = env.reset(initial_wrist_x=MIDI_TO_KEY88[72].x)
    assert np.allclose(obs_c3, obs_c5, atol=1e-4), "Obs must be strictly translation-invariant across octaves"

    rep = build_hanon_repertoire(n_bars_asc=2)
    piece = rep["hanon_01"]
    tips = env.get_tip_positions()
    sf = piece.get_egocentric_score_features(0.5, piece.default_bpm, float(env.get_wrist_qpos()[0]), tips[:, 0])
    assert sf.shape == (218,)

    cfg = JEPARL88Config()
    policy = JEPARLPianoPolicy(cfg)
    obs_seq = torch.randn(8, cfg.wm_horizon + 1, cfg.obs_dim)
    act_seq = torch.randn(8, cfg.wm_horizon, cfg.act_dim)
    lp = torch.zeros(8, cfg.local_keys)
    wm_loss, stats = policy.compute_online_jepa_loss(obs_seq, act_seq, lp)
    assert torch.isfinite(wm_loss)
    assert "wm_pred" in stats and "erank" in stats

    act, logp, ent, val = policy.get_action_and_value(obs_seq[:, 0, :], torch.randn(8, cfg.score_dim))
    assert act.shape == (8, cfg.act_dim)
    assert val.shape == (8,)


def test_intact_zero_88_search_free_and_latent_imagination() -> None:
    import torch
    from jepa_performer.jepa.intact_zero_88 import (
        INTACTZero88Config,
        PianoINTACTZero88,
        compute_imagination_loss,
    )

    cfg = INTACTZero88Config()
    model = PianoINTACTZero88(cfg)
    obs = torch.randn(4, cfg.obs_dim)
    sf = torch.randn(4, cfg.score_dim)
    act, intent = model.act_search_free(obs, sf)
    assert act.shape == (4, cfg.act_dim)
    assert intent.shape == (4, cfg.latent_dim)

    # Verify differentiable imagination gradients flow cleanly into ScoreIntentEncoder
    sf_seq = torch.randn(4, cfg.pred_horizon, cfg.score_dim)
    td = torch.zeros(4, cfg.pred_horizon, cfg.local_keys)
    td[:, :, 7] = 1.0
    tdx = torch.zeros(4, cfg.pred_horizon)
    tblk = torch.zeros(4, cfg.pred_horizon)

    loss, stats = compute_imagination_loss(model, obs, sf_seq, td, tdx, tblk)
    assert torch.isfinite(loss)
    loss.backward()
    has_grad = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.score_intent.parameters())
    assert has_grad, "Imagination gradients must flow into ScoreIntentEncoder!"
    assert "imag_hit" in stats and "imag_wrong" in stats


def test_route_a_legacy16_compatibility() -> None:
    """Ensure Route A scripts explicitly use legacy16 (77D obs / 16D act) without shape mismatch."""
    from jepa_performer.jepa.pretrain_88 import collect_babbling_data
    from jepa_performer.jepa.train_rl_88 import HanonEmergenceEnv

    babble = collect_babbling_data(n_episodes=1, steps_per_ep=15, seed=0)
    assert babble["obs"].shape == (15, 77)
    assert babble["actions"].shape == (15, 16)

    henv = HanonEmergenceEnv(seed=0)
    obs, sf = henv.reset()
    assert obs.shape == (77,)
    assert sf.shape == (218,)
    obs2, sf2, act_eq, rew, done, _ = henv.step(np.zeros(16, dtype=np.float32))
    assert obs2.shape == (77,)
    assert act_eq.shape == (16,)
    assert np.isfinite(rew)


def test_performance_tracker_strict_metrics_and_d2_taxonomy() -> None:
    """Verify +/-50ms Onset F1, offset accuracy, hold continuity, velocity error, and D2 taxonomy."""
    from jepa_performer.core.instrument import NoteEvent
    from jepa_performer.instruments.piano_88key.hanon import PerformanceTracker88, Piece88, ScoreNote88

    # bpm=60 -> 1 beat = 1.0 sec
    notes = [
        ScoreNote88(midi=60, start_beat=1.0, duration_beats=0.5, velocity=0.8),  # C4: 1.0..1.5s
        ScoreNote88(midi=64, start_beat=2.0, duration_beats=0.5, velocity=0.7),  # E4: 2.0..2.5s
    ]
    piece = Piece88(id="syn", title="syn", subtitle="", default_bpm=60.0, lead_in_beats=1.0, notes=notes)
    tr = PerformanceTracker88(piece=piece, bpm=60.0)
    tr.reset()

    pressed = np.zeros(88, dtype=np.float32)
    events_by_t = {
        1.01: [NoteEvent("note_on", 60, "C4", 39, 39, 0.9, 1.01)],     # matched +/-50ms (+10ms, vel err 0.1)
        1.10: [NoteEvent("note_on", 62, "D4", 41, 41, 0.5, 1.10)],     # neighbor (+2 semitones)
        1.20: [NoteEvent("note_off", 60, "C4", 39, 39, 0.0, 1.20)],    # premature bounce off
        1.26: [NoteEvent("note_on", 60, "C4", 39, 39, 0.6, 1.26)],     # retrigger inside 1.0..1.5s
        1.56: [NoteEvent("note_on", 60, "C4", 39, 39, 0.5, 1.56)],     # release_tail (+60ms after 1.5s)
        2.08: [NoteEvent("note_on", 64, "E4", 43, 43, 0.7, 2.08)],     # timing_late_early (+80ms)
        2.50: [NoteEvent("note_off", 64, "E4", 43, 43, 0.0, 2.50)],
    }

    for step in range(1, 265):
        t = round(step * 0.01, 2)
        if 1.01 <= t < 1.20 or 1.26 <= t < 1.50:
            pressed[39] = 1.0
        else:
            pressed[39] = 0.0
        if 2.08 <= t < 2.50:
            pressed[43] = 1.0
        else:
            pressed[43] = 0.0
        tr.update(t, pressed, events_by_t.get(t, []))

    s = tr.summary()
    assert s["onset_matched_50ms"] == 1
    assert s["onset_extra_50ms"] == 4
    assert s["retrigger_count"] == 1
    assert s["neighbor_fp_count"] == 1
    assert s["release_tail_count"] == 1
    assert s["timing_miss_count"] == 1
    assert s["other_fp_count"] == 0
    assert sum(s["extra_onset_breakdown"].values()) == s["onset_extra_50ms"]
    assert abs(s["onset_bias_50ms_ms"] - 10.0) < 1e-2
    assert abs(s["mean_vel_err"] - 0.1) < 1e-3
    assert s["uninterrupted_hold_rate"] == 0.0  # C4 had a bounce gap 1.20..1.26
    assert s["hold_complete_rate"] == 0.0
    assert abs(s["offset_bias_ms"] - (-300.0)) < 1e-1  # C4 dropped off at 1.20 vs 1.50


def test_bio22_all_five_fingers_reach_and_release_white_and_black_keys() -> None:
    """D3 regression test: all 5 bio22 fingers must trigger & cleanly release both white & black keys."""
    from jepa_performer.jepa.diagnose_88 import run_d3_actuator_latency

    d3 = run_d3_actuator_latency(hand_type="bio22")
    assert d3["summary"]["white_hit_fingers"] == 5
    assert d3["summary"]["black_hit_fingers"] == 5
    for klabel in ("white_E4", "black_F#4"):
        for fi in range(5):
            st = d3[klabel][f"f{fi}"]
            assert st["t_note_on_ms"] is not None, f"{klabel} f{fi} failed to trigger note_on"
            assert st["t_note_off_ms"] is not None, f"{klabel} f{fi} failed to release cleanly"
            assert st["peak_depth"] >= 0.90, f"{klabel} f{fi} shallow peak_depth={st['peak_depth']}"


def test_hindsight_piece_and_epoch() -> None:
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from jepa_performer.core.instrument import NoteEvent
    from jepa_performer.jepa.intact_zero_88 import (
        INTACTZero88Config,
        PianoINTACTZero88,
        _train_hindsight_epoch,
        build_hindsight_piece,
    )

    evs = [
        NoteEvent("note_on", 60, "C4", 39, 39, 0.8, 0.50),
        NoteEvent("note_off", 60, "C4", 39, 39, 0.0, 0.80),
        NoteEvent("note_on", 64, "E4", 43, 43, 0.7, 1.00),
    ]
    hs = build_hindsight_piece(evs, bpm=60.0, end_time_sec=1.30)
    assert len(hs.notes) == 2
    assert hs.notes[0].midi == 60 and abs(hs.notes[0].duration_beats - 0.30) < 1e-4
    assert hs.notes[1].midi == 64 and abs(hs.notes[1].duration_beats - 0.30) < 1e-4

    cfg = INTACTZero88Config()
    model = PianoINTACTZero88(cfg)
    opt = torch.optim.AdamW(model.score_intent.parameters(), lr=1e-3)
    ds = TensorDataset(
        torch.randn(16, cfg.obs_dim),
        torch.randn(16, cfg.obs_dim),
        torch.randn(16, cfg.score_dim),
        torch.zeros(16, cfg.act_dim),
    )
    m = _train_hindsight_epoch(model, DataLoader(ds, batch_size=8), opt, torch.device("cpu"))
    assert "hs_act" in m and "hs_intent" in m and "hs_cos" in m
    assert np.isfinite(m["hs_act"])


def test_intact_zero_88_token_cross_attention_e4a() -> None:
    import torch
    from jepa_performer.jepa.intact_zero_88 import (
        INTACTZero88Config,
        PianoINTACTZero88,
        compute_imagination_loss,
    )

    cfg = INTACTZero88Config(encoder_arch="token")
    model = PianoINTACTZero88(cfg)
    n_params = model.count_parameters()
    assert 800_000 <= n_params <= 2_200_000, f"Unexpected token param count: {n_params}"

    # 1. Search-free forward pass
    obs = torch.randn(4, cfg.obs_dim)
    sf = torch.randn(4, cfg.score_dim)
    act, dz = model.act_search_free(obs, sf)
    assert act.shape == (4, cfg.act_dim)
    assert dz.shape == (4, cfg.latent_dim)
    assert torch.all(act >= -1.0) and torch.all(act <= 1.0)

    # 2. Target encoder handles 3D sequence input (B, H, obs_dim)
    obs_seq = torch.randn(4, cfg.pred_horizon, cfg.obs_dim)
    z_seq = model.target_encoder(obs_seq)
    assert z_seq.shape == (4, cfg.pred_horizon, cfg.latent_dim)

    # 3. Differentiable latent imagination flows finite gradients into TokenScoreIntentEncoder88
    sf_seq = torch.randn(4, cfg.pred_horizon, cfg.score_dim)
    td = torch.zeros(4, cfg.pred_horizon, cfg.local_keys)
    td[:, 2:6, 7] = 1.0
    tdx = torch.zeros(4, cfg.pred_horizon)
    tblk = torch.zeros(4, cfg.pred_horizon)
    loss, stats = compute_imagination_loss(model, obs, sf_seq, td, tdx, tblk, onset_lead_steps=1)
    assert torch.isfinite(loss) and np.isfinite(stats["imag_total"])
    loss.backward()
    has_grad = any(p.grad is not None and torch.any(p.grad != 0) for p in model.score_intent.parameters())
    assert has_grad


def test_intact_zero_88_e4b_part_isolated_and_anticollision() -> None:
    import torch
    from jepa_performer.jepa.intact_zero_88 import (
        INTACTZero88Config,
        PianoINTACTZero88,
        compute_imagination_loss,
    )

    cfg = INTACTZero88Config(encoder_arch="token_v2")
    model = PianoINTACTZero88(cfg)
    obs = torch.randn(4, cfg.obs_dim)
    sf_seq = torch.randn(4, cfg.pred_horizon, cfg.score_dim)
    td = torch.zeros(4, cfg.pred_horizon, cfg.local_keys)
    td[:, 2:6, 7] = 1.0
    tdx = torch.zeros(4, cfg.pred_horizon)
    tblk = torch.zeros(4, cfg.pred_horizon)

    loss, stats = compute_imagination_loss(model, obs, sf_seq, td, tdx, tblk, onset_lead_steps=1)
    assert "imag_col" in stats and torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and torch.any(p.grad != 0) for p in model.score_intent.parameters())
    assert any(p.grad is not None and torch.any(p.grad != 0) for p in model.intent_to_action.parameters())


