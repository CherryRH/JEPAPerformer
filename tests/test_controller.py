"""Unit tests for keyboard motor primitives, GoalConditionedTokenController, imagination loss, and eval."""

from __future__ import annotations

import dataclasses

import numpy as np
import torch

from eval.primitive_eval import PrimitiveEvalConfig, evaluate_controller
from src.controller import CriticConfig, GoalConditionedTokenController, MPCConfig, load_controller_config
from src.controller.train import compute_imagination_loss
from src.data.primitives import PRIMITIVE_CATEGORIES, load_primitives_config, sample_primitive_episode
from src.env import Piano88Bio22Env, load_env_config
from src.world_model import build_world_model, load_world_model_config


def test_all_keyboard_primitive_categories_generate_valid_commands() -> None:
    env = Piano88Bio22Env()
    prim_cfg = load_primitives_config()
    rng = np.random.default_rng(42)

    for cat in PRIMITIVE_CATEGORIES:
        ep = sample_primitive_episode(env, prim_cfg, rng, category=cat, duration_sec=3.0)
        assert ep.category == cat
        assert len(ep.commands) >= 3
        for cmd in ep.commands:
            assert 0 <= cmd.key_index < 88
            assert prim_cfg.velocity_min <= cmd.target_velocity <= prim_cfg.velocity_max
            assert cmd.duration_sec > 0.0


def test_goal_conditioned_controller_imagination_gradients_and_eval_smoke() -> None:
    env_cfg = load_env_config()
    wm_cfg = load_world_model_config("configs/world_model/wm_token_v4.yaml")
    base_ctrl = load_controller_config("configs/controller/exec_baseline.yaml")
    ctrl_cfg = dataclasses.replace(
        base_ctrl,
        policy=dataclasses.replace(
            base_ctrl.policy,
            use_gru=False,
            independent_finger_heads=False,
            history_warmup_steps=0,
            use_pairwise_geom=False,
        ),
    )
    env = Piano88Bio22Env(cfg=env_cfg)

    wm = build_world_model(wm_cfg.model, env.obs_layout, env.act_dim, env_cfg.keyboard.local_key_window)
    policy = GoalConditionedTokenController(ctrl_cfg.policy, wm_cfg.model.d_token)

    bsz, horizon = 4, 4
    o0 = torch.randn(bsz, env.obs_dim)
    gs = torch.zeros(bsz, horizon, env_cfg.goal_horizon.max_events, 7)
    gs[:, :, 0, 3] = 0.7
    gs[:, :, 0, 6] = 1.0  # valid mask
    td = torch.zeros(bsz, horizon, 15)
    td[:, :, 7] = 1.0
    ld = torch.zeros(bsz, horizon, 15)
    tsv = torch.zeros(bsz, horizon, 15)
    tsv[:, 1, 7] = 0.7
    tdx = torch.zeros(bsz, horizon)

    for p in wm.parameters():
        p.requires_grad = False
    loss, stats = compute_imagination_loss(wm, policy, o0, gs, td, ld, tsv, tdx, ctrl_cfg.imag_loss)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in policy.parameters())
    assert "hit" in stats and "svel" in stats and "col" in stats

    # Smoke test read-only primitive eval suite (1 short episode per 2 categories)
    mini_eval = PrimitiveEvalConfig(
        env_config_path=ctrl_cfg.env_config_path,
        primitives_config_path=ctrl_cfg.primitives_config_path,
        categories=("velocity_gradients", "chords_polyphony"),
        episodes_per_category=1,
        base_seed=100,
        episode_duration_sec=1.2,
        wrist_jitter_mm=5.0,
        onset_tol_sec=0.050,
        offset_tol_sec=0.080,
        overlap_threshold_mm=12.0,
    )
    rep = evaluate_controller(lambda _o, _g: np.zeros(22, dtype=np.float32), mini_eval)
    assert "overall" in rep and "velocity_gradients" in rep["by_category"]
    assert 0.0 <= rep["overall"]["frame_f1"] <= 1.0


def test_gru_controller_with_independent_finger_heads_and_history_warmup() -> None:
    env_cfg = load_env_config()
    wm_cfg = load_world_model_config("configs/world_model/wm_token_v4.yaml")
    base_ctrl = load_controller_config("configs/controller/exec_baseline.yaml")
    ctrl_cfg = dataclasses.replace(
        base_ctrl,
        policy=dataclasses.replace(base_ctrl.policy, use_pairwise_geom=False),
    )
    env = Piano88Bio22Env(cfg=env_cfg)

    wm = build_world_model(wm_cfg.model, env.obs_layout, env.act_dim, env_cfg.keyboard.local_key_window)
    policy = GoalConditionedTokenController(ctrl_cfg.policy, wm_cfg.model.d_token)
    assert policy.use_gru and policy.independent_finger_heads

    bsz, horizon, k_hist = 4, 4, ctrl_cfg.policy.history_warmup_steps
    o0 = torch.randn(bsz, env.obs_dim)
    h_obs = torch.randn(bsz, k_hist, env.obs_dim)
    h_g = torch.zeros(bsz, k_hist, env_cfg.goal_horizon.max_events, 7)
    h_g[:, :, 0, 6] = 1.0
    gs = torch.zeros(bsz, horizon, env_cfg.goal_horizon.max_events, 7)
    gs[:, :, 0, 3] = 0.7
    gs[:, :, 0, 6] = 1.0
    td = torch.zeros(bsz, horizon, 15)
    td[:, :, 7] = 1.0
    ld = torch.zeros(bsz, horizon, 15)
    tsv = torch.zeros(bsz, horizon, 15)
    tsv[:, 1, 7] = 0.7
    tdx = torch.zeros(bsz, horizon)
    pa0 = torch.zeros(bsz, env.act_dim)

    for p in wm.parameters():
        p.requires_grad = False
    loss, _ = compute_imagination_loss(
        wm, policy, o0, gs, td, ld, tsv, tdx, ctrl_cfg.imag_loss,
        prev_act0=pa0, hist_obs_norm=h_obs, hist_goals=h_g,
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in policy.body_gru.parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in policy.finger4_heads.parameters())


def test_build_hindsight_commands_from_note_events() -> None:
    from src.contracts import NoteEvent
    from src.controller.train import build_hindsight_commands

    evs = [
        NoteEvent("note_on", 60, "C4", 39, 0.75, 4.2, 0.50),
        NoteEvent("note_off", 60, "C4", 39, 0.0, 0.0, 1.30),
        NoteEvent("note_on", 64, "E4", 43, 0.30, 1.8, 1.50),
    ]
    cmds = build_hindsight_commands(evs, end_time_sec=2.00, min_dur_sec=0.03)
    assert len(cmds) == 2
    assert cmds[0].key_index == 39 and abs(cmds[0].duration_sec - 0.80) < 1e-5 and abs(cmds[0].target_velocity - 0.75) < 1e-5
    assert cmds[1].key_index == 43 and abs(cmds[1].duration_sec - 0.50) < 1e-5 and abs(cmds[1].target_velocity - 0.30) < 1e-5


def test_pairwise_geom_controller_forward_backward_and_empty_goal_safety() -> None:
    env_cfg = load_env_config()
    wm_cfg = load_world_model_config("configs/world_model/wm_token_v4.yaml")
    ctrl_cfg = load_controller_config("configs/controller/exec_baseline.yaml")
    env = Piano88Bio22Env(cfg=env_cfg)

    wm = build_world_model(wm_cfg.model, env.obs_layout, env.act_dim, env_cfg.keyboard.local_key_window)
    policy = GoalConditionedTokenController(ctrl_cfg.policy, wm_cfg.model.d_token)
    assert policy.use_pairwise_geom

    # Test with both active goal and all-empty (rest) goal to verify zero NaNs
    z = wm.encode(torch.randn(2, env.obs_dim))
    tx = wm.predict_probes(z)["tip_pos_rel"][:, :, 0] / env_cfg.goal_horizon.key_rel_x_scale_m
    g = torch.zeros(2, env_cfg.goal_horizon.max_events, 7)
    g[0, 0, 6] = 1.0  # sample 0 has active goal; sample 1 is pure rest (all empty!)
    act, h = policy.forward_with_state(z, g, hidden=None, tip_x_norm=tx)
    assert act.shape == (2, 22) and torch.isfinite(act).all()
    assert h is not None and torch.isfinite(h).all()
    act.sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in policy.geom_block.parameters())


def test_twin_q_critic_and_latent_mpc_planner() -> None:
    from src.controller import LatentMPCPlanner, TwinQLatentCritic

    env_cfg = load_env_config()
    wm_cfg = load_world_model_config("configs/world_model/wm_token_v4.yaml")
    base_ctrl = load_controller_config("configs/controller/exec_baseline.yaml")
    ctrl_cfg = dataclasses.replace(
        base_ctrl,
        critic=CriticConfig(enabled=True),
        mpc=MPCConfig(enabled=True),
    )
    env = Piano88Bio22Env(cfg=env_cfg)

    wm = build_world_model(wm_cfg.model, env.obs_layout, env.act_dim, env_cfg.keyboard.local_key_window)
    policy = GoalConditionedTokenController(ctrl_cfg.policy, wm_cfg.model.d_token)
    critic = TwinQLatentCritic(wm_cfg.model.d_token, ctrl_cfg.policy.goal_dim, env.act_dim, ctrl_cfg.critic)

    z = wm.encode(torch.randn(1, env.obs_dim))
    g = torch.zeros(1, env_cfg.goal_horizon.max_events, 7)
    g[0, 0, 6] = 1.0
    a = torch.zeros(1, env.act_dim)
    q1, q2 = critic(z, g, a)
    assert q1.shape == (1,) and q2.shape == (1,) and torch.isfinite(q1).all()

    planner = LatentMPCPlanner(wm, policy, critic, ctrl_cfg.mpc, env_cfg.goal_horizon.key_rel_x_scale_m)
    tx = torch.zeros(1, 5)
    act_mpc, next_h = planner.plan_step(z, g, policy.init_hidden(1, torch.device("cpu")), tx, a)
    assert act_mpc.shape == (1, 22) and torch.isfinite(act_mpc).all()
    assert (act_mpc >= -1.0).all() and (act_mpc <= 1.0).all()
    assert next_h is not None


def test_hindsight_clean_mask_rejects_black_keys_and_retriggers() -> None:
    from src.contracts import KeyStrokeCommand
    from src.controller.train import build_hindsight_clean_mask

    env = Piano88Bio22Env()
    times = np.linspace(0.0, 2.0, 101, dtype=np.float32)
    c4_idx = env.midi_to_key[60].index
    cs4_idx = env.midi_to_key[61].index  # black key
    cmds = [
        KeyStrokeCommand(c4_idx, 60, 0.20, 0.30, 0.7),   # clean white note
        KeyStrokeCommand(cs4_idx, 61, 0.90, 0.20, 0.6),  # forbidden black key -> dirty around 0.9..1.1s
        KeyStrokeCommand(c4_idx, 60, 1.40, 0.10, 0.7),   # rapid retrigger pair (gap 0.04s < 0.08s)
        KeyStrokeCommand(c4_idx, 60, 1.54, 0.10, 0.7),
    ]
    mask = build_hindsight_clean_mask(cmds, times, env.key_is_black, forbid_black=True, min_retrigger_gap_sec=0.08)
    assert bool(mask[15]) is True    # 0.30s clean white note
    assert bool(mask[48]) is False   # 0.96s forbidden black key
    assert bool(mask[75]) is False   # 1.50s inside retrigger pair
