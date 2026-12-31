"""Unit tests for M2 ObsAcousticTracker, Goal-vs-Heard policy, Symlog Two-Hot Critic, and acoustic imagination."""

from __future__ import annotations

import numpy as np
import torch

from src.controller import GoalConditionedTokenController, TwinQLatentCritic, load_controller_config
from src.controller.critic import symexp, symlog, two_hot_encode
from src.controller.train import compute_imagination_loss
from src.env import Piano88Bio22Env, get_rest_normalized_action, load_env_config
from src.listening import ObsAcousticTracker
from src.world_model import build_world_model, load_world_model_config


def test_obs_acoustic_tracker_matches_real_press_and_echo_decay() -> None:
    env = Piano88Bio22Env(cfg=load_env_config("configs/env/piano88_bio22_listening.yaml"))
    obs = env.reset(initial_wrist_x=env.midi_to_key[64].x)
    tracker = ObsAcousticTracker(env.cfg, env.obs_layout)

    h0 = tracker.step_and_encode(obs)
    assert h0.shape == (8, 7) and np.all(h0 == 0.0)

    press = get_rest_normalized_action(env.cfg)
    press[17] = 0.95  # press OFF-CENTER ring finger firmly to catch any rel_x scaling mismatch
    saw_ring = False
    for _ in range(30):
        res = env.step_normalized(press)
        h = tracker.step_and_encode(res.obs)
        h_env = env.encode_heard_sound()
        if float(h[0, 6]) > 0.5 and abs(float(h[0, 5]) - 1.0) < 1e-5:
            assert float(h_env[0, 6]) > 0.5
            # Exact coordinate parity between ObsAcousticTracker and env.encode_heard_sound()
            assert abs(float(h[0, 0]) - float(h_env[0, 0])) < 1e-3
            saw_ring = True
            break
    assert saw_ring

    rest = get_rest_normalized_action(env.cfg)
    saw_decay = False
    for _ in range(40):
        res = env.step_normalized(rest)
        h = tracker.step_and_encode(res.obs)
        if float(h[0, 6]) > 0.5 and 0.0 < float(h[0, 5]) < 1.0:
            saw_decay = True
    assert saw_decay
    assert float(h[0, 6]) == 0.0  # fully decayed after echo window


def test_symlog_two_hot_distributional_critic_exact_inversion_and_bounds() -> None:
    vals = torch.tensor([-25.0, -3.5, 0.0, 1.25, 42.0])
    assert torch.allclose(symexp(symlog(vals)), vals, atol=1e-5)

    bins = torch.linspace(-5.0, 5.0, 51)
    th = two_hot_encode(symlog(vals), bins)
    assert torch.allclose(th.sum(dim=-1), torch.ones_like(vals), atol=1e-6)
    recon = symexp((th * bins).sum(dim=-1))
    assert torch.allclose(recon, vals, atol=1e-4)

    ctrl_cfg = load_controller_config("configs/controller/exec_w01_listening.yaml")
    wm_cfg = load_world_model_config(ctrl_cfg.wm_config_path)
    critic = TwinQLatentCritic(wm_cfg.model.d_token, ctrl_cfg.policy.goal_dim, 22, ctrl_cfg.critic)

    z = torch.randn(4, 21, wm_cfg.model.d_token)
    g = torch.zeros(4, 8, 7)
    g[:, 0, 6] = 1.0
    hs = torch.zeros(4, 8, 7)
    hs[0, 0, 6] = 1.0
    a = torch.randn(4, 22).clamp(-1.0, 1.0)
    y_tgt = torch.tensor([-12.0, 0.5, 8.0, 22.0])

    loss = critic.compute_loss(z, g, a, y_tgt, heard_sound=hs)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in critic.heard_proj.parameters())

    q_pol = critic.forward_policy_value(z, g, a, heard_sound=hs)
    assert q_pol.shape == (4,)
    assert (q_pol >= ctrl_cfg.critic.vmin - 1e-4).all() and (q_pol <= ctrl_cfg.critic.vmax + 1e-4).all()


def test_listening_policy_and_acoustic_probe_imagination_gradients() -> None:
    ctrl_cfg = load_controller_config("configs/controller/exec_w01_listening.yaml")
    env_cfg = load_env_config(ctrl_cfg.env_config_path)
    wm_cfg = load_world_model_config(ctrl_cfg.wm_config_path)
    env = Piano88Bio22Env(cfg=env_cfg)

    wm = build_world_model(wm_cfg.model, env.obs_layout, env.act_dim, env_cfg.keyboard.local_key_window)
    policy = GoalConditionedTokenController(ctrl_cfg.policy, wm_cfg.model.d_token)
    assert policy.use_heard_sound and wm.predict_acoustic_events

    bsz, horizon = 3, 4
    o0 = torch.randn(bsz, env.obs_dim)
    gs = torch.zeros(bsz, horizon, 8, 7)
    gs[0, :, 0, 3] = 0.7
    gs[0, :, 0, 6] = 1.0  # sample 0 active; samples 1,2 pure rest (empty goals!)
    hs0 = torch.zeros(bsz, 8, 7)
    hs0[0, 0, 5] = 1.0
    hs0[0, 0, 6] = 1.0    # sample 0 ringing; samples 1,2 silent (empty heard!)
    td = torch.zeros(bsz, horizon, 15)
    td[0, :, 7] = 1.0
    ld = torch.zeros(bsz, horizon, 15)
    tsv = torch.zeros(bsz, horizon, 15)
    tsv[0, 1, 7] = 0.7
    tdx = torch.zeros(bsz, horizon)
    kx0 = torch.linspace(-0.5, 0.5, 15).unsqueeze(0).expand(bsz, -1)
    kb0 = torch.zeros(bsz, 15)
    rest_t = torch.from_numpy(get_rest_normalized_action(env_cfg)).unsqueeze(0)

    for p in wm.parameters():
        p.requires_grad = False
    loss, st = compute_imagination_loss(
        wm, policy, o0, gs, td, ld, tsv, tdx, ctrl_cfg.imag_loss,
        rest_act_norm=rest_t, heard0=hs0, local_key_x_norm0=kx0, local_key_is_black0=kb0,
    )
    assert torch.isfinite(loss)
    assert "on_hit" in st and "on_false" in st
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in policy.goal_to_heard.parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in policy.heard_to_goal.parameters())
