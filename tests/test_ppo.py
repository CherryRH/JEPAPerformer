"""Unit tests for Stage C Real-Physics Listening-First Recurrent PPO components."""

from __future__ import annotations

import numpy as np
import torch

from src.controller.config import PolicyArchConfig
from src.controller.policy import GoalConditionedTokenController
from src.controller.ppo import (
    ListeningValueNet,
    StochasticPolicyActor,
    compute_gae,
    load_ppo_config,
)
from src.listening import compute_listening_reward, load_listening_reward_config
from src.env import Piano88Bio22Env, get_rest_normalized_action, load_env_config


def test_compute_gae_exact_values() -> None:
    rewards = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    values = np.array([[0.5, 0.5, 0.5, 0.0]], dtype=np.float32)
    adv, ret = compute_gae(rewards, values, gamma=0.9, gae_lambda=1.0)
    # With lambda=1, returns equal exact discounted Monte Carlo returns
    expected_ret = np.array([[1.0 + 0.9 * 2.0 + 0.81 * 3.0, 2.0 + 0.9 * 3.0, 3.0]], dtype=np.float32)
    assert np.allclose(ret, expected_ret, atol=1e-5)
    assert np.allclose(adv, expected_ret - values[:, :3], atol=1e-5)


def test_stochastic_policy_chunk_eval_and_value_net() -> None:
    pol_cfg = PolicyArchConfig(
        goal_dim=7,
        d_model=48,
        n_heads=4,
        n_layers=1,
        ffn_mult=2,
        dropout=0.0,
        use_gru=True,
        independent_finger_heads=True,
        use_pairwise_geom=True,
        geom_edge_dim=6,
        use_heard_sound=True,
    )
    pol = GoalConditionedTokenController(pol_cfg, d_token=32)
    actor = StochasticPolicyActor(pol, init_std=0.08, min_std=0.02, max_std=0.25, act_dim=22)
    vnet = ListeningValueNet(d_token=32, goal_dim=7, hidden_dim=64, goal_embed_dim=24, use_heard_sound=True)

    bsz, length = 3, 5
    z_c = torch.randn(bsz, length, 21, 32)
    g_c = torch.randn(bsz, length, 8, 7)
    h_c = torch.randn(bsz, length, 8, 7)
    tx_c = torch.randn(bsz, length, 5)
    h0 = pol.init_hidden(bsz, torch.device("cpu"))
    assert h0 is not None and h0.shape == (bsz, 6, 48)
    act_s = torch.randn(bsz, length, 22) * 0.2

    logp, ent, mu = actor.evaluate_chunk(z_c, g_c, h_c, tx_c, h0, act_s)
    assert logp.shape == (bsz, length)
    assert ent.shape == (bsz, length)
    assert mu.shape == (bsz, length, 22)
    assert torch.isfinite(logp).all() and torch.isfinite(ent).all()

    v = vnet(z_c[:, 0], g_c[:, 0], h_c[:, 0])
    assert v.shape == (bsz,)
    (logp.mean() + v.mean()).backward()
    assert actor.log_std.grad is not None and torch.isfinite(actor.log_std.grad).all()


def test_ppo_reward_config_precontact_and_crossing() -> None:
    cfg = load_listening_reward_config("configs/listening/reward_ppo_v2.yaml")
    assert cfg.w_extra_onset > cfg.w_onset
    assert cfg.w_precontact_wrong > 0.0
    assert cfg.w_crossing > 0.0

    ppo_cfg = load_ppo_config("configs/controller/ppo_w01_wm02_listening.yaml")
    assert ppo_cfg.iterations > 0 and ppo_cfg.chunk_len == 25

    env_cfg = load_env_config("configs/env/piano88_bio22_listening.yaml")
    env = Piano88Bio22Env(cfg=env_cfg)
    env.reset()
    rest_n = get_rest_normalized_action(env_cfg)
    res = env.step_normalized(rest_n)
    bd = compute_listening_reward(
        commands=[],
        matched_cmds=set(),
        step_result=res,
        prev_wrist_x=float(res.wrist_qpos[0]),
        prev_time_sec=0.0,
        key_x=env.key_x,
        lookahead_sec=env_cfg.goal_horizon.lookahead_sec,
        raw_act=rest_n,
        prev_raw_act=rest_n,
        rest_act_norm=rest_n,
        cfg=cfg,
    )
    assert np.isfinite(bd.total)
