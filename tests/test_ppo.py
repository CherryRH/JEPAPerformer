"""Unit tests for Stage C Real-Physics Listening-First Recurrent PPO components."""

from __future__ import annotations

import numpy as np
import torch

from src.contracts.types import KeyStrokeCommand, NoteEvent, StepResult
from src.controller.config import PolicyArchConfig
from src.controller.policy import GoalConditionedTokenController
from src.controller.ppo import (
    ListeningValueNet,
    StochasticPolicyActor,
    compute_gae,
    load_ppo_config,
)
from src.listening import (
    PRIVILEGED_CRITIC_DIM,
    HoldNoteJudge,
    compute_listening_reward,
    load_listening_reward_config,
)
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


def _mock_step(
    t: float,
    key_depths: np.ndarray,
    key_pressed: np.ndarray,
    events: list[NoteEvent],
) -> StepResult:
    return StepResult(
        obs=np.zeros(166, dtype=np.float32),
        time=t,
        key_depths=key_depths,
        key_vels=np.zeros_like(key_depths),
        key_pressed=key_pressed,
        tip_positions=np.array([[0.0, 0.0, 0.01], [0.02, 0.0, 0.01], [0.04, 0.0, 0.01], [0.06, 0.0, 0.01], [0.08, 0.0, 0.01]], dtype=np.float32),
        finger_forces=np.zeros(5, dtype=np.float32),
        wrist_qpos=np.zeros(5, dtype=np.float32),
        note_events=events,
    )


def _ev(t: float, kind: str, ki: int, midi: int, vel: float) -> NoteEvent:
    return NoteEvent(type=kind, midi=midi, name=f"k{ki}", key_index=ki, velocity=vel, raw_peak_vel=vel, time=t)


def test_hold_note_judge_lifecycle_miss_early_retrigger_and_full_combo() -> None:
    cfg = load_listening_reward_config("configs/listening/reward_hold_game.yaml")
    assert cfg.use_hold_game_judge
    key_x = np.linspace(-0.5, 0.5, 88, dtype=np.float32)
    rest = np.zeros(22, dtype=np.float32)
    zero_d = np.zeros(88, dtype=np.float32)
    zero_p = np.zeros(88, dtype=np.float32)

    # Case 1: Clean 4-note combo -> head + hold + tail + 4-note phrase bonus + Full Combo bonus
    cmds = [
        KeyStrokeCommand(key_index=39 + i, midi=60 + i, onset_sec=0.20 + i * 0.40, duration_sec=0.20, target_velocity=0.6)
        for i in range(4)
    ]
    judge = HoldNoteJudge(cmds, cfg, key_x, lookahead_sec=1.0)
    tot_clean = 0.0
    for i, c in enumerate(cmds):
        d_on = zero_d.copy(); p_on = zero_p.copy()
        d_on[c.key_index] = 0.9; p_on[c.key_index] = 1.0
        # Exact head onset
        bd1 = judge.step(
            _mock_step(c.onset_sec, d_on, p_on, [_ev(c.onset_sec, "note_on", c.key_index, c.midi, 0.6)]),
            0.0, c.onset_sec - 0.04, rest, rest, rest,
        )
        # Hold mid-note
        bd2 = judge.step(
            _mock_step(c.onset_sec + 0.12, d_on, p_on, []),
            0.0, c.onset_sec, rest, rest, rest,
        )
        # Clean tail release (+0.02s inside +-0.07s tail window -> positive tail bonus, zero overhang penalty!)
        t_off = c.onset_sec + c.duration_sec + 0.02
        bd3 = judge.step(
            _mock_step(t_off, zero_d, zero_p, [_ev(t_off, "note_off", c.key_index, c.midi, 0.0)]),
            0.0, c.onset_sec + 0.12, rest, rest, rest,
            is_final_step=(i == 3),
        )
        tot_clean += bd1.total + bd2.total + bd3.total
        assert bd3.r_sustain > 0.0
    assert judge.n_completed == 4
    assert judge.n_missed == 0 and judge.n_extra_onsets == 0
    assert judge.full_combo_awarded
    priv = judge.get_privileged_features(2.0, np.zeros(5, dtype=np.float32), np.zeros((5, 3), dtype=np.float32), zero_d, zero_p)
    assert priv.shape == (PRIVILEGED_CRITIC_DIM,) and np.isfinite(priv).all()

    # Case 2: Early release consumes note; re-pressing same key is penalized strictly as extra_onset
    cmd1 = [KeyStrokeCommand(key_index=40, midi=61, onset_sec=0.20, duration_sec=0.40, target_velocity=0.6)]
    j2 = HoldNoteJudge(cmd1, cfg, key_x, lookahead_sec=1.0)
    d40 = zero_d.copy(); p40 = zero_p.copy(); d40[40] = 0.9; p40[40] = 1.0
    j2.step(_mock_step(0.20, d40, p40, [_ev(0.20, "note_on", 40, 61, 0.6)]), 0.0, 0.16, rest, rest, rest)
    # Early release at t=0.36 (0.24s before end=0.60)
    j2.step(_mock_step(0.36, zero_d, zero_p, [_ev(0.36, "note_off", 40, 61, 0.0)]), 0.0, 0.32, rest, rest, rest)
    assert j2.n_early_released == 1 and j2.n_completed == 0
    # Re-pressing consumed key at t=0.44 -> must be penalized as extra_onset!
    bd_ret = j2.step(_mock_step(0.44, d40, p40, [_ev(0.44, "note_on", 40, 61, 0.6)]), 0.0, 0.40, rest, rest, rest)
    assert bd_ret.r_extra <= -cfg.w_extra_onset + 1e-6
    assert j2.n_extra_onsets == 1

    # Case 3: Late catch inside late_tol_sec enters HOLDING with modest positive score (no extra/overhang cliff)
    j_late = HoldNoteJudge(cmd1, cfg, key_x, lookahead_sec=1.0)
    bd_late = j_late.step(_mock_step(0.30, d40, p40, [_ev(0.30, "note_on", 40, 61, 0.6)]), 0.0, 0.26, rest, rest, rest)
    assert bd_late.r_onset > 0.0 and bd_late.r_extra == 0.0 and j_late.n_missed == 0

    # Case 4: Skipping note past miss deadline triggers explicit -w_miss penalty
    j3 = HoldNoteJudge(cmd1, cfg, key_x, lookahead_sec=1.0)
    bd_miss = j3.step(_mock_step(0.36, zero_d, zero_p, []), 0.0, 0.32, rest, rest, rest)
    assert j3.n_missed == 1
    assert bd_miss.r_onset <= -cfg.w_miss + 1e-6


def test_asymmetric_critic_and_hold_game_ppo_config() -> None:
    ppo_cfg = load_ppo_config("configs/controller/ppo_w01_wm02_hold_game.yaml")
    assert ppo_cfg.std_schedule == "cosine"
    assert ppo_cfg.end_action_std < ppo_cfg.init_action_std
    assert ppo_cfg.use_asymmetric_critic

    vnet = ListeningValueNet(
        d_token=32,
        goal_dim=7,
        hidden_dim=64,
        goal_embed_dim=24,
        use_heard_sound=True,
        priv_dim=PRIVILEGED_CRITIC_DIM,
        priv_embed_dim=32,
    )
    v = vnet(
        torch.randn(4, 21, 32),
        torch.randn(4, 8, 7),
        torch.randn(4, 8, 7),
        torch.randn(4, PRIVILEGED_CRITIC_DIM),
    )
    assert v.shape == (4,) and torch.isfinite(v).all()

    f_cfg = load_ppo_config("configs/controller/ppo_w01_ablate_frozen.yaml")
    u_cfg = load_ppo_config("configs/controller/ppo_w01_ablate_unfrozen.yaml")
    assert (not f_cfg.unfreeze_wm_encoder) and u_cfg.unfreeze_wm_encoder
    assert u_cfg.wm_encoder_lr > 0.0
