"""Unit tests for Tier-1/Tier-2 decoupling contracts and GoalHorizon encoding."""

from __future__ import annotations

import numpy as np

from src.contracts import GoalHorizonConfig, KeyStrokeCommand, ObsLayout, encode_goal_horizon
from src.env import Piano88Bio22Env, load_env_config


def test_obs_layout_dimensions_match_env() -> None:
    cfg = load_env_config()
    layout = ObsLayout.for_bio22(local_key_window=cfg.keyboard.local_key_window, act_dim=22)
    assert layout.obs_dim == 166
    assert layout.local_depths.stop - layout.local_depths.start == cfg.keyboard.local_key_window
    assert layout.local_key_x_rel.stop - layout.local_key_x_rel.start == cfg.keyboard.local_key_window
    assert layout.local_key_is_black.stop - layout.local_key_is_black.start == cfg.keyboard.local_key_window
    assert layout.prev_act_norm.stop - layout.prev_act_norm.start == 22


def test_goal_horizon_translation_equivariance_and_sorting() -> None:
    env = Piano88Bio22Env()
    c4 = env.midi_to_key[60]
    e4 = env.midi_to_key[64]
    c5 = env.midi_to_key[72]
    e5 = env.midi_to_key[76]

    cmds_oct4 = [
        KeyStrokeCommand(key_index=e4.index, midi=e4.midi, onset_sec=0.30, duration_sec=0.20, target_velocity=0.8),
        KeyStrokeCommand(key_index=c4.index, midi=c4.midi, onset_sec=0.10, duration_sec=0.40, target_velocity=0.4),
    ]
    cmds_oct5 = [
        KeyStrokeCommand(key_index=e5.index, midi=e5.midi, onset_sec=0.30, duration_sec=0.20, target_velocity=0.8),
        KeyStrokeCommand(key_index=c5.index, midi=c5.midi, onset_sec=0.10, duration_sec=0.40, target_velocity=0.4),
    ]

    g4 = env.encode_goal_horizon(cmds_oct4, current_time=0.05, wrist_x=c4.x)
    g5 = env.encode_goal_horizon(cmds_oct5, current_time=0.05, wrist_x=c5.x)

    assert g4.shape == (env.cfg.goal_horizon.max_events, 7)
    assert np.allclose(g4, g5, atol=1e-5), "GoalHorizon must be strictly translation-equivariant across octaves"
    # Earlier onset (C4 at 0.10s) must be sorted before E4 (at 0.30s)
    assert abs(g4[0, 3] - 0.4) < 1e-6
    assert abs(g4[1, 3] - 0.8) < 1e-6
    assert g4[0, 6] == 1.0 and g4[1, 6] == 1.0 and g4[2, 6] == 0.0


def test_goal_horizon_filters_past_and_far_future_events() -> None:
    cfg = GoalHorizonConfig(
        max_events=4,
        lookahead_sec=0.50,
        max_hold_sec=1.00,
        key_rel_x_scale_m=0.1652,
        black_key_rel_y_norm=1.0,
        white_key_rel_y_norm=0.0,
        past_grace_sec=0.02,
    )
    key_x = np.linspace(-0.6, 0.6, 88, dtype=np.float32)
    key_blk = np.zeros(88, dtype=bool)
    cmds = [
        KeyStrokeCommand(key_index=40, midi=61, onset_sec=0.0, duration_sec=0.10, target_velocity=0.5),  # expired
        KeyStrokeCommand(key_index=41, midi=62, onset_sec=0.30, duration_sec=0.50, target_velocity=0.6),  # held now
        KeyStrokeCommand(key_index=42, midi=63, onset_sec=2.00, duration_sec=0.20, target_velocity=0.7),  # too far
    ]
    g = encode_goal_horizon(cmds, current_time=0.50, wrist_x=0.0, key_x_table=key_x, key_is_black=key_blk, cfg=cfg)
    assert g[0, 6] == 1.0
    assert g[1, 6] == 0.0
    assert g[0, 4] < 0.0  # already past onset
    assert abs(g[0, 5] - 0.30) < 1e-5  # 0.80 - 0.50 = 0.30s remaining
