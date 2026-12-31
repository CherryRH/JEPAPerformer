"""Configuration schema and YAML loader for the Stage B Embodied Controller."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from src.controller.critic import CriticConfig
from src.controller.mpc import MPCConfig


@dataclass(frozen=True)
class PolicyArchConfig:
    goal_dim: int
    d_model: int
    n_heads: int
    n_layers: int
    ffn_mult: int
    dropout: float
    use_gru: bool = False
    independent_finger_heads: bool = False
    history_warmup_steps: int = 0
    use_pairwise_geom: bool = False
    geom_edge_dim: int = 5
    use_heard_sound: bool = False


@dataclass(frozen=True)
class DynaConfig:
    seed: int
    rounds: int
    episodes_per_round: int
    episode_duration_sec: float
    workers: int
    replay_max_episodes: int
    stage_a_mix_episodes: int
    noise_std_start: float
    noise_std_end: float
    wm_epochs_per_round: int
    wm_batch_size: int
    wm_lr: float
    wm_rollout_horizon: int
    wm_window_stride: int
    imag_epochs_per_round: int
    imag_batch_size: int
    imag_lr: float
    imag_weight_decay: float
    imag_horizon: int
    imag_window_stride: int
    grad_clip_norm: float
    ema_tau: float
    onset_lead_steps: int
    eval_every_rounds: int
    hindsight_epochs_per_round: int = 0
    hindsight_lr: float = 0.0005
    hindsight_horizon: int = 8
    hindsight_min_note_dur_sec: float = 0.03
    hindsight_filter_clean: bool = False
    hindsight_min_retrigger_gap_sec: float = 0.08
    reset_wrist_jitter_m: float = 0.015
    lr_min_ratio: float = 1.0
    select_best_checkpoint: bool = False
    best_eval_song_weight: float = 0.5


@dataclass(frozen=True)
class ImagLossConfig:
    target_press_depth: float
    w_hit: float
    w_wrong: float
    wrong_key_sum: bool
    w_strike_vel: float
    w_wrist_align: float
    w_collision: float
    min_tip_sep_m: float
    w_smooth: float
    w_abd_reg: float
    w_effort: float
    horizon_decay: float
    wrist_deadzone_dx: float = 0.0
    wrong_barrier_thresh: float = 0.12
    wrong_barrier_weight: float = 0.0
    w_hold_vel: float = 0.0
    wrist_dx_gain: float = 2.5
    strike_vel_target_thresh: float = 0.05
    strike_vel_smooth_beta: float = 0.05
    use_acoustic_probes: bool = False
    w_onset_hit: float = 0.0
    w_onset_false: float = 0.0


@dataclass(frozen=True)
class ControllerConfig:
    exp_name: str
    env_config_path: str
    wm_config_path: str
    wm_checkpoint_path: str
    primitives_config_path: str
    eval_config_path: str
    stage_a_train_path: str
    checkpoint_dir: str
    policy: PolicyArchConfig
    dyna: DynaConfig
    imag_loss: ImagLossConfig
    critic: CriticConfig = CriticConfig()
    mpc: MPCConfig = MPCConfig()
    init_checkpoint_path: str = ""
    listening_reward_config_path: str = ""
    corpus_config_path: str = ""
    corpus_mix_prob: float = 0.0
    song_eval_config_path: str = ""
    source_path: str = ""


def load_controller_config(path: str | Path) -> ControllerConfig:
    with Path(path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    p = raw["policy"]
    d = raw["dyna"]
    il = raw["imag_loss"]
    cr_r = raw.get("critic", {})
    critic_cfg = CriticConfig(
        enabled=bool(cr_r.get("enabled", False)),
        distributional=bool(cr_r.get("distributional", False)),
        use_heard_sound=bool(cr_r.get("use_heard_sound", False)),
        num_bins=int(cr_r.get("num_bins", 51)),
        vmin=float(cr_r.get("vmin", -5.0)),
        vmax=float(cr_r.get("vmax", 5.0)),
        warmup_rounds=int(cr_r.get("warmup_rounds", 0)),
        hidden_dim=int(cr_r.get("hidden_dim", 256)),
        goal_embed_dim=int(cr_r.get("goal_embed_dim", 64)),
        lr=float(cr_r.get("lr", 0.0005)),
        gamma=float(cr_r.get("gamma", 0.96)),
        tau=float(cr_r.get("tau", 0.995)),
        epochs_per_round=int(cr_r.get("epochs_per_round", 2)),
        w_policy_q=float(cr_r.get("w_policy_q", 0.35)),
        r_hit=float(cr_r.get("r_hit", 2.0)),
        r_wrong=float(cr_r.get("r_wrong", 1.2)),
        r_onset=float(cr_r.get("r_onset", 3.0)),
        r_vel=float(cr_r.get("r_vel", 2.0)),
        r_extra=float(cr_r.get("r_extra", 1.5)),
        r_smooth=float(cr_r.get("r_smooth", 0.25)),
        r_col=float(cr_r.get("r_col", 1.5)),
    )
    mpc_r = raw.get("mpc", {})
    mpc_cfg = MPCConfig(
        enabled=bool(mpc_r.get("enabled", False)),
        n_candidates=int(mpc_r.get("n_candidates", 16)),
        horizon=int(mpc_r.get("horizon", 3)),
        noise_std=float(mpc_r.get("noise_std", 0.14)),
        temperature=float(mpc_r.get("temperature", 1.5)),
        w_critic=float(mpc_r.get("w_critic", 1.0)),
        w_col=float(mpc_r.get("w_col", 3.0)),
        w_smooth=float(mpc_r.get("w_smooth", 0.4)),
        min_tip_sep_m=float(mpc_r.get("min_tip_sep_m", 0.015)),
    )

    return ControllerConfig(
        exp_name=str(raw["exp_name"]),
        env_config_path=str(raw["env_config_path"]),
        wm_config_path=str(raw["wm_config_path"]),
        wm_checkpoint_path=str(raw["wm_checkpoint_path"]),
        primitives_config_path=str(raw["primitives_config_path"]),
        eval_config_path=str(raw["eval_config_path"]),
        stage_a_train_path=str(raw["stage_a_train_path"]),
        checkpoint_dir=str(raw["checkpoint_dir"]),
        policy=PolicyArchConfig(
            goal_dim=int(p["goal_dim"]),
            d_model=int(p["d_model"]),
            n_heads=int(p["n_heads"]),
            n_layers=int(p["n_layers"]),
            ffn_mult=int(p["ffn_mult"]),
            dropout=float(p["dropout"]),
            use_gru=bool(p.get("use_gru", False)),
            independent_finger_heads=bool(p.get("independent_finger_heads", False)),
            history_warmup_steps=int(p.get("history_warmup_steps", 0)),
            use_pairwise_geom=bool(p.get("use_pairwise_geom", False)),
            geom_edge_dim=int(p.get("geom_edge_dim", 5)),
            use_heard_sound=bool(p.get("use_heard_sound", False)),
        ),
        dyna=DynaConfig(
            seed=int(d["seed"]),
            rounds=int(d["rounds"]),
            episodes_per_round=int(d["episodes_per_round"]),
            episode_duration_sec=float(d["episode_duration_sec"]),
            workers=int(d["workers"]),
            replay_max_episodes=int(d["replay_max_episodes"]),
            stage_a_mix_episodes=int(d.get("stage_a_mix_episodes", 0)),
            noise_std_start=float(d["noise_std_start"]),
            noise_std_end=float(d["noise_std_end"]),
            wm_epochs_per_round=int(d["wm_epochs_per_round"]),
            wm_batch_size=int(d["wm_batch_size"]),
            wm_lr=float(d["wm_lr"]),
            wm_rollout_horizon=int(d["wm_rollout_horizon"]),
            wm_window_stride=int(d["wm_window_stride"]),
            imag_epochs_per_round=int(d["imag_epochs_per_round"]),
            imag_batch_size=int(d["imag_batch_size"]),
            imag_lr=float(d["imag_lr"]),
            imag_weight_decay=float(d["imag_weight_decay"]),
            imag_horizon=int(d["imag_horizon"]),
            imag_window_stride=int(d["imag_window_stride"]),
            grad_clip_norm=float(d["grad_clip_norm"]),
            ema_tau=float(d["ema_tau"]),
            onset_lead_steps=int(d["onset_lead_steps"]),
            eval_every_rounds=int(d["eval_every_rounds"]),
            hindsight_epochs_per_round=int(d.get("hindsight_epochs_per_round", 0)),
            hindsight_lr=float(d.get("hindsight_lr", 0.0005)),
            hindsight_horizon=int(d.get("hindsight_horizon", 8)),
            hindsight_min_note_dur_sec=float(d.get("hindsight_min_note_dur_sec", 0.03)),
            hindsight_filter_clean=bool(d.get("hindsight_filter_clean", False)),
            hindsight_min_retrigger_gap_sec=float(d.get("hindsight_min_retrigger_gap_sec", 0.08)),
            reset_wrist_jitter_m=float(d.get("reset_wrist_jitter_m", 0.015)),
            lr_min_ratio=float(d.get("lr_min_ratio", 1.0)),
            select_best_checkpoint=bool(d.get("select_best_checkpoint", False)),
            best_eval_song_weight=float(d.get("best_eval_song_weight", 0.5)),
        ),
        imag_loss=ImagLossConfig(
            target_press_depth=float(il["target_press_depth"]),
            w_hit=float(il["w_hit"]),
            w_wrong=float(il["w_wrong"]),
            wrong_key_sum=bool(il.get("wrong_key_sum", False)),
            w_strike_vel=float(il["w_strike_vel"]),
            w_wrist_align=float(il["w_wrist_align"]),
            w_collision=float(il["w_collision"]),
            min_tip_sep_m=float(il["min_tip_sep_m"]),
            w_smooth=float(il["w_smooth"]),
            w_abd_reg=float(il["w_abd_reg"]),
            w_effort=float(il["w_effort"]),
            horizon_decay=float(il["horizon_decay"]),
            wrist_deadzone_dx=float(il.get("wrist_deadzone_dx", 0.0)),
            wrong_barrier_thresh=float(il.get("wrong_barrier_thresh", 0.12)),
            wrong_barrier_weight=float(il.get("wrong_barrier_weight", 0.0)),
            w_hold_vel=float(il.get("w_hold_vel", 0.0)),
            wrist_dx_gain=float(il.get("wrist_dx_gain", 2.5)),
            strike_vel_target_thresh=float(il.get("strike_vel_target_thresh", 0.05)),
            strike_vel_smooth_beta=float(il.get("strike_vel_smooth_beta", 0.05)),
            use_acoustic_probes=bool(il.get("use_acoustic_probes", False)),
            w_onset_hit=float(il.get("w_onset_hit", 0.0)),
            w_onset_false=float(il.get("w_onset_false", 0.0)),
        ),
        critic=critic_cfg,
        mpc=mpc_cfg,
        init_checkpoint_path=str(raw.get("init_checkpoint_path", "")),
        listening_reward_config_path=str(raw.get("listening_reward_config_path", "")),
        corpus_config_path=str(raw.get("corpus_config_path", "")),
        corpus_mix_prob=float(raw.get("corpus_mix_prob", 0.0)),
        song_eval_config_path=str(raw.get("song_eval_config_path", "")),
        source_path=str(path),
    )
