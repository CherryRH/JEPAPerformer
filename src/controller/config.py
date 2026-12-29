"""Configuration schema and YAML loader for the Stage B Embodied Controller."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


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
    source_path: str = ""


def load_controller_config(path: str | Path) -> ControllerConfig:
    with Path(path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    p = raw["policy"]
    d = raw["dyna"]
    il = raw["imag_loss"]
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
        ),
        source_path=str(path),
    )
