"""Configuration schema and YAML loader for Stage A Embodied World Models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class WMArchConfig:
    arch: str
    latent_dim: int
    hidden_dim: int
    enc_layers: int
    pred_layers: int
    d_token: int
    n_heads: int
    ffn_mult: int
    dropout: float
    predict_acoustic_events: bool = False
    use_geom_bias: bool = False
    use_mlp_probes: bool = False
    use_wrist_broadcast: bool = False
    white_pitch_m: float = 0.0236
    geom_scale_m: float = 0.05
    key_rel_x_scale_m: float = 0.1652


@dataclass(frozen=True)
class WMTrainConfig:
    seed: int
    epochs: int
    batch_size: int
    rollout_horizon: int
    window_stride: int
    lr: float
    weight_decay: float
    grad_clip_norm: float
    ema_tau_start: float
    ema_tau_end: float
    obs_std_floor: float


@dataclass(frozen=True)
class WMLossConfig:
    w_jepa: float
    w_sadl_var: float
    w_sadl_cov: float
    sadl_std_target: float
    w_depth: float
    w_key_vel: float
    w_strike_vel: float
    w_tip_pos: float
    w_force: float
    contact_weight_boost: float
    contact_depth_threshold: float
    strike_vel_boost: float
    strike_vel_cond_weight: float
    tip_pos_beta: float
    w_probe_h0: float
    horizon_decay: float
    w_tip_sep: float = 0.0
    w_onset: float = 0.0
    onset_pos_weight: float = 12.0
    w_ringing: float = 0.0
    ringing_pos_weight: float = 4.0


@dataclass(frozen=True)
class WorldModelConfig:
    exp_name: str
    env_config_path: str
    eval_config_path: str
    train_dataset_path: str
    eval_dataset_path: str
    checkpoint_dir: str
    model: WMArchConfig
    train: WMTrainConfig
    loss: WMLossConfig


def load_world_model_config(path: str | Path) -> WorldModelConfig:
    with Path(path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    m = raw["model"]
    t = raw["train"]
    lo = raw["loss"]
    return WorldModelConfig(
        exp_name=str(raw["exp_name"]),
        env_config_path=str(raw["env_config_path"]),
        eval_config_path=str(raw["eval_config_path"]),
        train_dataset_path=str(raw["train_dataset_path"]),
        eval_dataset_path=str(raw["eval_dataset_path"]),
        checkpoint_dir=str(raw["checkpoint_dir"]),
        model=WMArchConfig(
            arch=str(m["arch"]),
            latent_dim=int(m["latent_dim"]),
            hidden_dim=int(m["hidden_dim"]),
            enc_layers=int(m["enc_layers"]),
            pred_layers=int(m["pred_layers"]),
            d_token=int(m["d_token"]),
            n_heads=int(m["n_heads"]),
            ffn_mult=int(m["ffn_mult"]),
            dropout=float(m["dropout"]),
            predict_acoustic_events=bool(m.get("predict_acoustic_events", False)),
            use_geom_bias=bool(m.get("use_geom_bias", False)),
            use_mlp_probes=bool(m.get("use_mlp_probes", False)),
            use_wrist_broadcast=bool(m.get("use_wrist_broadcast", False)),
            white_pitch_m=float(m.get("white_pitch_m", 0.0236)),
            geom_scale_m=float(m.get("geom_scale_m", 0.05)),
            key_rel_x_scale_m=float(m.get("key_rel_x_scale_m", 0.1652)),
        ),
        train=WMTrainConfig(
            seed=int(t["seed"]),
            epochs=int(t["epochs"]),
            batch_size=int(t["batch_size"]),
            rollout_horizon=int(t["rollout_horizon"]),
            window_stride=int(t["window_stride"]),
            lr=float(t["lr"]),
            weight_decay=float(t["weight_decay"]),
            grad_clip_norm=float(t["grad_clip_norm"]),
            ema_tau_start=float(t["ema_tau_start"]),
            ema_tau_end=float(t["ema_tau_end"]),
            obs_std_floor=float(t["obs_std_floor"]),
        ),
        loss=WMLossConfig(
            w_jepa=float(lo["w_jepa"]),
            w_sadl_var=float(lo["w_sadl_var"]),
            w_sadl_cov=float(lo["w_sadl_cov"]),
            sadl_std_target=float(lo["sadl_std_target"]),
            w_depth=float(lo["w_depth"]),
            w_key_vel=float(lo["w_key_vel"]),
            w_strike_vel=float(lo["w_strike_vel"]),
            w_tip_pos=float(lo["w_tip_pos"]),
            w_force=float(lo["w_force"]),
            contact_weight_boost=float(lo["contact_weight_boost"]),
            contact_depth_threshold=float(lo["contact_depth_threshold"]),
            strike_vel_boost=float(lo["strike_vel_boost"]),
            strike_vel_cond_weight=float(lo["strike_vel_cond_weight"]),
            tip_pos_beta=float(lo["tip_pos_beta"]),
            w_probe_h0=float(lo["w_probe_h0"]),
            horizon_decay=float(lo["horizon_decay"]),
            w_tip_sep=float(lo.get("w_tip_sep", 0.0)),
            w_onset=float(lo.get("w_onset", 0.0)),
            onset_pos_weight=float(lo.get("onset_pos_weight", 12.0)),
            w_ringing=float(lo.get("w_ringing", 0.0)),
            ringing_pos_weight=float(lo.get("ringing_pos_weight", 4.0)),
        ),
    )
