"""Read-only Stage A Embodied World Model evaluation suite.

Measures:
  1. Multi-step open-loop rollout fidelity at h in {1, 5, 10, 20}:
     - Key depth MAE (all & contact-active)
     - Key angular velocity MAE (contact-active) & strike velocity R^2 / MAE
     - 3D fingertip position MAE (mm) & min inter-finger separation MAE (mm)
     - Tactile contact force MAE & latent rollout cosine similarity
  2. Representation health:
     - Effective rank (erank) & latent std floor
  3. State discriminability & equivariance:
     - Hover vs. contact latent cosine distance (must be > 0, no contact aliasing)
     - Pressing vs. releasing at matched key depth cosine distance (velocity sensitivity)
     - Octave translation equivariance error (must be ~0)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import torch
import torch.nn.functional as F
import yaml

from src.env import Piano88Bio22Env, load_env_config

DEFAULT_WM_EVAL_CONFIG_PATH = Path("configs/eval/world_model.yaml")


@dataclass(frozen=True)
class WMEvalConfig:
    env_config_path: str
    eval_dataset_path: str
    horizons: tuple[int, ...]
    max_horizon: int
    window_stride: int
    contact_depth_threshold: float
    strike_vel_threshold: float
    batch_size: int
    test_midi: int
    test_finger: int
    white_wy_norm: float
    octave_pair_midis: tuple[int, int]
    target_mid_depth: float


def load_wm_eval_config(path: str | Path = DEFAULT_WM_EVAL_CONFIG_PATH) -> WMEvalConfig:
    with Path(path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    r = raw["rollout"]
    d = raw["discriminability"]
    return WMEvalConfig(
        env_config_path=str(raw["env_config_path"]),
        eval_dataset_path=str(raw["eval_dataset_path"]),
        horizons=tuple(int(h) for h in r["horizons"]),
        max_horizon=int(r["max_horizon"]),
        window_stride=int(r["window_stride"]),
        contact_depth_threshold=float(r["contact_depth_threshold"]),
        strike_vel_threshold=float(r["strike_vel_threshold"]),
        batch_size=int(r["batch_size"]),
        test_midi=int(d["test_midi"]),
        test_finger=int(d["test_finger"]),
        white_wy_norm=float(d["white_wy_norm"]),
        octave_pair_midis=(int(d["octave_pair_midis"][0]), int(d["octave_pair_midis"][1])),
        target_mid_depth=float(d["target_mid_depth"]),
    )


def _compute_erank(z_flat: torch.Tensor) -> tuple[float, float]:
    z_centered = z_flat - z_flat.mean(dim=0, keepdim=True)
    cov = (z_centered.T @ z_centered) / max(1, z_centered.shape[0] - 1)
    eigvals = torch.linalg.eigvalsh(cov.float()).clamp(min=1e-12)
    p = eigvals / eigvals.sum()
    erank = float(torch.exp(-(p * torch.log(p)).sum()).item())
    std_min = float(z_flat.std(dim=0).min().item())
    return erank, std_min


def _min_adjacent_tip_sep_mm(tip_pos_rel: np.ndarray) -> np.ndarray:
    """Compute minimum adjacent fingertip X-separation in mm from (..., 5, 3) positions."""
    diffs = np.diff(tip_pos_rel[..., 0], axis=-1) * 1000.0
    return np.min(diffs, axis=-1)


@torch.no_grad()
def evaluate_state_discriminability(
    model: Any,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    eval_cfg: WMEvalConfig,
    device: torch.device,
) -> dict[str, float]:
    """Run controlled physics probes for contact boundary, velocity direction, and octave equivariance."""
    env_cfg = load_env_config(eval_cfg.env_config_path)
    env = Piano88Bio22Env(cfg=env_cfg)

    def _encode_one(obs: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(((obs - obs_mean) / obs_std).astype(np.float32)).unsqueeze(0).to(device)
        return model.pool_latent(model.encode(x)).squeeze(0).cpu()

    # 1. Translation equivariance across octaves
    m1, m2 = eval_cfg.octave_pair_midis
    o1 = env.reset(initial_wrist_x=env.midi_to_key[m1].x)
    o2 = env.reset(initial_wrist_x=env.midi_to_key[m2].x)
    z1, z2 = _encode_one(o1), _encode_one(o2)
    equiv_l2 = float(torch.norm(z1 - z2).item())

    # 2. Hover vs Contact & Pressing vs Releasing at matched key depth
    midi = eval_cfg.test_midi
    fi = eval_cfg.test_finger
    kdef = env.midi_to_key[midi]
    env.reset(initial_wrist_x=kdef.x)

    hover_raw = np.zeros(env.act_dim, dtype=np.float32)
    hover_raw[1] = eval_cfg.white_wy_norm
    base = 10 + 3 * (fi - 1)
    hover_raw[base + 1] = -0.70

    ctrl_h = env.decode_normalized_action(hover_raw, cur_wrist_x=kdef.x)
    env.data.qpos[env._wrist_qpos_adr[0]] = kdef.x
    env.data.qpos[env._wrist_qpos_adr[1]] = ctrl_h[1]
    for idx, adr in enumerate(env._finger_qpos_adr):
        env.data.qpos[adr] = ctrl_h[5 + idx]
    mujoco.mj_forward(env.model, env.data)
    target_wx = float(np.clip(kdef.x + (kdef.x - float(env.get_tip_positions()[fi, 0])), -0.58, 0.58))
    ctrl_h[0] = target_wx
    env.reset(initial_wrist_x=target_wx)
    env.data.qpos[env._wrist_qpos_adr[1]] = ctrl_h[1]
    for idx, adr in enumerate(env._finger_qpos_adr):
        env.data.qpos[adr] = ctrl_h[5 + idx]
    env.data.ctrl[:] = ctrl_h
    mujoco.mj_forward(env.model, env.data)
    for _ in range(8):
        res = env.step(ctrl_h)
    obs_hover = res.obs.copy()

    strike_raw = hover_raw.copy()
    strike_raw[base + 1] = 1.0
    strike_raw[base + 2] = 0.15
    ctrl_s = env.decode_normalized_action(strike_raw, cur_wrist_x=target_wx)

    obs_press_mid = None
    best_press_diff = 1e9
    obs_bottom = None
    for _ in range(15):
        res = env.step(ctrl_s)
        d = float(res.key_depths[kdef.index])
        if abs(d - eval_cfg.target_mid_depth) < best_press_diff and res.key_vels[kdef.index] > 0.0:
            best_press_diff = abs(d - eval_cfg.target_mid_depth)
            obs_press_mid = res.obs.copy()
        obs_bottom = res.obs.copy()

    obs_rel_mid = None
    best_rel_diff = 1e9
    for _ in range(15):
        res = env.step(ctrl_h)
        d = float(res.key_depths[kdef.index])
        if abs(d - eval_cfg.target_mid_depth) < best_rel_diff and res.key_vels[kdef.index] < 0.0:
            best_rel_diff = abs(d - eval_cfg.target_mid_depth)
            obs_rel_mid = res.obs.copy()

    z_hover = _encode_one(obs_hover)
    z_bottom = _encode_one(obs_bottom if obs_bottom is not None else obs_hover)
    hover_vs_contact_dist = float(1.0 - F.cosine_similarity(z_hover.unsqueeze(0), z_bottom.unsqueeze(0)).item())

    if obs_press_mid is not None and obs_rel_mid is not None:
        z_pm = _encode_one(obs_press_mid)
        z_rm = _encode_one(obs_rel_mid)
        press_vs_release_dist = float(1.0 - F.cosine_similarity(z_pm.unsqueeze(0), z_rm.unsqueeze(0)).item())
    else:
        press_vs_release_dist = 0.0

    return {
        "octave_equiv_l2": round(equiv_l2, 6),
        "hover_vs_contact_cos_dist": round(hover_vs_contact_dist, 4),
        "press_vs_release_cos_dist": round(press_vs_release_dist, 4),
    }


@torch.no_grad()
def evaluate_world_model(
    model: Any,
    dataset: dict[str, np.ndarray],
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    eval_cfg: WMEvalConfig,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate a trained world model on held-out multi-step open-loop rollouts and physics probes."""
    model.eval()
    env_cfg = load_env_config(eval_cfg.env_config_path)
    env = Piano88Bio22Env(cfg=env_cfg)
    layout = env.obs_layout

    obs_all = dataset["obs"]              # (N_ep, T+1, obs_dim)
    act_all = dataset["actions"]          # (N_ep, T, act_dim)
    tips_all = dataset["tip_pos_rel"]     # (N_ep, T+1, 5, 3)
    forces_all = dataset["forces"]        # (N_ep, T+1, 5)
    svel_all = dataset["local_strike_vel"]  # (N_ep, T+1, 15)

    n_ep, t_plus_1, _ = obs_all.shape
    H = eval_cfg.max_horizon
    stride = eval_cfg.window_stride

    win_obs0, win_obs_fut, win_act, win_tips, win_forces, win_svel = [], [], [], [], [], []
    for e in range(n_ep):
        for t0 in range(0, t_plus_1 - 1 - H, stride):
            win_obs0.append(obs_all[e, t0])
            win_obs_fut.append(obs_all[e, t0 + 1 : t0 + 1 + H])
            win_act.append(act_all[e, t0 : t0 + H])
            win_tips.append(tips_all[e, t0 + 1 : t0 + 1 + H])
            win_forces.append(forces_all[e, t0 + 1 : t0 + 1 + H])
            win_svel.append(svel_all[e, t0 + 1 : t0 + 1 + H])

    obs0_np = np.stack(win_obs0, axis=0)
    obs_fut_np = np.stack(win_obs_fut, axis=0)
    act_np = np.stack(win_act, axis=0)
    tips_np = np.stack(win_tips, axis=0)
    forces_norm_np = np.clip(np.stack(win_forces, axis=0) / env_cfg.obs_norm.force_scale_n, 0.0, 1.0)
    svel_np = np.stack(win_svel, axis=0)

    n_win = obs0_np.shape[0]
    bs = eval_cfg.batch_size

    pred_depths_list, pred_kvels_list, pred_svel_list, pred_tips_list, pred_forces_list = [], [], [], [], []
    z_cos_list = []
    z_pool_samples = []

    for start in range(0, n_win, bs):
        end = min(n_win, start + bs)
        o0 = torch.from_numpy(((obs0_np[start:end] - obs_mean) / obs_std).astype(np.float32)).to(device)
        of = torch.from_numpy(((obs_fut_np[start:end] - obs_mean) / obs_std).astype(np.float32)).to(device)
        ac = torch.from_numpy(act_np[start:end].astype(np.float32)).to(device)

        z0 = model.encode(o0)
        z_pool_samples.append(model.pool_latent(z0).cpu())
        z_pred_seq = model.rollout(z0, ac)  # (B, H, ...)
        z_true_seq = model.encode_target(of)  # (B, H, ...)

        zp_flat = model.pool_latent(z_pred_seq)
        zt_flat = model.pool_latent(z_true_seq)
        cos_bh = F.cosine_similarity(zp_flat, zt_flat, dim=-1).cpu().numpy()
        z_cos_list.append(cos_bh)

        probes = model.predict_probes(z_pred_seq)
        pred_depths_list.append(probes["local_depths"].cpu().numpy())
        pred_kvels_list.append(probes["local_key_vels"].cpu().numpy())
        pred_svel_list.append(probes["local_strike_vel"].cpu().numpy())
        pred_tips_list.append(probes["tip_pos_rel"].cpu().numpy())
        pred_forces_list.append(probes["forces_norm"].cpu().numpy())

    pred_depths = np.concatenate(pred_depths_list, axis=0)
    pred_kvels = np.concatenate(pred_kvels_list, axis=0)
    pred_svel = np.concatenate(pred_svel_list, axis=0)
    pred_tips = np.concatenate(pred_tips_list, axis=0)
    pred_forces = np.concatenate(pred_forces_list, axis=0)
    z_cos = np.concatenate(z_cos_list, axis=0)

    true_depths = obs_fut_np[:, :, layout.local_depths]
    true_kvels = obs_fut_np[:, :, layout.local_key_vels]

    erank, std_min = _compute_erank(torch.cat(z_pool_samples, dim=0))

    per_horizon: dict[str, dict[str, float]] = {}
    for h in eval_cfg.horizons:
        hi = h - 1
        d_err = np.abs(pred_depths[:, hi] - true_depths[:, hi])
        cmask = (true_depths[:, hi] > eval_cfg.contact_depth_threshold) | (
            pred_depths[:, hi] > eval_cfg.contact_depth_threshold
        )
        kv_err = np.abs(pred_kvels[:, hi] - true_kvels[:, hi])
        tip_err_mm = np.linalg.norm(pred_tips[:, hi] - tips_np[:, hi], axis=-1) * 1000.0
        sep_err_mm = np.abs(_min_adjacent_tip_sep_mm(pred_tips[:, hi]) - _min_adjacent_tip_sep_mm(tips_np[:, hi]))
        f_err = np.abs(pred_forces[:, hi] - forces_norm_np[:, hi])

        smask = svel_np[:, hi] > eval_cfg.strike_vel_threshold
        if np.any(smask):
            sv_true = svel_np[:, hi][smask]
            sv_pred = pred_svel[:, hi][smask]
            sv_mae = float(np.abs(sv_pred - sv_true).mean())
            ss_res = float(np.sum((sv_pred - sv_true) ** 2))
            ss_tot = float(np.sum((sv_true - sv_true.mean()) ** 2))
            sv_r2 = 1.0 - ss_res / max(1e-8, ss_tot)
        else:
            sv_mae, sv_r2 = 0.0, 0.0

        per_horizon[f"h{h}"] = {
            "depth_mae_all": round(float(d_err.mean()), 5),
            "depth_mae_contact": round(float(d_err[cmask].mean()), 5) if np.any(cmask) else 0.0,
            "key_vel_mae_contact": round(float(kv_err[cmask].mean()), 5) if np.any(cmask) else 0.0,
            "strike_vel_mae": round(sv_mae, 4),
            "strike_vel_r2": round(sv_r2, 4),
            "tip_pos_mae_mm": round(float(tip_err_mm.mean()), 3),
            "min_tip_sep_mae_mm": round(float(sep_err_mm.mean()), 3),
            "force_mae": round(float(f_err.mean()), 5),
            "latent_cos": round(float(z_cos[:, hi].mean()), 4),
        }

    disc = evaluate_state_discriminability(model, obs_mean, obs_std, eval_cfg, device)

    return {
        "n_windows": int(n_win),
        "erank": round(erank, 2),
        "latent_std_min": round(std_min, 5),
        "per_horizon": per_horizon,
        "discriminability": disc,
    }
