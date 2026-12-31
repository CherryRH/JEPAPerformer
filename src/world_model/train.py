"""Stage A Embodied World Model training and evaluation CLI."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from eval.world_model_eval import evaluate_world_model, load_wm_eval_config
from src.env import Piano88Bio22Env, load_env_config
from src.world_model.config import WorldModelConfig, load_world_model_config
from src.world_model.losses import compute_wm_loss
from src.world_model.models import build_world_model


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


def _build_rollout_windows(
    dataset: dict[str, np.ndarray],
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    horizon: int,
    stride: int,
    force_scale: float,
    layout: Any,
) -> TensorDataset:
    obs_all = dataset["obs"]
    act_all = dataset["actions"]
    tips_all = dataset["tip_pos_rel"]
    forces_all = dataset["forces"]
    svel_all = dataset["local_strike_vel"]
    onset_all = dataset["local_onset"] if "local_onset" in dataset else (svel_all > 0.01).astype(np.float32)
    ring_all = (
        dataset["local_ringing"]
        if "local_ringing" in dataset
        else obs_all[:, :, layout.local_pressed].astype(np.float32)
    )

    n_ep, t_plus_1, _ = obs_all.shape
    w_o0, w_of, w_ac, w_d, w_kv, w_sv, w_tip, w_f, w_on, w_rg = [], [], [], [], [], [], [], [], [], []
    w_d0, w_kv0, w_tip0, w_f0, w_rg0 = [], [], [], [], []
    for e in range(n_ep):
        for t0 in range(0, t_plus_1 - 1 - horizon, stride):
            o0_raw = obs_all[e, t0]
            o0 = (o0_raw - obs_mean) / obs_std
            of_raw = obs_all[e, t0 + 1 : t0 + 1 + horizon]
            of = (of_raw - obs_mean) / obs_std
            w_o0.append(o0)
            w_of.append(of)
            w_ac.append(act_all[e, t0 : t0 + horizon])
            w_d.append(of_raw[:, layout.local_depths])
            w_kv.append(of_raw[:, layout.local_key_vels])
            w_sv.append(svel_all[e, t0 + 1 : t0 + 1 + horizon])
            w_tip.append(tips_all[e, t0 + 1 : t0 + 1 + horizon])
            w_f.append(np.clip(forces_all[e, t0 + 1 : t0 + 1 + horizon] / force_scale, 0.0, 1.0))
            w_on.append(onset_all[e, t0 + 1 : t0 + 1 + horizon])
            w_rg.append(ring_all[e, t0 + 1 : t0 + 1 + horizon])
            w_d0.append(o0_raw[layout.local_depths])
            w_kv0.append(o0_raw[layout.local_key_vels])
            w_tip0.append(tips_all[e, t0])
            w_f0.append(np.clip(forces_all[e, t0] / force_scale, 0.0, 1.0))
            w_rg0.append(ring_all[e, t0])

    return TensorDataset(
        torch.from_numpy(np.stack(w_o0, axis=0).astype(np.float32)),
        torch.from_numpy(np.stack(w_of, axis=0).astype(np.float32)),
        torch.from_numpy(np.stack(w_ac, axis=0).astype(np.float32)),
        torch.from_numpy(np.stack(w_d, axis=0).astype(np.float32)),
        torch.from_numpy(np.stack(w_kv, axis=0).astype(np.float32)),
        torch.from_numpy(np.stack(w_sv, axis=0).astype(np.float32)),
        torch.from_numpy(np.stack(w_tip, axis=0).astype(np.float32)),
        torch.from_numpy(np.stack(w_f, axis=0).astype(np.float32)),
        torch.from_numpy(np.stack(w_on, axis=0).astype(np.float32)),
        torch.from_numpy(np.stack(w_rg, axis=0).astype(np.float32)),
        torch.from_numpy(np.stack(w_d0, axis=0).astype(np.float32)),
        torch.from_numpy(np.stack(w_kv0, axis=0).astype(np.float32)),
        torch.from_numpy(np.stack(w_tip0, axis=0).astype(np.float32)),
        torch.from_numpy(np.stack(w_f0, axis=0).astype(np.float32)),
        torch.from_numpy(np.stack(w_rg0, axis=0).astype(np.float32)),
    )


def _evaluate_acoustic_probes(
    model: torch.nn.Module,
    eval_data: dict[str, np.ndarray],
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    layout: Any,
    device: torch.device,
    horizons: tuple[int, ...] = (1, 5, 10),
    stride: int = 10,
) -> dict[str, dict[str, float]]:
    """Evaluate open-loop onset & ringing classification metrics on held-out eval trajectories."""
    max_h = max(horizons)
    obs_all = eval_data["obs"]
    act_all = eval_data["actions"]
    svel_all = eval_data["local_strike_vel"]
    onset_all = eval_data["local_onset"] if "local_onset" in eval_data else (svel_all > 0.01).astype(np.float32)
    ring_all = (
        eval_data["local_ringing"]
        if "local_ringing" in eval_data
        else obs_all[:, :, layout.local_pressed].astype(np.float32)
    )

    n_ep, t_plus_1, _ = obs_all.shape
    o0_list, ac_list, on_list, rg_list = [], [], [], []
    for e in range(n_ep):
        for t0 in range(0, t_plus_1 - 1 - max_h, stride):
            o0_list.append((obs_all[e, t0] - obs_mean) / obs_std)
            ac_list.append(act_all[e, t0 : t0 + max_h])
            on_list.append(onset_all[e, t0 + 1 : t0 + 1 + max_h])
            rg_list.append(ring_all[e, t0 + 1 : t0 + 1 + max_h])
    if not o0_list:
        return {}

    o0_t = torch.from_numpy(np.stack(o0_list, axis=0).astype(np.float32)).to(device)
    ac_t = torch.from_numpy(np.stack(ac_list, axis=0).astype(np.float32)).to(device)
    true_on = np.stack(on_list, axis=0) > 0.5
    true_rg = np.stack(rg_list, axis=0) > 0.5

    model.eval()
    with torch.no_grad():
        z_pred = model.rollout(model.encode(o0_t), ac_t)
        probes = model.predict_probes(z_pred)
        pred_on_p = probes["local_onset_prob"].cpu().numpy()
        pred_rg_p = probes["local_ringing_prob"].cpu().numpy()

    def _bin_stats(prob: np.ndarray, target: np.ndarray, thresh: float = 0.5) -> dict[str, float]:
        pred = prob >= thresh
        tp = int(np.sum(pred & target))
        fp = int(np.sum(pred & (~target)))
        fn = int(np.sum((~pred) & target))
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2.0 * prec * rec / max(1e-8, prec + rec) if (prec + rec) > 0 else 0.0
        pos_mean = float(prob[target].mean()) if np.any(target) else 0.0
        neg_mean = float(prob[~target].mean()) if np.any(~target) else 0.0
        return {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "pos_prob_mean": round(pos_mean, 4),
            "neg_prob_mean": round(neg_mean, 4),
        }

    out: dict[str, dict[str, float]] = {}
    for h in horizons:
        idx = h - 1
        on_s = _bin_stats(pred_on_p[:, idx], true_on[:, idx])
        rg_s = _bin_stats(pred_rg_p[:, idx], true_rg[:, idx])
        out[f"h{h}"] = {
            "onset_f1": on_s["f1"],
            "onset_prec": on_s["precision"],
            "onset_rec": on_s["recall"],
            "onset_pos_p": on_s["pos_prob_mean"],
            "onset_neg_p": on_s["neg_prob_mean"],
            "ringing_f1": rg_s["f1"],
            "ringing_prec": rg_s["precision"],
            "ringing_rec": rg_s["recall"],
        }
    return out


def train_world_model(cfg: WorldModelConfig, device: torch.device | None = None) -> dict[str, Any]:
    torch.manual_seed(cfg.train.seed)
    np.random.seed(cfg.train.seed)
    dev = select_device() if device is None else device

    env_cfg = load_env_config(cfg.env_config_path)
    env = Piano88Bio22Env(cfg=env_cfg)
    layout = env.obs_layout

    train_data = dict(np.load(cfg.train_dataset_path))
    eval_data = dict(np.load(cfg.eval_dataset_path))

    flat_obs = train_data["obs"].reshape(-1, env.obs_dim)
    obs_mean = flat_obs.mean(axis=0).astype(np.float32)
    obs_std = np.maximum(flat_obs.std(axis=0), cfg.train.obs_std_floor).astype(np.float32)

    ds = _build_rollout_windows(
        train_data,
        obs_mean,
        obs_std,
        horizon=cfg.train.rollout_horizon,
        stride=cfg.train.window_stride,
        force_scale=env_cfg.obs_norm.force_scale_n,
        layout=layout,
    )
    loader = DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=True, drop_last=True)

    model = build_world_model(
        cfg.model,
        layout=layout,
        act_dim=env.act_dim,
        local_keys=env_cfg.keyboard.local_key_window,
    ).to(dev)
    if hasattr(model, "set_obs_norm"):
        model.set_obs_norm(obs_mean, obs_std)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.train.epochs))

    t_start = time.perf_counter()
    total_steps = max(1, cfg.train.epochs * len(loader))
    global_step = 0
    history: list[dict[str, float]] = []

    print(
        f"[{cfg.exp_name}] arch={cfg.model.arch} params={model.count_parameters():,} "
        f"windows={len(ds):,} device={dev}"
    )

    for epoch in range(1, cfg.train.epochs + 1):
        model.train()
        agg: dict[str, float] = {}
        n_batches = 0
        for batch in loader:
            o0, of, ac, td, tkv, tsv, ttip, tf, ton, trg, d0, kv0, tip0, f0, rg0 = [x.to(dev) for x in batch]
            h0_targets = {
                "local_depths": d0,
                "local_key_vels": kv0,
                "tip_pos_rel": tip0,
                "forces_norm": f0,
                "local_ringing": rg0,
            }
            loss, stats = compute_wm_loss(
                model, o0, of, ac, td, tkv, tsv, ttip, tf, cfg.loss,
                h0_targets=h0_targets, true_onset=ton, true_ringing=trg,
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip_norm)
            optimizer.step()

            frac = min(1.0, global_step / float(total_steps))
            tau = cfg.train.ema_tau_start + frac * (cfg.train.ema_tau_end - cfg.train.ema_tau_start)
            model.update_target_encoder(tau)
            global_step += 1

            for k, v in stats.items():
                agg[k] = agg.get(k, 0.0) + v
            n_batches += 1

        scheduler.step()
        ep_stats = {k: round(v / max(1, n_batches), 5) for k, v in agg.items()}
        history.append(ep_stats)
        if epoch == 1 or epoch % 5 == 0 or epoch == cfg.train.epochs:
            ac_str = (
                f" on={ep_stats['onset']:.4f} rg={ep_stats['ringing']:.4f}"
                if cfg.model.predict_acoustic_events
                else ""
            )
            print(
                f"  ep {epoch:02d}/{cfg.train.epochs} | total={ep_stats['total']:.4f} "
                f"jepa={ep_stats['jepa']:.4f} depth={ep_stats['depth']:.4f} "
                f"svel={ep_stats['strike_vel']:.4f} tip={ep_stats['tip_pos']:.4f}{ac_str}"
            )

    train_sec = round(time.perf_counter() - t_start, 2)

    eval_cfg = load_wm_eval_config(cfg.eval_config_path)
    eval_report = evaluate_world_model(model, eval_data, obs_mean, obs_std, eval_cfg, dev)
    acoustic_eval = (
        _evaluate_acoustic_probes(model, eval_data, obs_mean, obs_std, layout, dev)
        if cfg.model.predict_acoustic_events
        else {}
    )

    out_dir = Path(cfg.checkpoint_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "model.pt"
    torch.save(
        {
            "exp_name": cfg.exp_name,
            "arch": cfg.model.arch,
            "model_state_dict": model.state_dict(),
            "obs_mean": obs_mean,
            "obs_std": obs_std,
            "params": model.count_parameters(),
        },
        ckpt_path,
    )

    report = {
        "exp_name": cfg.exp_name,
        "arch": cfg.model.arch,
        "params": model.count_parameters(),
        "train_sec": train_sec,
        "final_train_loss": history[-1] if history else {},
        "eval": eval_report,
        "acoustic_eval": acoustic_eval,
    }
    report_path = out_dir / "eval_report.json"
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"[{cfg.exp_name}] done in {train_sec}s | erank={eval_report['erank']} | saved -> {report_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate Stage A Embodied World Model.")
    parser.add_argument("--config", type=str, required=True, help="Path to world model YAML config.")
    args = parser.parse_args()
    cfg = load_world_model_config(args.config)
    train_world_model(cfg)


if __name__ == "__main__":
    main()
