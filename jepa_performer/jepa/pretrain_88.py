"""Phase 1 (Route A): Pure Self-Supervised JEPA World Model Pretraining on 88-Key Piano.

ZERO expert trajectories, ZERO DP planner, ZERO musical scores!
The 16-DoF hand performs smooth motor babbling across the 88-key keyboard (sliding,
splaying thumb/pinky, and pressing keys). The JEPA world model learns:
  - StateEncoder E_theta(77D -> 128D) + Projector + SADL anti-collapse
  - Roll-JEPA 8-step action-conditioned latent dynamics predictor F_psi
  - Local 15-key contact probe verifying physical contact causality in latent space
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from jepa_performer.instruments.piano_88key.env import Piano88KeyEnv
from jepa_performer.instruments.piano_88key.scene_builder import FINGER88_DEFS
from jepa_performer.jepa.losses import latent_prediction_loss, sadl_anti_collapse_loss
from jepa_performer.jepa.model import LatentPredictor, Projector, StateEncoder


@dataclass
class PianoJEPA88WMConfig:
    obs_dim: int = 77
    act_dim: int = 16
    latent_dim: int = 128
    hidden_dim: int = 256
    proj_dim: int = 128
    pred_horizon: int = 8
    local_keys: int = 15


class PianoJEPA88WorldModel(nn.Module):
    """Self-supervised physical world model for the 88-key 16-DoF hand."""

    def __init__(self, cfg: PianoJEPA88WMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = StateEncoder(cfg.obs_dim, cfg.latent_dim, cfg.hidden_dim)
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False
        self.projector = Projector(cfg.latent_dim, cfg.proj_dim)
        self.predictor = LatentPredictor(cfg.latent_dim, cfg.act_dim, cfg.hidden_dim)
        self.local_key_probe = nn.Linear(cfg.latent_dim, cfg.local_keys)

    @torch.no_grad()
    def update_target_encoder(self, momentum: float = 0.99) -> None:
        for p_on, p_tg in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            p_tg.data.mul_(momentum).add_(p_on.data, alpha=1.0 - momentum)


def collect_babbling_data(n_episodes: int = 90, steps_per_ep: int = 350, seed: int = 42) -> dict[str, np.ndarray]:
    """Purely unsupervised motor babbling across all 88 keys (zero expert rules)."""
    rng = np.random.default_rng(seed)
    env = Piano88KeyEnv(control_hz=50.0, hand_type="legacy16")
    rest = env.get_rest_action()

    all_obs, all_act, all_local_press = [], [], []
    ep_starts, ep_lengths = [], []
    cursor = 0

    for _ in range(n_episodes):
        start_wx = float(rng.uniform(-0.48, 0.48))
        obs = env.reset(seed=int(rng.integers(0, 1_000_000)), initial_wrist_x=start_wx)
        wx_target = start_wx
        wy_target = 0.0
        wz_target = 0.0
        abd0 = 0.0
        abd4 = 0.0

        ep_obs, ep_act, ep_lp = [], [], []
        active_fingers: list[int] = [int(rng.integers(0, 5))]
        hold_counter = 0

        for step in range(steps_per_ep):
            # Smoothly change random wrist glide & single/multi-finger chord strikes every 10-25 steps
            if hold_counter <= 0:
                hold_counter = int(rng.integers(10, 26))
                if rng.random() < 0.35:
                    wx_target = float(np.clip(wx_target + rng.uniform(-0.14, 0.14), -0.56, 0.56))
                wy_target = float(rng.choice([0.0, 0.0, 0.036, 0.046]))
                wz_target = 0.016 if wy_target > 0.02 else float(rng.uniform(-0.004, 0.010))
                abd0 = float(rng.uniform(-0.12, 0.38))
                abd4 = float(rng.uniform(-0.38, 0.12))
                r_mode = float(rng.random())
                if r_mode < 0.12:
                    active_fingers = []  # rest
                elif r_mode < 0.58:
                    active_fingers = [int(rng.integers(0, 5))]  # single note
                elif r_mode < 0.85:
                    active_fingers = [int(x) for x in rng.choice(5, size=2, replace=False)]  # dyad
                else:
                    active_fingers = [int(x) for x in rng.choice(5, size=3, replace=False)]  # triad
            hold_counter -= 1

            act = rest.copy()
            act[0] = wx_target
            act[1] = wy_target
            act[2] = wz_target
            act[3] = float(rng.uniform(-0.08, 0.08))
            act[4] = abd0
            act[5] = abd4
            for af in active_fingers:
                f = FINGER88_DEFS[af]
                act[6 + 2 * af] = f.strike_mcp + float(rng.uniform(-0.06, 0.06))
                act[6 + 2 * af + 1] = f.strike_pip

            cur_wx = float(env.get_wrist_qpos()[0])
            res = env.step(act)
            ep_obs.append(obs.copy())
            act_equiv = act.astype(np.float32).copy()
            act_equiv[0] = float(act[0] - cur_wx)  # Translation-equivariant wrist delta
            ep_act.append(act_equiv)
            ep_lp.append(obs[-15:].copy())  # local 15 keys pressed flags
            obs = res.obs

        ep_starts.append(cursor)
        ep_lengths.append(steps_per_ep)
        cursor += steps_per_ep
        all_obs.append(np.stack(ep_obs, axis=0))
        all_act.append(np.stack(ep_act, axis=0))
        all_local_press.append(np.stack(ep_lp, axis=0))

    return {
        "obs": np.concatenate(all_obs, axis=0).astype(np.float32),
        "actions": np.concatenate(all_act, axis=0).astype(np.float32),
        "local_pressed": np.concatenate(all_local_press, axis=0).astype(np.float32),
        "ep_starts": np.array(ep_starts, dtype=np.int32),
        "ep_lengths": np.array(ep_lengths, dtype=np.int32),
    }


class BabbleDataset(Dataset):
    def __init__(self, data: dict[str, np.ndarray], pred_horizon: int = 8) -> None:
        self.obs = data["obs"]
        self.actions = data["actions"]
        self.local_pressed = data["local_pressed"]
        self.pred_horizon = pred_horizon

        self.obs_mean = self.obs.mean(axis=0)
        self.obs_std = np.maximum(self.obs.std(axis=0), 1e-4)
        self.act_mean = self.actions.mean(axis=0)
        self.act_std = np.maximum(self.actions.std(axis=0), 1e-4)

        self.obs_norm = (self.obs - self.obs_mean) / self.obs_std
        self.act_norm = (self.actions - self.act_mean) / self.act_std

        indices: list[int] = []
        for s, l in zip(data["ep_starts"], data["ep_lengths"]):
            for offset in range(int(l) - pred_horizon - 1):
                indices.append(int(s) + offset)
        self.indices = np.array(indices, dtype=np.int32)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        s = int(self.indices[i])
        H = self.pred_horizon
        return {
            "obs_seq": torch.from_numpy(self.obs_norm[s : s + H + 1]),
            "act_seq": torch.from_numpy(self.act_norm[s : s + H]),
            "local_pressed": torch.from_numpy(self.local_pressed[s]),
        }


def pretrain_world_model(
    n_episodes: int = 90,
    epochs: int = 20,
    batch_size: int = 256,
    out_dir: Path | str = "checkpoints",
) -> Path:
    t0 = time.perf_counter()
    print(f"Phase 1: Collecting {n_episodes} unsupervised motor-babbling episodes on 88-key MuJoCo piano...")
    data = collect_babbling_data(n_episodes=n_episodes)
    print(f"Collected {data['obs'].shape[0]:,} self-supervised frames in {time.perf_counter() - t0:.1f}s")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = PianoJEPA88WMConfig()
    ds = BabbleDataset(data, pred_horizon=cfg.pred_horizon)
    n_workers = 0 if sys.platform == "win32" else 2
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=n_workers)

    model = PianoJEPA88WorldModel(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)

    t_tr = time.perf_counter()
    last_erank = 0.0
    for ep in range(1, epochs + 1):
        model.train()
        tot_pred, tot_sadl, tot_erank, nb = 0.0, 0.0, 0.0, 0
        for batch in loader:
            obs_seq = batch["obs_seq"].to(device)
            act_seq = batch["act_seq"].to(device)
            lp = batch["local_pressed"].to(device)
            B = obs_seq.shape[0]

            z_0 = model.encoder(obs_seq[:, 0, :])
            u_0 = model.projector(z_0)
            with torch.no_grad():
                z_tgt = model.target_encoder(obs_seq[:, 1:, :].reshape(B * cfg.pred_horizon, -1)).reshape(
                    B, cfg.pred_horizon, cfg.latent_dim
                )
            loss_sadl, stats = sadl_anti_collapse_loss(z_0, u_0)
            z_pred = model.predictor.rollout(z_0, act_seq)
            loss_pred = latent_prediction_loss(z_pred, z_tgt)
            loss_probe = F.binary_cross_entropy_with_logits(model.local_key_probe(z_0), lp)

            loss = loss_pred + 0.35 * loss_sadl + 0.25 * loss_probe
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            model.update_target_encoder(0.99)

            tot_pred += float(loss_pred.item())
            tot_sadl += float(loss_sadl.item())
            tot_erank += stats["erank"]
            nb += 1
        sched.step()
        last_erank = tot_erank / max(1, nb)
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"WM Epoch {ep:02d}/{epochs} | pred={tot_pred/nb:.4f} sadl={tot_sadl/nb:.4f} | erank={last_erank:.1f}")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ckpt = out_path / "piano_88key_jepa_wm.pt"
    torch.save(
        {
            "cfg": cfg.__dict__,
            "model_state": model.state_dict(),
            "obs_mean": ds.obs_mean,
            "obs_std": ds.obs_std,
            "act_mean": ds.act_mean,
            "act_std": ds.act_std,
            "erank": round(last_erank, 2),
            "pretrain_seconds": round(time.perf_counter() - t_tr, 2),
        },
        ckpt,
    )
    print(f"Saved self-supervised 88-key JEPA World Model -> {ckpt} (erank={last_erank:.1f})")
    return ckpt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=90)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    pretrain_world_model(args.episodes, args.epochs)
