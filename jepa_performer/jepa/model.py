"""Core Piano-JEPA neural architecture:

  1. StateEncoder (E_theta): maps physical state s_t (50D) -> latent state z_t (128D)
     + Projector (P_phi) for SADL demand-supply geometry anti-collapse regularization
  2. LatentPredictor (F_psi): Roll-JEPA style multi-step action-conditioned latent dynamics
     (z_t, a_{t:t+H}) -> z_hat_{t+1:t+H}
  3. ScoreIntentEncoder (G_omega): encodes future piano-roll window R_t (16 x 5)
     into an executable latent intent delta_z_goal (128D)
  4. IsomorphicIntentToAction (I_eta): INTACT-style search-free inverse dynamics & policy
     - Physical intent path:  I(z_t, z_{t+1} - z_t) -> a_t
     - Score goal path:       I(z_t, G(R_t))        -> a_t  (shared weights!)
  5. Auxiliary KeyStateDecoder (optional diagnostic probe): reads key press state from z_t
     without feeding pixels or reconstructing full state vectors.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PianoJEPAConfig:
    obs_dim: int = 50
    act_dim: int = 12
    roll_horizon: int = 16
    n_keys: int = 5
    latent_dim: int = 128
    hidden_dim: int = 256
    proj_dim: int = 128
    pred_horizon: int = 8  # 8 steps @ 50Hz = 160ms latent rollout


class ResidualMLP(nn.Module):
    """Compact LayerNorm + SiLU residual block."""

    def __init__(self, dim: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class StateEncoder(nn.Module):
    """Encodes MuJoCo physical state vector s_t into compact JEPA latent z_t."""

    def __init__(self, obs_dim: int, latent_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.Sequential(
            ResidualMLP(hidden_dim),
            ResidualMLP(hidden_dim),
        )
        self.out_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(obs)
        h = self.blocks(h)
        return self.out_proj(h)


class Projector(nn.Module):
    """BatchNorm projector head used to expose SADL supply-demand collapse geometry."""

    def __init__(self, latent_dim: int, proj_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, proj_dim),
            nn.BatchNorm1d(proj_dim),
            nn.SiLU(),
            nn.Linear(proj_dim, proj_dim),
            nn.BatchNorm1d(proj_dim, affine=False),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class LatentPredictor(nn.Module):
    """Action-conditioned multi-step latent world model (Roll-JEPA style)."""

    def __init__(self, latent_dim: int, act_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.act_embed = nn.Sequential(
            nn.Linear(act_dim, hidden_dim // 2),
            nn.SiLU(),
        )
        self.cell = nn.GRUCell(hidden_dim // 2, latent_dim)
        self.delta_head = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def step(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        a_emb = self.act_embed(action)
        h = self.cell(a_emb, z)
        return z + self.delta_head(h)

    def rollout(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Roll latent state forward over actions (B, H, act_dim) -> (B, H, latent_dim)."""
        B, H, _ = actions.shape
        z = z0
        preds = []
        for t in range(H):
            z = self.step(z, actions[:, t, :])
            preds.append(z)
        return torch.stack(preds, dim=1)


class ScoreIntentEncoder(nn.Module):
    """Maps upcoming piano-roll window R_t (B, 16, 5) + current z_t -> latent intent delta_z_goal."""

    def __init__(self, roll_horizon: int, n_keys: int, latent_dim: int, hidden_dim: int) -> None:
        super().__init__()
        # Temporal 1D convolutions capture upcoming note onsets, durations, and chord structure
        self.conv = nn.Sequential(
            nn.Conv1d(n_keys, 64, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(64, 96, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Flatten(),
        )
        conv_out_dim = 96 * roll_horizon
        self.net = nn.Sequential(
            nn.Linear(conv_out_dim + latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            ResidualMLP(hidden_dim),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, z_t: torch.Tensor, score_window: torch.Tensor) -> torch.Tensor:
        # score_window: (B, K, 5) -> conv expects (B, 5, K)
        r_feat = self.conv(score_window.transpose(1, 2))
        return self.net(torch.cat([z_t, r_feat], dim=-1))


class IsomorphicIntentToAction(nn.Module):
    """INTACT isomorphic intent-to-action head.

    Maps (current latent z_t, latent transition intent delta_z) -> executable action a_t.
    Shared by both:
      - physical inverse dynamics:  delta_z = z_{t+1} - z_t
      - search-free score policy: delta_z = ScoreIntentEncoder(z_t, score_window)
    """

    def __init__(self, latent_dim: int, act_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            ResidualMLP(hidden_dim),
            nn.Linear(hidden_dim, act_dim),
        )

    def forward(self, z_t: torch.Tensor, intent_delta: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z_t, intent_delta], dim=-1))


class PianoJEPA(nn.Module):
    """Unified Stage-2 Piano-JEPA model combining SADL + Roll-JEPA + INTACT."""

    def __init__(self, cfg: PianoJEPAConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.encoder = StateEncoder(cfg.obs_dim, cfg.latent_dim, cfg.hidden_dim)
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False

        self.projector = Projector(cfg.latent_dim, cfg.proj_dim)
        self.predictor = LatentPredictor(cfg.latent_dim, cfg.act_dim, cfg.hidden_dim)
        self.score_intent = ScoreIntentEncoder(cfg.roll_horizon, cfg.n_keys, cfg.latent_dim, cfg.hidden_dim)
        self.intent_to_action = IsomorphicIntentToAction(cfg.latent_dim, cfg.act_dim, cfg.hidden_dim)

        # Lightweight probe to verify key contact semantics are preserved in latent z_t
        self.key_probe = nn.Linear(cfg.latent_dim, cfg.n_keys)

    @torch.no_grad()
    def update_target_encoder(self, momentum: float = 0.99) -> None:
        for p_online, p_target in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            p_target.data.mul_(momentum).add_(p_online.data, alpha=1.0 - momentum)

    def act_search_free(self, obs: torch.Tensor, score_window: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Single forward pass (<1ms) INTACT search-free control."""
        z_t = self.encoder(obs)
        goal_intent = self.score_intent(z_t, score_window)
        action = self.intent_to_action(z_t, goal_intent)
        return action, goal_intent

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
