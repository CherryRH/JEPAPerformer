"""Goal-Conditioned Part-Isolated Token Controller operating directly in Factorized JEPA latent space."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.controller.config import PolicyArchConfig


class _BodyGoalCrossBlock(nn.Module):
    """Cross-attention from 6 body tokens to (goal events + local keys), followed by body self-attention."""

    def __init__(self, d_model: int, n_heads: int, ffn_mult: int, dropout: float) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

        self.norm_self = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)

        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.GELU(),
            nn.Linear(d_model * ffn_mult, d_model),
        )

    def forward(
        self,
        body: torch.Tensor,
        context: torch.Tensor,
        context_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        q = self.norm_q(body)
        kv = self.norm_kv(context)
        ca_out, _ = self.cross_attn(q, kv, kv, key_padding_mask=context_key_padding_mask, need_weights=False)
        body = body + ca_out

        h = self.norm_self(body)
        sa_out, _ = self.self_attn(h, h, h, need_weights=False)
        body = body + sa_out

        body = body + self.ffn(self.norm_ffn(body))
        return body


class GoalConditionedTokenController(nn.Module):
    """Maps Factorized JEPA tokens Z_t + GoalHorizon G_t (+ optional GRU memory) -> 22-DoF action [-1, 1]^22."""

    def __init__(self, cfg: PolicyArchConfig, d_token: int) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.body_in = nn.Linear(d_token, d) if d_token != d else nn.Identity()
        self.key_in = nn.Linear(d_token, d) if d_token != d else nn.Identity()
        self.goal_encoder = nn.Sequential(
            nn.Linear(cfg.goal_dim, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.goal_type_emb = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.key_type_emb = nn.Parameter(torch.randn(1, 1, d) * 0.02)

        self.blocks = nn.ModuleList(
            [_BodyGoalCrossBlock(d, cfg.n_heads, cfg.ffn_mult, cfg.dropout) for _ in range(cfg.n_layers)]
        )
        self.out_norm = nn.LayerNorm(d)

        # Optional per-body-part GRU temporal memory (wrist + 5 fingers maintain independent phase states)
        self.use_gru = cfg.use_gru
        if self.use_gru:
            self.body_gru = nn.GRUCell(d, d)
            self.gru_norm = nn.LayerNorm(d)

        # Part-isolated action heads (wrist 5D, thumb 5D, 4 fingers: shared or 4 independent 3D heads)
        self.wrist_head = nn.Linear(d, 5)
        self.thumb_head = nn.Linear(d, 5)
        self.independent_finger_heads = cfg.independent_finger_heads
        if self.independent_finger_heads:
            self.finger4_heads = nn.ModuleList([nn.Linear(d, 3) for _ in range(4)])
        else:
            self.finger4_head = nn.Linear(d, 3)

    def init_hidden(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor | None:
        if not self.use_gru:
            return None
        return torch.zeros(batch_size, 6, self.cfg.d_model, device=device, dtype=dtype)

    def forward_with_state(
        self,
        z_tokens: torch.Tensor,
        goal_horizon: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute bounded [-1, 1]^22 motor action and updated per-body GRU hidden state."""
        bsz = z_tokens.shape[0]
        body = self.body_in(z_tokens[:, :6, :])  # (B, 6, d)
        keys = self.key_in(z_tokens[:, 6:, :]) + self.key_type_emb  # (B, 15, d)
        goals = self.goal_encoder(goal_horizon) + self.goal_type_emb  # (B, K, d)

        goal_pad = goal_horizon[:, :, 6] < 0.5
        key_pad = torch.zeros(bsz, keys.shape[1], dtype=torch.bool, device=z_tokens.device)
        ctx_pad = torch.cat([goal_pad, key_pad], dim=1)
        context = torch.cat([goals, keys], dim=1)

        for blk in self.blocks:
            body = blk(body, context, context_key_padding_mask=ctx_pad)
        body = self.out_norm(body)

        next_hidden: torch.Tensor | None = None
        if self.use_gru:
            h_prev = (
                self.init_hidden(bsz, z_tokens.device, z_tokens.dtype)
                if hidden is None
                else hidden
            )
            assert h_prev is not None
            h_flat = self.body_gru(body.reshape(bsz * 6, -1), h_prev.reshape(bsz * 6, -1))
            next_hidden = h_flat.view(bsz, 6, -1)
            body = self.gru_norm(body + next_hidden)

        a_wrist = self.wrist_head(body[:, 0, :])  # (B, 5)
        a_thumb = self.thumb_head(body[:, 1, :])  # (B, 5)
        if self.independent_finger_heads:
            a_f4 = torch.cat([head(body[:, 2 + i, :]) for i, head in enumerate(self.finger4_heads)], dim=-1)
        else:
            a_f4 = self.finger4_head(body[:, 2:6, :]).reshape(bsz, 12)
        return torch.tanh(torch.cat([a_wrist, a_thumb, a_f4], dim=-1)), next_hidden

    def forward(self, z_tokens: torch.Tensor, goal_horizon: torch.Tensor) -> torch.Tensor:
        act, _ = self.forward_with_state(z_tokens, goal_horizon, hidden=None)
        return act

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
