"""Goal-Conditioned Part-Isolated Token Controller operating directly in Factorized JEPA latent space."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.controller.config import PolicyArchConfig


class _AcousticDiscrepancyBlock(nn.Module):
    """Symmetric cross-attention between GoalSound and HeardSound tokens using pitch-loudness discrepancy edges."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        # Edge features between event i (query) and event j (key): [dx, |dx|, vel_diff, kv_sustain, kv_valid]
        self.edge_bias = nn.Sequential(nn.Linear(5, 32), nn.SiLU(), nn.Linear(32, n_heads))
        self.edge_val = nn.Sequential(nn.Linear(5, d_model), nn.SiLU(), nn.Linear(d_model, d_model))

    def forward(
        self,
        q_tok: torch.Tensor,
        kv_tok: torch.Tensor,
        q_raw: torch.Tensor,
        kv_raw: torch.Tensor,
    ) -> torch.Tensor:
        # q_tok: (B, Nq, D), kv_tok: (B, Nk, D), q_raw: (B, Nq, 7), kv_raw: (B, Nk, 7)
        bsz, nq, d = q_tok.shape
        nk = kv_tok.shape[1]

        q = self.q_proj(self.norm_q(q_tok)).view(bsz, nq, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(self.norm_kv(kv_tok)).view(bsz, nk, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(self.norm_kv(kv_tok)).view(bsz, nk, self.n_heads, self.d_head).transpose(1, 2)

        dx = kv_raw[:, None, :, 0] - q_raw[:, :, None, 0]
        abs_dx = dx.abs()
        vel_diff = kv_raw[:, None, :, 3] - q_raw[:, :, None, 3]
        kv_sustain = kv_raw[:, None, :, 5].expand(-1, nq, -1)
        kv_valid = kv_raw[:, None, :, 6].expand(-1, nq, -1)
        edge = torch.stack([dx, abs_dx, vel_diff, kv_sustain, kv_valid], dim=-1)

        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        logits = logits + self.edge_bias(edge).permute(0, 3, 1, 2)

        kv_pad = kv_raw[:, :, 6] < 0.5
        all_pad = kv_pad.all(dim=1, keepdim=True)
        safe_pad = kv_pad & (~all_pad)
        logits = logits.masked_fill(safe_pad[:, None, None, :], -1e9)

        attn = F.softmax(logits, dim=-1) * (~all_pad[:, None, None, :]).float()
        val_out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, nq, d)
        e_val = (attn.mean(dim=1).unsqueeze(-1) * self.edge_val(edge)).sum(dim=2)
        return q_tok + self.out_proj(val_out + e_val)


class _PairwiseGeomGoalBlock(nn.Module):
    """Body-to-Goal Cross-Attention with explicit pairwise (finger_i, goal_k) relative geometry bias & edge values."""

    def __init__(self, d_model: int, n_heads: int, dropout: float, edge_dim: int = 6) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.edge_dim = edge_dim
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        # Pairwise edge features: [dx, |dx|, is_black, time_to_onset, (remaining_hold), valid_mask]
        self.edge_bias = nn.Sequential(
            nn.Linear(edge_dim, 32),
            nn.SiLU(),
            nn.Linear(32, n_heads),
        )
        self.edge_val = nn.Sequential(
            nn.Linear(edge_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(
        self,
        body: torch.Tensor,
        goals: torch.Tensor,
        edge_feats: torch.Tensor,
        goal_pad: torch.Tensor,
    ) -> torch.Tensor:
        # body: (B, 6, D), goals: (B, K, D), edge_feats: (B, 6, K, 5), goal_pad: (B, K) True where invalid
        bsz, n_body, d = body.shape
        n_goals = goals.shape[1]

        q = self.q_proj(self.norm_q(body)).view(bsz, n_body, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(self.norm_kv(goals)).view(bsz, n_goals, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(self.norm_kv(goals)).view(bsz, n_goals, self.n_heads, self.d_head).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)  # (B, H, 6, K)
        bias = self.edge_bias(edge_feats).permute(0, 3, 1, 2)  # (B, H, 6, K)
        logits = logits + bias

        # Guard against all-empty goal frames (rest): unmask slot 0 softly and zero out output via valid mask
        all_pad = goal_pad.all(dim=1, keepdim=True)  # (B, 1)
        safe_pad = goal_pad & (~all_pad)
        logits = logits.masked_fill(safe_pad[:, None, None, :], -1e9)

        attn = F.softmax(logits, dim=-1)  # (B, H, 6, K)
        attn = attn * (~all_pad[:, None, None, :]).float()

        # Value aggregation + pairwise edge value injection
        val_out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, n_body, d)
        attn_mean = attn.mean(dim=1)  # (B, 6, K)
        e_val = (attn_mean.unsqueeze(-1) * self.edge_val(edge_feats)).sum(dim=2)  # (B, 6, D)
        return body + self.out_proj(val_out + e_val)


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

        self.use_heard_sound = cfg.use_heard_sound
        if self.use_heard_sound:
            self.heard_encoder = nn.Sequential(
                nn.Linear(cfg.goal_dim, d),
                nn.LayerNorm(d),
                nn.SiLU(),
                nn.Linear(d, d),
            )
            self.heard_type_emb = nn.Parameter(torch.randn(1, 1, d) * 0.02)
            self.goal_to_heard = _AcousticDiscrepancyBlock(d, cfg.n_heads)
            self.heard_to_goal = _AcousticDiscrepancyBlock(d, cfg.n_heads)

        self.blocks = nn.ModuleList(
            [_BodyGoalCrossBlock(d, cfg.n_heads, cfg.ffn_mult, cfg.dropout) for _ in range(cfg.n_layers)]
        )
        self.use_pairwise_geom = cfg.use_pairwise_geom
        if self.use_pairwise_geom:
            self.geom_block = _PairwiseGeomGoalBlock(d, cfg.n_heads, cfg.dropout, edge_dim=cfg.geom_edge_dim)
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
        tip_x_norm: torch.Tensor | None = None,
        heard_sound: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute bounded [-1, 1]^22 motor action and updated per-body GRU hidden state."""
        bsz = z_tokens.shape[0]
        body = self.body_in(z_tokens[:, :6, :])  # (B, 6, d)
        keys = self.key_in(z_tokens[:, 6:, :]) + self.key_type_emb  # (B, 15, d)
        goals = self.goal_encoder(goal_horizon) + self.goal_type_emb  # (B, K, d)

        heard_toks: torch.Tensor | None = None
        heard_pad: torch.Tensor | None = None
        if self.use_heard_sound:
            hs_in = (
                torch.zeros_like(goal_horizon)
                if heard_sound is None
                else heard_sound
            )
            heard_raw_emb = self.heard_encoder(hs_in) + self.heard_type_emb
            goals_enriched = self.goal_to_heard(goals, heard_raw_emb, goal_horizon, hs_in)
            heard_toks = self.heard_to_goal(heard_raw_emb, goals, hs_in, goal_horizon)
            goals = goals_enriched
            heard_pad = hs_in[:, :, 6] < 0.5

        goal_pad = goal_horizon[:, :, 6] < 0.5
        if self.use_pairwise_geom:
            if tip_x_norm is None:
                body_x = torch.zeros(bsz, 6, device=z_tokens.device, dtype=z_tokens.dtype)
            else:
                wrist_x = torch.zeros(bsz, 1, device=z_tokens.device, dtype=z_tokens.dtype)
                body_x = torch.cat([wrist_x, tip_x_norm], dim=1)  # (B, 6)
            goal_x = goal_horizon[:, :, 0]       # (B, K)
            dx = goal_x[:, None, :] - body_x[:, :, None]  # (B, 6, K)
            abs_dx = dx.abs()
            is_blk = goal_horizon[:, :, 2][:, None, :].expand(-1, 6, -1)
            t_on = goal_horizon[:, :, 4][:, None, :].expand(-1, 6, -1)
            valid = goal_horizon[:, :, 6][:, None, :].expand(-1, 6, -1)
            if self.geom_block.edge_dim >= 6:
                rem_hold = goal_horizon[:, :, 5][:, None, :].expand(-1, 6, -1)
                edge_feats = torch.stack([dx, abs_dx, is_blk, t_on, rem_hold, valid], dim=-1)
            else:
                edge_feats = torch.stack([dx, abs_dx, is_blk, t_on, valid], dim=-1)
            body = self.geom_block(body, goals, edge_feats, goal_pad)

        key_pad = torch.zeros(bsz, keys.shape[1], dtype=torch.bool, device=z_tokens.device)
        if heard_toks is not None and heard_pad is not None:
            ctx_pad = torch.cat([goal_pad, heard_pad, key_pad], dim=1)
            context = torch.cat([goals, heard_toks, keys], dim=1)
        else:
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
