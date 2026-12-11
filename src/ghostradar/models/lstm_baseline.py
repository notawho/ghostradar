"""Deterministic 2-layer Multi-Agent LSTM baseline (hidden=256) for Fog-of-War ablation."""

from __future__ import annotations

import torch
from torch import nn

from ghostradar.config import (
    AGENT_FEAT_DIM,
    FEAT_ALIVE,
    FEAT_NX,
    FEAT_NY,
    FEAT_VX,
    FEAT_VY,
    GLOBAL_DIM,
    NUM_AGENTS,
    PRED_DIM,
    T_PRED,
)

HIST_INPUT_DIM = AGENT_FEAT_DIM + 1
_PRED_INDICES = (FEAT_NX, FEAT_NY, FEAT_VX, FEAT_VY)


class MultiAgentLSTMBaseline(nn.Module):
    """Deterministic 2-layer LSTM (hidden=256) multi-agent trajectory & ghost predictor."""

    def __init__(
        self,
        hidden_dim: int = 256,
        num_layers: int = 2,
        t_pred: int = T_PRED,
        pred_dim: int = PRED_DIM,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.t_pred = t_pred
        self.pred_dim = pred_dim

        self.agent_emb = nn.Embedding(NUM_AGENTS, 16)
        self.team_emb = nn.Embedding(2, 8)
        self.side_emb = nn.Embedding(3, 8)

        in_dim = HIST_INPUT_DIM + GLOBAL_DIM + 16 + 8 + 8 + 1
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, t_pred * pred_dim),
        )

    def forward(
        self,
        hist: torch.Tensor,
        obs_mask: torch.Tensor,
        cond: torch.Tensor,
        observer_side: torch.Tensor,
    ) -> torch.Tensor:
        """Predict deterministic [B, 33, 10, 4] states from 4-second Fog-of-War history."""
        bsz, t_hist, n_agents, _ = hist.shape
        device = hist.device
        dtype = hist.dtype

        cond_exp = cond.unsqueeze(2).expand(bsz, t_hist, n_agents, GLOBAL_DIM)
        obs_f = obs_mask.to(dtype=dtype).unsqueeze(-1)

        agent_ids = torch.arange(n_agents, device=device)
        team_ids = (agent_ids >= 5).long()
        a_emb = self.agent_emb(agent_ids).view(1, 1, n_agents, 16).expand(bsz, t_hist, n_agents, 16)
        tm_emb = self.team_emb(team_ids).view(1, 1, n_agents, 8).expand(bsz, t_hist, n_agents, 8)
        s_emb = (
            self.side_emb(observer_side.long())
            .view(bsz, 1, 1, 8)
            .expand(bsz, t_hist, n_agents, 8)
        )

        x = torch.cat([hist, cond_exp, a_emb, tm_emb, s_emb, obs_f], dim=-1)
        x_proj = self.in_proj(x)  # [B, T_hist, 10, H]

        # Run 2-layer LSTM over T_hist per agent
        seq = x_proj.permute(0, 2, 1, 3).reshape(bsz * n_agents, t_hist, self.hidden_dim)
        lstm_out, _ = self.lstm(seq)
        h_agent = lstm_out[:, -1, :].view(bsz, n_agents, self.hidden_dim)  # [B, 10, H]

        # Cross-agent team context pooling
        ct_ctx = h_agent[:, :5, :].mean(dim=1, keepdim=True).expand(bsz, n_agents, self.hidden_dim)
        t_ctx = h_agent[:, 5:, :].mean(dim=1, keepdim=True).expand(bsz, n_agents, self.hidden_dim)
        fused = torch.cat([h_agent, ct_ctx, t_ctx], dim=-1)  # [B, 10, 3*H]

        out = self.head(fused).view(bsz, n_agents, self.t_pred, self.pred_dim)
        return out.permute(0, 2, 1, 3).contiguous()  # [B, 33, 10, 4]

    @torch.no_grad()
    def predict(
        self,
        hist: torch.Tensor,
        obs_mask: torch.Tensor,
        cond: torch.Tensor,
        observer_side: torch.Tensor,
        clamp_observed: bool = True,
    ) -> torch.Tensor:
        """Deterministic inference returning [B, 33, 10, 4] with legal t=0 & dead clamping."""
        y = self.forward(hist, obs_mask, cond, observer_side)
        y_pos = y[..., :2].clamp(-1.0, 1.0)
        y = torch.cat([y_pos, y[..., 2:]], dim=-1)

        if not clamp_observed:
            return y

        alive_t0 = hist[:, -1, :, FEAT_ALIVE] > 0.5  # [B, 10]
        dead_t0 = (~alive_t0).unsqueeze(1).unsqueeze(-1)  # [B, 1, 10, 1]
        obs_t0 = obs_mask[:, -1].bool().unsqueeze(-1)  # [B, 10, 1]

        known_t0 = hist[:, -1, :, _PRED_INDICES].clone()
        known_t0[..., 2:] = torch.where(alive_t0.unsqueeze(-1), known_t0[..., 2:], 0.0)

        y = y.clone()
        y[:, 0, :, :] = torch.where(obs_t0, known_t0, y[:, 0, :, :])
        y = torch.where(dead_t0, known_t0.unsqueeze(1).expand_as(y), y)
        return y


def compute_lstm_loss(
    model: MultiAgentLSTMBaseline,
    batch: dict[str, torch.Tensor],
    ghost_t0_weight: float = 4.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute masked MSE trajectory & ghost loss on active living agents."""
    hist = batch["hist"]
    y_true = batch["fut"]
    fut_alive = batch["fut_alive"]
    obs_mask = batch["obs_mask"]
    cond = batch["cond"]
    observer_side = batch["observer_side"]

    obs_t0 = obs_mask[:, -1].bool()
    alive_t0 = hist[:, -1, :, FEAT_ALIVE] > 0.5
    dead_t0 = ~alive_t0

    clamped_mask = torch.zeros_like(fut_alive, dtype=torch.bool)
    clamped_mask[:, 0, :] = obs_t0
    clamped_mask = clamped_mask | dead_t0.unsqueeze(1)

    y_pred = model(hist, obs_mask, cond, observer_side)
    sq_err = (y_pred.float() - y_true.float()).pow(2).mean(dim=-1)  # [B, 33, 10]

    active_mask = ((fut_alive > 0.5) & (~clamped_mask)).float()
    weights = active_mask.clone()
    weights[:, 0, :] = weights[:, 0, :] * ghost_t0_weight

    loss = (sq_err * weights).sum() / weights.sum().clamp_min(1.0)
    return loss, {"loss": float(loss.detach().item())}
