"""Phase 12 Pure-PyTorch Adaptive Spatiotemporal Graph Neural Network (ST-GNN) Architectures.

Zero external GNN library dependencies (no PyG / DGL). Fully vectorized over
[B_weeks, N=603, ...] weekly graph batches with padded neighbor tables [N, K_max].
Strict architectural guarantees:
  - Zero self-loops in neighborhood aggregation (j != i enforced by graph mask).
  - Explicit isolated-node protection: degree-0 nodes receive exact z_{i,t} = 0 and g_{i,t} = 1,
    with zero NaN/Inf in forward or backward pass.
  - Anti-drift NB2 Dual-Head:
      * Mean head outputs log(mu) (or residual delta_log_mu on top of leak-free XGB OOF log_mu).
      * Dispersion head uses low-dim stable local features (Phase 10B E3 lesson),
        zero-initialized around per-quarter global log(alpha_q), smoothly bounded in [1e-4, 20.0].
  - Ablation spectrum:
      G0       : Temporal GRU only (no spatial aggregation)
      G1       : GRU + Mean GraphSAGE (uniform neighbor mean + fixed fusion)
      G2       : GRU + Multi-head GAT (standard learned edge attention + fixed fusion)
      G3       : GRU + Distance/Similarity Attention (Q*K/sqrt(d) - beta*d + gamma*s, NO gate)
      G4       : GRU + Distance/Similarity Attention + Adaptive Gate (main candidate)
      G5       : Identical to G4 on degree/spectrum-preserving rewired graph (geographic negative control)
      G6       : Parameter-matched GRU + FFN (no graph; |params(G6) - params(G4)| / params(G4) <= 2%)
      G4-Unc   : G4 + Uncertainty-aware attention (-lambda * u_{j,t}, lambda = softplus >= 0)
      G4-Resid : G4 learning regularized log-mean residual over leak-free XGBoost OOF predictions
      G4-Plus  : G4 with aligned non-spatial info set (F0 + M1 macro + F4 local EB/unc; still no S1)
      G4-B5    : G4 trained with Phase 11B closed-form Beta-Binomial moment-matching alpha_eff
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

ALPHA_MIN = 1e-4
ALPHA_MAX = 20.0
LOG_MU_MIN = -8.0
LOG_MU_MAX = 6.0


def count_trainable_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def _masked_softmax_isolated_safe(
    logits: torch.Tensor,
    nbr_mask: torch.Tensor,
    has_nbr: torch.Tensor,
) -> torch.Tensor:
    """Numerically stable masked softmax over last dim (K), returning exact 0 for isolated nodes.

    Args:
        logits  : [..., N, K]
        nbr_mask: [N, K] bool
        has_nbr : [N] bool
    Returns:
        attn    : [..., N, K] summing to 1.0 on connected nodes and 0.0 on isolated nodes.
    """
    mask = nbr_mask
    while mask.ndim < logits.ndim:
        mask = mask.unsqueeze(0)
    hn = has_nbr
    while hn.ndim < logits.ndim - 1:
        hn = hn.unsqueeze(0)
    hn = hn.unsqueeze(-1)  # [..., N, 1]

    # Replace masked entries with large negative finite value (avoid -inf -> 0/0 NaN for isolated rows)
    safe_logits = logits.masked_fill(~mask, -1e9)
    max_val = safe_logits.max(dim=-1, keepdim=True).values
    # For isolated nodes, max_val is -1e9; subtracting keeps exp finite, then mask zeroes all entries
    exp_w = torch.exp(safe_logits - max_val) * mask.to(logits.dtype)
    denom = exp_w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    attn = (exp_w / denom) * hn.to(logits.dtype)
    return attn


class MeanGraphSAGELayer(nn.Module):
    """G1: Uniform unweighted neighbor mean aggregation (j != i), isolated-node safe."""

    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,
        nbr_idx: torch.Tensor,
        nbr_mask: torch.Tensor,
        has_nbr: torch.Tensor,
        nbr_dist: torch.Tensor | None = None,
        nbr_sim: torch.Tensor | None = None,
        u_node: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # h: [B, N, D]
        v = self.v_proj(h)  # [B, N, D]
        v_nbr = v[:, nbr_idx, :]  # [B, N, K, D]
        mask_f = nbr_mask.to(h.dtype)  # [N, K]
        deg = mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)  # [N, 1]
        weights = (mask_f / deg) * has_nbr.to(h.dtype).unsqueeze(-1)  # [N, K]
        z = torch.einsum("nk,bnkd->bnd", weights, v_nbr)
        z = self.dropout(self.o_proj(z)) * has_nbr.to(h.dtype).view(1, -1, 1)
        attn_out = weights.unsqueeze(0).expand(h.shape[0], -1, -1)  # [B, N, K]
        return z, attn_out


class GATLayer(nn.Module):
    """G2: Pure-PyTorch multi-head Graph Attention (Velickovic et al.), masked softmax, isolated-node safe."""

    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.w_proj = nn.Linear(d_model, d_model, bias=False)
        self.a_src = nn.Parameter(torch.empty(n_heads, self.d_head))
        self.a_dst = nn.Parameter(torch.empty(n_heads, self.d_head))
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)
        self.o_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,
        nbr_idx: torch.Tensor,
        nbr_mask: torch.Tensor,
        has_nbr: torch.Tensor,
        nbr_dist: torch.Tensor | None = None,
        nbr_sim: torch.Tensor | None = None,
        u_node: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, N, _ = h.shape
        H, Dh = self.n_heads, self.d_head
        wh = self.w_proj(h).view(B, N, H, Dh)  # [B, N, H, Dh]
        s_src = torch.einsum("bnhd,hd->bhn", wh, self.a_src)
        s_dst = torch.einsum("bnhd,hd->bhn", wh, self.a_dst)  # [B, H, N]
        # Gather neighbor dst scores: [B, H, N, K]
        e = F.leaky_relu(s_src.unsqueeze(-1) + s_dst[:, :, nbr_idx], negative_slope=0.2)
        attn = _masked_softmax_isolated_safe(e, nbr_mask, has_nbr)  # [B, H, N, K]
        attn_drop = self.dropout(attn)

        wh_h = wh.permute(0, 2, 1, 3)  # [B, H, N, Dh]
        wh_nbr = wh_h[:, :, nbr_idx, :]  # [B, H, N, K, Dh]
        z = torch.einsum("bhnk,bhnkd->bhnd", attn_drop, wh_nbr)  # [B, H, N, Dh]
        z = z.permute(0, 2, 1, 3).reshape(B, N, self.d_model)
        z = self.dropout(self.o_proj(z)) * has_nbr.to(h.dtype).view(1, -1, 1)
        return z, attn.mean(dim=1)  # mean attention across heads [B, N, K]


class DistSimUncAttentionLayer(nn.Module):
    """G3 / G4 / G4-Unc: Scaled dot-product spatial attention with distance, similarity & optional uncertainty.

    e_{ij,t}^{(h)} = (Q_i^T K_j)/sqrt(d_h) - beta * d_{ij} + gamma * s_{ij,t} [- lambda * u_{j,t}]
    where beta = softplus(raw_beta) >= 0, lambda = softplus(raw_lambda) >= 0.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        dropout: float = 0.1,
        use_uncertainty: bool = False,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.d_head)
        self.use_uncertainty = use_uncertainty

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

        # Learnable interpretable spatial physics parameters
        self.raw_beta = nn.Parameter(torch.tensor(0.0))  # softplus(0) ~= 0.693 >= 0
        self.gamma = nn.Parameter(torch.tensor(0.0))     # signed similarity weight
        if use_uncertainty:
            self.raw_lambda = nn.Parameter(torch.tensor(-1.0))  # softplus(-1) ~= 0.313 >= 0
        else:
            self.register_parameter("raw_lambda", None)

    @property
    def beta(self) -> torch.Tensor:
        return F.softplus(self.raw_beta)

    @property
    def lam(self) -> torch.Tensor | None:
        return F.softplus(self.raw_lambda) if self.raw_lambda is not None else None

    def forward(
        self,
        h: torch.Tensor,
        nbr_idx: torch.Tensor,
        nbr_mask: torch.Tensor,
        has_nbr: torch.Tensor,
        nbr_dist: torch.Tensor,
        nbr_sim: torch.Tensor,
        u_node: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, N, _ = h.shape
        H, Dh = self.n_heads, self.d_head

        q = self.q_proj(h).view(B, N, H, Dh).permute(0, 2, 1, 3)  # [B, H, N, Dh]
        k = self.k_proj(h).view(B, N, H, Dh).permute(0, 2, 1, 3)  # [B, H, N, Dh]
        v = self.v_proj(h).view(B, N, H, Dh).permute(0, 2, 1, 3)  # [B, H, N, Dh]

        k_nbr = k[:, :, nbr_idx, :]  # [B, H, N, K, Dh]
        v_nbr = v[:, :, nbr_idx, :]  # [B, H, N, K, Dh]

        # Dot-product logits: [B, H, N, K]
        logits = torch.einsum("bhnd,bhnkd->bhnk", q, k_nbr) * self.scale
        # Add -beta * d_{ij} + gamma * s_{ij,t}
        beta_val = self.beta
        logits = logits - beta_val * nbr_dist.view(1, 1, N, -1) + self.gamma * nbr_sim.unsqueeze(1)

        if self.use_uncertainty:
            assert u_node is not None, "G4-Unc requires u_node [B, N]"
            u_nbr = u_node[:, nbr_idx]  # [B, N, K]
            logits = logits - self.lam * u_nbr.unsqueeze(1)

        attn = _masked_softmax_isolated_safe(logits, nbr_mask, has_nbr)  # [B, H, N, K]
        attn_drop = self.dropout(attn)

        z = torch.einsum("bhnk,bhnkd->bhnd", attn_drop, v_nbr)
        z = z.permute(0, 2, 1, 3).reshape(B, N, self.d_model)
        z = self.dropout(self.o_proj(z)) * has_nbr.to(h.dtype).view(1, -1, 1)
        return z, attn.mean(dim=1)  # [B, N, K]


class AntiDriftDispersionHead(nn.Module):
    """Low-dimensional local dispersion head anchored at per-quarter global log(alpha_q).

    Designed from Phase 10B E3 lessons to prevent 2018Q4 macro-drift dispersion blow-up:
      - Takes only stable local features + detached log(mu_hat).
      - Final layer initialized to 0 so epoch 0 starts cleanly at global alpha_q.
      - Smooth tanh-bounded log shift ensures alpha in [1e-4, 20.0] with finite gradients everywhere.
    """

    def __init__(self, disp_dim: int, hidden: int = 16, max_log_shift: float = 3.5):
        super().__init__()
        self.max_log_shift = float(max_log_shift)
        self.net = nn.Sequential(
            nn.Linear(disp_dim + 1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x_disp: torch.Tensor, log_mu: torch.Tensor, log_alpha_base: float) -> torch.Tensor:
        # Detach log_mu so dispersion head cannot distort mean head gradients through scale coupling
        inp = torch.cat([x_disp, log_mu.detach().unsqueeze(-1)], dim=-1)
        raw = self.net(inp).squeeze(-1)
        shift = self.max_log_shift * torch.tanh(raw / self.max_log_shift)
        log_alpha = float(log_alpha_base) + shift
        alpha = torch.exp(log_alpha).clamp(min=ALPHA_MIN, max=ALPHA_MAX)
        return alpha


@dataclass
class STGNNOutput:
    mu: torch.Tensor              # [B, N] float32 > 0
    alpha: torch.Tensor           # [B, N] float32 in [1e-4, 20]
    log_mu: torch.Tensor          # [B, N] float32
    delta_log_mu: torch.Tensor | None  # [B, N] float32 for G4-Resid
    gate: torch.Tensor | None     # [B, N, D] float32 for gated models
    attn: torch.Tensor | None     # [B, N, K] float32 mean head attention weights
    z: torch.Tensor | None        # [B, N, D] float32 neighbor aggregation vector


class AdaptiveSTGNN(nn.Module):
    """Unified Phase 12 ST-GNN supporting G0-G6, G4-Unc, G4-Resid, G4-Plus, and G4-B5."""

    def __init__(
        self,
        arch: str,
        seq_channels: int = 5,
        node_dim: int = 10,
        disp_dim: int = 9,
        n_nodes: int = 603,
        emb_dim: int = 8,
        gru_hidden: int = 32,
        d_model: int = 48,
        n_heads: int = 4,
        dropout: float = 0.1,
        init_log_mu: float = 0.0,
        g6_ffn_hidden: int | None = None,
    ):
        super().__init__()
        self.arch = arch
        self.n_nodes = n_nodes
        self.d_model = d_model
        self.is_residual = arch == "G4-Resid"
        self.use_gate = arch in ("G4", "G5", "G4-Unc", "G4-Resid", "G4-Plus", "G4-B5")
        self.use_spatial = arch not in ("G0", "G6")
        self.use_uncertainty = arch == "G4-Unc"

        self.node_emb = nn.Embedding(n_nodes, emb_dim)
        self.gru = nn.GRU(input_size=seq_channels, hidden_size=gru_hidden, num_layers=1, batch_first=True)
        self.in_proj = nn.Sequential(
            nn.Linear(gru_hidden + node_dim + emb_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

        # Spatial module (Post-GRU)
        if arch == "G1":
            self.spatial = MeanGraphSAGELayer(d_model, dropout=dropout)
            self.fixed_fuse = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.SiLU(), nn.Dropout(dropout))
        elif arch == "G2":
            self.spatial = GATLayer(d_model, n_heads=n_heads, dropout=dropout)
            self.fixed_fuse = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.SiLU(), nn.Dropout(dropout))
        elif arch == "G3":
            self.spatial = DistSimUncAttentionLayer(d_model, n_heads=n_heads, dropout=dropout, use_uncertainty=False)
            self.fixed_fuse = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.SiLU(), nn.Dropout(dropout))
        elif self.use_gate:
            self.spatial = DistSimUncAttentionLayer(
                d_model, n_heads=n_heads, dropout=dropout, use_uncertainty=self.use_uncertainty
            )
            self.gate_proj = nn.Linear(2 * d_model, d_model)
            # Initialize bias to +1.0 -> sigmoid(1.0) ~= 0.73 self-retention at epoch 0
            nn.init.constant_(self.gate_proj.bias, 1.0)
        elif arch == "G6":
            # Capacity-matched temporal FFN (no spatial message passing)
            ffn_h = g6_ffn_hidden if g6_ffn_hidden is not None else self._match_g4_ffn_hidden(
                seq_channels, node_dim, disp_dim, n_nodes, emb_dim, gru_hidden, d_model, n_heads
            )
            self.g6_ffn = nn.Sequential(
                nn.Linear(d_model, ffn_h),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(ffn_h, d_model),
                nn.Dropout(dropout),
            )
        elif arch == "G0":
            pass
        else:
            raise ValueError(f"Unknown Phase 12 architecture: {arch}")

        self.post_norm = nn.LayerNorm(d_model)
        self.mean_head = nn.Linear(d_model, 1)
        if self.is_residual:
            nn.init.zeros_(self.mean_head.weight)
            nn.init.zeros_(self.mean_head.bias)
        else:
            nn.init.constant_(self.mean_head.bias, float(init_log_mu))

        self.disp_head = AntiDriftDispersionHead(disp_dim=disp_dim, hidden=16)
        self.register_buffer("node_ids", torch.arange(n_nodes, dtype=torch.long), persistent=False)

    @staticmethod
    def _match_g4_ffn_hidden(
        seq_channels: int,
        node_dim: int,
        disp_dim: int,
        n_nodes: int,
        emb_dim: int,
        gru_hidden: int,
        d_model: int,
        n_heads: int,
    ) -> int:
        # G4 extra spatial params over G0:
        # q,k,v (3*D*D) + o (D*D + D) + beta,gamma (2) + gate_proj (2*D*D + D) = 6*D^2 + 2*D + 2
        # G6 FFN params: Linear(D, H) + Linear(H, D) = 2*D*H + H + D
        target_extra = 6 * d_model * d_model + 2 * d_model + 2
        h = int(round((target_extra - d_model) / (2 * d_model + 1)))
        return max(h, 16)

    def param_groups(self, lr: float = 1.5e-3, wd_backbone: float = 1e-2, wd_disp: float = 5e-2) -> list[dict]:
        """Separate weight-decay groups (stronger regularization on dispersion head & residual head)."""
        disp_ids = {id(p) for p in self.disp_head.parameters()}
        resid_ids = {id(p) for p in self.mean_head.parameters()} if self.is_residual else set()
        strong_ids = disp_ids | resid_ids

        decay_main, no_decay_main, strong_params = [], [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if id(p) in strong_ids:
                strong_params.append(p)
            elif p.ndim <= 1 or name.endswith(".bias") or "raw_beta" in name or "gamma" in name or "raw_lambda" in name:
                no_decay_main.append(p)
            else:
                decay_main.append(p)

        return [
            {"params": decay_main, "lr": lr, "weight_decay": wd_backbone},
            {"params": no_decay_main, "lr": lr, "weight_decay": 0.0},
            {"params": strong_params, "lr": lr, "weight_decay": wd_disp},
        ]

    def get_spatial_params(self) -> dict[str, float]:
        out: dict[str, float] = {}
        if hasattr(self, "spatial") and isinstance(self.spatial, DistSimUncAttentionLayer):
            out["beta"] = float(self.spatial.beta.detach().item())
            out["gamma"] = float(self.spatial.gamma.detach().item())
            if self.spatial.lam is not None:
                out["lambda"] = float(self.spatial.lam.detach().item())
        return out

    def forward(
        self,
        x_seq: torch.Tensor,
        x_node: torch.Tensor,
        x_disp: torch.Tensor,
        log_alpha_base: float,
        nbr_idx: torch.Tensor | None = None,
        nbr_mask: torch.Tensor | None = None,
        has_nbr: torch.Tensor | None = None,
        nbr_dist: torch.Tensor | None = None,
        nbr_sim: torch.Tensor | None = None,
        u_node: torch.Tensor | None = None,
        base_log_mu: torch.Tensor | None = None,
    ) -> STGNNOutput:
        # x_seq : [B, N, L, C_seq]
        # x_node: [B, N, C_node]
        # x_disp: [B, N, C_disp]
        B, N, L, C = x_seq.shape
        gru_in = x_seq.reshape(B * N, L, C)
        _, h_last = self.gru(gru_in)  # [1, B*N, gru_hidden]
        h_gru = h_last.squeeze(0).reshape(B, N, -1)

        emb = self.node_emb(self.node_ids[:N]).unsqueeze(0).expand(B, -1, -1)
        h = self.in_proj(torch.cat([h_gru, x_node, emb], dim=-1))  # [B, N, D]

        z: torch.Tensor | None = None
        attn: torch.Tensor | None = None
        gate: torch.Tensor | None = None

        if self.arch == "G0":
            h_tilde = h
        elif self.arch == "G6":
            h_tilde = h + self.g6_ffn(h)
        else:
            assert nbr_idx is not None and nbr_mask is not None and has_nbr is not None
            z, attn = self.spatial(
                h,
                nbr_idx=nbr_idx,
                nbr_mask=nbr_mask,
                has_nbr=has_nbr,
                nbr_dist=nbr_dist,
                nbr_sim=nbr_sim,
                u_node=u_node,
            )
            hn_f = has_nbr.to(h.dtype).view(1, N, 1)
            # Strict isolated-node protection: z = 0 on degree-0 nodes
            z = z * hn_f

            if self.use_gate:
                raw_g = torch.sigmoid(self.gate_proj(torch.cat([h, z], dim=-1)))
                # Strict isolated-node protection: g = 1.0 on degree-0 nodes -> h_tilde == h
                gate = torch.where(has_nbr.view(1, N, 1), raw_g, torch.ones_like(raw_g))
                h_tilde = gate * h + (1.0 - gate) * z
            else:
                # Fixed fusion for G1 / G2 / G3 (no adaptive gate); isolated nodes keep h
                fused = h + self.fixed_fuse(torch.cat([h, z], dim=-1))
                h_tilde = torch.where(has_nbr.view(1, N, 1), fused, h)

        h_out = self.post_norm(h_tilde)

        if self.is_residual:
            assert base_log_mu is not None, "G4-Resid requires base_log_mu [B, N]"
            raw_delta = self.mean_head(h_out).squeeze(-1)
            delta_log_mu = 2.0 * torch.tanh(raw_delta / 2.0)
            log_mu = (base_log_mu + delta_log_mu).clamp(min=LOG_MU_MIN, max=LOG_MU_MAX)
        else:
            delta_log_mu = None
            log_mu = self.mean_head(h_out).squeeze(-1).clamp(min=LOG_MU_MIN, max=LOG_MU_MAX)

        mu = torch.exp(log_mu)
        alpha = self.disp_head(x_disp, log_mu, log_alpha_base)
        return STGNNOutput(
            mu=mu,
            alpha=alpha,
            log_mu=log_mu,
            delta_log_mu=delta_log_mu,
            gate=gate,
            attn=attn,
            z=z,
        )
