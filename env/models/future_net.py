"""
@file future_net.py
@brief SchedulingNetwork with a future-job encoder (2026-10-15, rq2-oracle-bc-future): a second encoder over the
       future job table (des_twin.future_table, obs key "future_job_table"), concatenated with the five state
       embeddings before the fusion head.

@details Three future encoders (FUTURE_ENCODERS), all with a 128-D output that joins the 560-D state embedding, so the
fusion head is 688 -> 512 -> 256 and can mix the future with the current state (the 15 look-ahead features of
rq3-lookahead were appended after the fusion head instead):
  - "pool" (2026-10-15): the live job table's set encoder (models.encoder.SetEncoder: shared row MLP, masked mean + max
    pool, projection) with its own weights. Rows never interact before pooling.
  - "attn" (2026-12-10, rq2-oracle-bc-attn): self-attention over the future rows, so arriving jobs are compared with
    each other before pooling.
  - "joint" (2026-12-10): self-attention over the live job rows and the future rows together (a learned type
    embedding tells them apart), so a waiting job can be compared with the jobs about to arrive. Pooled separately over
    the future rows, the live rows and the live decision candidates.
The attention encoders follow Zhao et al. 2024 (IEEE T-ASE 21(3), doi:10.1109/TASE.2023.3271666): attention layers
over per-job vectors, then a learned-query attention pooling (their eq. 11-12). Differences: pre-LayerNorm blocks (no
BatchNorm, which this stack dropped on 10-01), mean + max pooled next to the attention pooling, a learned null token so
an empty table is well defined, and rows that are padding are dropped before attention (cost grows with the rows that
are present, not with the caps).

Everything after the fusion head is SchedulingNetwork's, including the optional policy / critic look-ahead inputs.
Built only from torch and names that exist in every v5 code snapshot (config, models.encoder, models.actor_critic,
models.network), so an experiment can load this file on top of a frozen snapshot (results/<name>/code).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import FusionConfig
from models.actor_critic import FusionHead
from models.encoder import SetEncoder
from models.network import SchedulingNetwork

FUTURE_OBS_KEY = "future_job_table"
FUTURE_SET_OUT = 128
FUTURE_ENCODERS = ("pool", "attn", "joint")
## @brief Default attention size: model width, heads, layers, feed-forward width.
ATTN_DEFAULT = (64, 4, 2, 128)


def _masked_mean_max(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """@brief Masked mean and max over the row axis (models.encoder's pooling): (B, R, D), (B, R) -> (B, 2D), 0 when
    no row is selected."""
    m = mask.unsqueeze(-1)
    mean = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
    mx = h.masked_fill(m == 0, torch.finfo(h.dtype).min).max(dim=1).values
    mx = torch.where(mask.sum(dim=1, keepdim=True) > 0, mx, torch.zeros_like(mx))
    return torch.cat([mean, mx], dim=-1)


def _present_first(table: torch.Tensor, present_col: int, keep_min: int = 1):
    """@brief The table's present rows first, cut to the most present rows in the batch.

    @return (rows (B, R', F), present mask (B, R') as float). Attention and pooling do not depend on row order, so
            only padding is dropped.
    """
    present = table[..., present_col] > 0.5
    n = max(int(present.sum(dim=1).max().item()) if table.shape[1] else 0, keep_min)
    n = min(n, table.shape[1]) if table.shape[1] else 0
    order = torch.argsort((~present).to(torch.int8), dim=1, stable=True)[:, :n]
    rows = torch.gather(table, 1, order.unsqueeze(-1).expand(-1, -1, table.shape[-1]))
    return rows, torch.gather(present, 1, order).to(table.dtype)


class AttentionBlock(nn.Module):
    """@brief Pre-LayerNorm transformer block: masked multi-head self-attention, then a feed-forward layer, each with a
    residual. Written with F.scaled_dot_product_attention so rollouts (no grad) and updates compute the same numbers
    (nn.MultiheadAttention switches to a fused kernel in eval mode)."""

    def __init__(self, dim: int, heads: int, ff: int):
        super().__init__()
        if dim % heads:
            raise ValueError(f"attention width {dim} is not a multiple of {heads} heads")
        self.heads = heads
        self.ln1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, ff), nn.SiLU(), nn.Linear(ff, dim))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """@param x  (B, T, D). @param mask  (B, T) bool, True for tokens that take part (at least one per row)."""
        b, t, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
        x = x + self.out(a.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(self.ln2(x))


class AttentionPool(nn.Module):
    """@brief Learned-query attention pooling over the selected rows (Zhao et al. 2024, eq. 11-12): weights
    softmax(k(h) . query), output the weighted sum; 0 when no row is selected."""

    def __init__(self, dim: int):
        super().__init__()
        self.key = nn.Linear(dim, dim, bias=False)
        self.query = nn.Parameter(torch.randn(dim) / math.sqrt(dim))

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        s = (self.key(h) @ self.query) / math.sqrt(h.shape[-1])
        w = torch.softmax(s.masked_fill(mask == 0, -1e9), dim=1) * mask   # all masked: uniform * 0 = 0, no NaN
        return (w.unsqueeze(-1) * h).sum(dim=1)


class AttentionFutureEncoder(nn.Module):
    """@brief Self-attention encoder over the future job table ("attn") or over the live job table and the future table
    together ("joint"); output (B, out_dim) like SetEncoder's.

    @details Tokens: a learned null token (always present, so attention is defined on an empty table), then the present
    rows of each table, each embedded by its own row MLP plus a learned type vector. After the blocks and a final
    LayerNorm, each segment (future rows; for "joint" also live rows and live decision candidates) is pooled three ways
    (attention pooling, mean, max) and the pooled vectors are projected to out_dim.
    """

    def __init__(self, future_features: int, out_dim: int, joint: bool = False, live_features: int = None,
                 dim: int = ATTN_DEFAULT[0], heads: int = ATTN_DEFAULT[1], layers: int = ATTN_DEFAULT[2],
                 ff: int = ATTN_DEFAULT[3], future_present_col: int = 0, live_present_col: int = None,
                 live_candidate_col: int = None):
        super().__init__()
        self.joint = bool(joint)
        self.future_present_col = future_present_col
        self.fut_mlp = nn.Sequential(nn.Linear(future_features, dim), nn.SiLU(), nn.Linear(dim, dim))
        n_seg = 1
        if self.joint:
            from config import JOB_CANDIDATE_COL, JOB_FEATURES, JOB_PRESENT_COL
            self.live_present_col = JOB_PRESENT_COL if live_present_col is None else live_present_col
            self.live_candidate_col = JOB_CANDIDATE_COL if live_candidate_col is None else live_candidate_col
            self.live_mlp = nn.Sequential(nn.Linear(live_features or JOB_FEATURES, dim), nn.SiLU(), nn.Linear(dim, dim))
            n_seg = 3
        ## @brief Learned type vectors: 0 null token, 1 future row, 2 live row.
        self.type_emb = nn.Parameter(torch.zeros(3, dim))
        self.null = nn.Parameter(torch.randn(dim) * 0.02)
        self.blocks = nn.ModuleList([AttentionBlock(dim, heads, ff) for _ in range(layers)])
        self.ln = nn.LayerNorm(dim)
        self.pools = nn.ModuleList([AttentionPool(dim) for _ in range(n_seg)])
        self.proj = nn.Sequential(nn.Linear(3 * dim * n_seg, out_dim), nn.LayerNorm(out_dim), nn.SiLU())
        ## @brief Heads, saved with the weights (network_for reads it back; the widths come from the weight shapes).
        self.register_buffer("n_heads", torch.tensor(int(heads)))

    def forward(self, future: torch.Tensor, live: torch.Tensor = None) -> torch.Tensor:
        """@param future  (B, R, F) future job table. @param live  (B, J, JOB_FEATURES) live job table ("joint")."""
        b = future.shape[0]
        fut, fmask = _present_first(future, self.future_present_col)
        parts = [self.null.expand(b, 1, -1) + self.type_emb[0], self.fut_mlp(fut) + self.type_emb[1]]
        masks = [torch.ones(b, 1, dtype=future.dtype, device=future.device), fmask]
        if self.joint:
            if live is None:
                raise ValueError("the joint future encoder needs the live job table")
            liv, lmask = _present_first(live.to(future.dtype), self.live_present_col)
            cmask = lmask * (liv[..., self.live_candidate_col] > 0.5).to(future.dtype)
            parts.append(self.live_mlp(liv) + self.type_emb[2])
            masks.append(lmask)
        x, mask = torch.cat(parts, dim=1), torch.cat(masks, dim=1)
        for blk in self.blocks:
            x = blk(x, mask > 0.5)
        x = self.ln(x)
        nf = fut.shape[1]
        h_f = x[:, 1:1 + nf]
        segs = [(h_f, fmask)]
        if self.joint:
            h_l = x[:, 1 + nf:]
            segs += [(h_l, lmask), (h_l, cmask)]
        pooled = [torch.cat([pool(h, m), _masked_mean_max(h, m)], dim=-1) for pool, (h, m) in zip(self.pools, segs)]
        return self.proj(torch.cat(pooled, dim=-1))


class FutureSchedulingNetwork(SchedulingNetwork):
    """@brief SchedulingNetwork whose fused features also encode obs["future_job_table"] (rows, features), and for the
    "joint" encoder obs["job_table"] a second time, together with it."""

    def __init__(self, encoder_cfg=None, fusion_cfg=None, ac_cfg=None, future_features: int = None,
                 future_out: int = FUTURE_SET_OUT, future_encoder: str = "pool", attn=None):
        """@param future_encoder  One of FUTURE_ENCODERS. @param attn  (dim, heads, layers, ff) of an attention
        encoder; None = ATTN_DEFAULT."""
        super().__init__(encoder_cfg, fusion_cfg, ac_cfg)
        if future_encoder not in FUTURE_ENCODERS:
            raise ValueError(f"future encoder {future_encoder!r} is not one of {FUTURE_ENCODERS}")
        if future_features is None:
            from des_twin.future_table import FUTURE_JOB_FEATURES
            future_features = FUTURE_JOB_FEATURES
        from des_twin.future_table import FUTURE_PRESENT_COL
        fusion_cfg = fusion_cfg or FusionConfig()
        self.future_features, self.future_out = int(future_features), int(future_out)
        self.future_kind = future_encoder
        self.future_attn = tuple(int(v) for v in (attn or ATTN_DEFAULT)) if future_encoder != "pool" else None
        if future_encoder == "pool":
            ## @brief Encoder of the future job table (-> future_out).
            self.future_encoder = SetEncoder(self.future_features, self.future_out, self.encoder_cfg.set_row_hidden,
                                             present_col=FUTURE_PRESENT_COL, candidate_col=None)
        else:
            dim, heads, layers, ff = self.future_attn
            self.future_encoder = AttentionFutureEncoder(self.future_features, self.future_out,
                                                         joint=future_encoder == "joint", dim=dim, heads=heads,
                                                         layers=layers, ff=ff, future_present_col=FUTURE_PRESENT_COL)
        ## @brief Fusion over the state embedding and the future embedding.
        self.fusion = FusionHead(input_dim=self.encoder_cfg.concat_dim + self.future_out,
                                 hidden_dim=fusion_cfg.hidden_dim, output_dim=fusion_cfg.output_dim)

    def _future_embedding(self, obs: dict) -> torch.Tensor:
        table = obs.get(FUTURE_OBS_KEY)
        if table is None:
            raise ValueError(f"this policy reads the future job table (obs '{FUTURE_OBS_KEY}'), but the observation has "
                             "none: build it with des_twin.future_table on the twin")
        table = table.to(torch.float32)
        if self.future_kind == "joint":
            return self.future_encoder(table, obs["job_table"].to(torch.float32))
        return self.future_encoder(table)

    def _features(self, obs: dict) -> torch.Tensor:
        fused = self.fusion(torch.cat([self.encoder(obs), self._future_embedding(obs)], dim=-1))
        if self.ac_cfg.policy_extra_dim:
            extra = obs.get("critic_lookahead")
            if extra is None:
                raise ValueError("this policy reads look-ahead features (obs 'critic_lookahead'), but the observation "
                                 "has none: train / evaluate with --policy-lookahead on the twin")
            fused = torch.cat([fused, extra.to(fused.dtype)], dim=-1)
        return fused

    def get_param_summary(self) -> dict:
        out = super().get_param_summary()
        out[f"future_encoder ({self.future_kind})"] = sum(p.numel() for p in self.future_encoder.parameters())
        out["total"] = sum(p.numel() for p in self.parameters())
        return out


def reads_future_table(state_dict: dict) -> bool:
    """@brief Whether a saved model has a future-job encoder (load it as FutureSchedulingNetwork)."""
    return any(k.startswith("future_encoder.") for k in state_dict)


def future_encoder_of(state_dict: dict):
    """@brief The future encoder of a saved model ("pool", "attn" or "joint"), or None when it reads no table."""
    if not reads_future_table(state_dict):
        return None
    if any(k.startswith("future_encoder.live_mlp.") for k in state_dict):
        return "joint"
    if any(k.startswith("future_encoder.blocks.") for k in state_dict):
        return "attn"
    return "pool"


def future_attn_of(state_dict: dict):
    """@brief (dim, heads, layers, ff) of a saved attention future encoder, or None for "pool" / no table."""
    if future_encoder_of(state_dict) in (None, "pool"):
        return None
    layers = 1 + max(int(k.split(".")[2]) for k in state_dict if k.startswith("future_encoder.blocks."))
    return (int(state_dict["future_encoder.fut_mlp.2.weight"].shape[0]), int(state_dict["future_encoder.n_heads"]),
            layers, int(state_dict["future_encoder.blocks.0.ff.0.weight"].shape[0]))


def future_features_of(state_dict: dict) -> int:
    """@brief Columns per future row of a saved FutureSchedulingNetwork (its row MLP's input width)."""
    key = "future_encoder.row_mlp.0.weight" if future_encoder_of(state_dict) == "pool" else "future_encoder.fut_mlp.0.weight"
    return int(state_dict[key].shape[1])


def network_for(state_dict: dict, encoder_cfg=None, ac_cfg=None):
    """@brief A fresh network of the right class for a saved state dict (load the weights into it yourself)."""
    if reads_future_table(state_dict):
        return FutureSchedulingNetwork(encoder_cfg, None, ac_cfg, future_features=future_features_of(state_dict),
                                       future_out=int(state_dict["future_encoder.proj.0.bias"].shape[0]),
                                       future_encoder=future_encoder_of(state_dict), attn=future_attn_of(state_dict))
    return SchedulingNetwork(encoder_cfg, None, ac_cfg)
