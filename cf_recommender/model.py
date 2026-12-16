"""Graph recommender model.

Design notes (why this differs from the original notebook):

* One candidate representation everywhere.  A candidate problem is always
  ``LayerNorm(prob_encoder(problem_features))`` -- in training (positives
  *and* negatives), in evaluation, and in ``top_k`` inference.  The original
  notebook used four different representations (post-SAGE for positives,
  isolated for popularity negatives, raw encoder output for DNS negatives
  and for evaluation candidates), so the model could learn
  "representation type" instead of preference, and the reported NDCG did
  not measure the trained scorer at all.
* The user embedding is an attention pooling over the user's context
  problems (one bipartite message-passing layer with edge features).
  The original SAGE layers are gone: they were the source of the
  representation mismatch and of target-edge leakage, and they pulled in
  torch-geometric / torch-scatter for no measured benefit.  The target
  interaction is never part of the context (see ``data.make_batch``).
* Tag features use ``nn.EmbeddingBag``.  The original hand-rolled offset
  arithmetic was wrong and gave every problem a shifted window of another
  problem's tags.
* Static problem features are registered buffers, so they follow
  ``.to(device)`` and are visible in ``state_dict`` handling instead of
  being plain tensor attributes that silently stay behind.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

EDGE_DIM = 6  # solved, log tries, rating, has_rating, experience, recency


class Scorer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim * 3, dim),
            nn.LayerNorm(dim),
            nn.ReLU(),
            nn.Linear(dim, dim // 2),
            nn.ReLU(),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, u: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """u, p: (..., dim) broadcastable. Returns (...) scores."""
        u = F.normalize(u, dim=-1)
        p = F.normalize(p, dim=-1)
        x = torch.cat([u, p, u * p], dim=-1)
        return self.mlp(x).squeeze(-1)


class CFRecommender(nn.Module):
    def __init__(
        self,
        n_tags: int,
        edge_dim: int = EDGE_DIM,
        tag_dim: int = 32,
        emb_dim: int = 64,
    ):
        super().__init__()
        self.n_tags = n_tags
        self.edge_dim = edge_dim
        self.tag_dim = tag_dim
        self.emb_dim = emb_dim

        self.tag_emb = nn.EmbeddingBag(n_tags, tag_dim, mode="mean")
        # rating (scaled), has_rating flag, log popularity, mean tag vector
        self.prob_encoder = nn.Sequential(
            nn.Linear(3 + tag_dim, emb_dim),
            nn.ReLU(),
            nn.Linear(emb_dim, emb_dim),
        )
        self.prob_norm = nn.LayerNorm(emb_dim)

        edge_out = 4 * edge_dim
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_dim, 2 * edge_dim),
            nn.ReLU(),
            nn.Linear(2 * edge_dim, edge_out),
        )
        self.msg_mlp = nn.Sequential(
            nn.Linear(edge_out + emb_dim, emb_dim),
            nn.ReLU(),
            nn.Linear(emb_dim, emb_dim),
            nn.LayerNorm(emb_dim),
        )
        self.attn_mlp = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.Tanh(),
            nn.Linear(emb_dim, 1),
        )
        # Used when a user has no usable history, instead of crashing.
        self.empty_user_emb = nn.Parameter(torch.zeros(emb_dim))
        self.scorer = Scorer(emb_dim)

        # Static problem features; set via set_problem_features().
        self.register_buffer("problem_ratings", torch.zeros(0), persistent=False)
        self.register_buffer("problem_has_rating", torch.zeros(0), persistent=False)
        self.register_buffer("problem_popularity", torch.zeros(0), persistent=False)
        self.register_buffer(
            "flat_tags", torch.zeros(0, dtype=torch.long), persistent=False
        )
        self.register_buffer(
            "tag_offsets", torch.zeros(1, dtype=torch.long), persistent=False
        )

    # -- static problem features -------------------------------------------
    def set_problem_features(self, ratings, has_rating, tag_lists, popularity=None) -> None:
        """ratings: sequence of float (0 where unknown); tag_lists: list[list[int]].

        Problems must be in problem_index order; callers assert contiguity.
        """
        device = self.problem_ratings.device
        flat: list[int] = []
        offsets = [0]
        for tags in tag_lists:
            tags = [int(t) for t in (tags or [])]
            for t in tags:
                if not 0 <= t < self.n_tags:
                    raise ValueError(f"tag index {t} out of range [0, {self.n_tags})")
            flat.extend(tags)
            offsets.append(len(flat))
        self.problem_ratings = torch.tensor(
            [float(r or 0.0) / 4000.0 for r in ratings], dtype=torch.float32, device=device
        )
        self.problem_has_rating = torch.tensor(
            [1.0 if h else 0.0 for h in has_rating], dtype=torch.float32, device=device
        )
        if popularity is None:
            popularity = [0.0] * len(ratings)
        self.problem_popularity = torch.tensor(
            [float(x) for x in popularity], dtype=torch.float32, device=device
        )
        self.flat_tags = torch.tensor(flat, dtype=torch.long, device=device)
        self.tag_offsets = torch.tensor(offsets, dtype=torch.long, device=device)

    @property
    def n_problems(self) -> int:
        return int(self.problem_ratings.numel())

    def problem_embeddings(self, indices: torch.Tensor) -> torch.Tensor:
        """The one and only candidate representation. indices: (...,) long."""
        if self.n_problems == 0:
            raise RuntimeError("set_problem_features() must be called first")
        flat_idx = indices.reshape(-1)
        # EmbeddingBag with per-problem offsets; empty bags give zero vectors.
        starts = self.tag_offsets[flat_idx]
        # Build a compact bag for just the requested problems.
        lengths = self.tag_offsets[flat_idx + 1] - starts
        total = int(lengths.sum().item())
        if total > 0:
            seg = torch.arange(total, device=indices.device)
            # position within its own bag
            bag_start_in_output = torch.zeros_like(lengths)
            if len(lengths) > 1:
                bag_start_in_output[1:] = torch.cumsum(lengths, 0)[:-1]
            within = seg - bag_start_in_output.repeat_interleave(lengths)
            source_pos = starts.repeat_interleave(lengths) + within
            bag_input = self.flat_tags[source_pos]
            bag_offsets = bag_start_in_output
        else:
            bag_input = torch.zeros(0, dtype=torch.long, device=indices.device)
            bag_offsets = torch.zeros(len(flat_idx), dtype=torch.long, device=indices.device)
        tag_vecs = self.tag_emb(bag_input, bag_offsets)
        feats = torch.cat(
            [
                self.problem_ratings[flat_idx].unsqueeze(1),
                self.problem_has_rating[flat_idx].unsqueeze(1),
                self.problem_popularity[flat_idx].unsqueeze(1),
                tag_vecs,
            ],
            dim=1,
        )
        emb = self.prob_norm(self.prob_encoder(feats))
        return emb.reshape(*indices.shape, self.emb_dim)

    # -- user encoding ------------------------------------------------------
    def encode_users(
        self,
        context_problems: torch.Tensor,  # (B, C) long, padded
        context_edge_feat: torch.Tensor,  # (B, C, edge_dim) float
        context_mask: torch.Tensor,  # (B, C) bool, True = real interaction
    ) -> torch.Tensor:
        """Attention-pool context problems into one embedding per user."""
        prob_emb = self.problem_embeddings(context_problems)  # (B, C, D)
        edge_emb = self.edge_encoder(context_edge_feat)  # (B, C, 4*edge_dim)
        msg = self.msg_mlp(torch.cat([prob_emb, edge_emb], dim=-1))
        logits = self.attn_mlp(msg).squeeze(-1)  # (B, C)
        logits = logits.masked_fill(~context_mask, float("-inf"))
        # Rows with no context at all: softmax over all -inf would be NaN.
        has_context = context_mask.any(dim=1, keepdim=True)
        safe_logits = torch.where(has_context, logits, torch.zeros_like(logits))
        weights = torch.softmax(safe_logits, dim=1).unsqueeze(-1)
        weights = weights * context_mask.unsqueeze(-1).to(weights.dtype)
        user_emb = (msg * weights).sum(dim=1)
        user_emb = torch.where(
            has_context, user_emb, self.empty_user_emb.unsqueeze(0).expand_as(user_emb)
        )
        return user_emb

    # -- scoring ------------------------------------------------------------
    def score_candidates(
        self, user_emb: torch.Tensor, candidate_idx: torch.Tensor
    ) -> torch.Tensor:
        """user_emb: (B, D); candidate_idx: (B, N) or (N,). Returns (B, N)."""
        cand_emb = self.problem_embeddings(candidate_idx)
        if candidate_idx.dim() == 1:
            cand_emb = cand_emb.unsqueeze(0).expand(user_emb.size(0), -1, -1)
        u = user_emb.unsqueeze(1).expand_as(cand_emb)
        return self.scorer(u, cand_emb)

    @torch.no_grad()
    def score_all(
        self,
        user_emb: torch.Tensor,
        candidate_pool: torch.Tensor,
        chunk_users: int = 50,
    ) -> torch.Tensor:
        """Score every candidate in the pool for every user: (B, len(pool))."""
        self.eval()
        out = []
        for start in range(0, user_emb.size(0), chunk_users):
            out.append(self.score_candidates(user_emb[start : start + chunk_users], candidate_pool))
        return torch.cat(out, dim=0)

    def bpr_loss(
        self,
        user_emb: torch.Tensor,
        pos_idx: torch.Tensor,  # (B,)
        neg_idx: torch.Tensor,  # (B, N)
        margin: float = 0.0,
        reg: float = 1e-4,
        neg_weights: torch.Tensor | None = None,
        pos_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pos_score = self.score_candidates(user_emb, pos_idx.unsqueeze(1)).squeeze(1)
        neg_score = self.score_candidates(user_emb, neg_idx)
        pair_loss = F.softplus(-(pos_score.unsqueeze(1) - neg_score - margin))
        if neg_weights is None and pos_weights is None:
            loss = pair_loss.mean()
        else:
            weights = torch.ones_like(pair_loss)
            if neg_weights is not None:
                weights = weights * neg_weights
            if pos_weights is not None:
                weights = weights * pos_weights.unsqueeze(1)
            loss = (weights * pair_loss).sum() / weights.sum().clamp_min(1e-9)
        reg_term = (
            user_emb.norm(2, dim=1).pow(2).mean()
            + self.problem_embeddings(pos_idx).norm(2, dim=1).pow(2).mean()
        )
        return loss + reg * reg_term
