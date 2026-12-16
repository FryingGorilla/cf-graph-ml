"""Dataset loading, edge features, leak-free batches, metrics, baselines."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import requests
import torch

HF_BASE = "https://huggingface.co/datasets/najrum/cf-interactions/resolve/main/"
DATA_FILES = [
    "interactions/train.parquet",
    "interactions/test.parquet",
    "problems.parquet",
    "users.csv",
    "tags.json",
]


def download_dataset(data_dir: str | Path) -> Path:
    data_dir = Path(data_dir)
    for rel in DATA_FILES:
        dest = data_dir / rel
        if dest.exists() and dest.stat().st_size > 0:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        with requests.get(HF_BASE + rel, timeout=300, stream=True) as r:
            r.raise_for_status()
            tmp = dest.with_suffix(dest.suffix + ".tmp")
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
            tmp.replace(dest)
    return data_dir


@dataclass
class Dataset:
    train: pl.DataFrame
    test: pl.DataFrame
    problems: pl.DataFrame  # sorted by problem_index, contiguous
    users: pl.DataFrame
    tags: dict[str, int]

    @property
    def n_problems(self) -> int:
        return self.problems.height

    @property
    def rated_pool(self) -> np.ndarray:
        return (
            self.problems.filter(pl.col("problem_rating").is_not_null())["problem_index"]
            .to_numpy()
            .astype(np.int64)
        )


def _check_contiguous(df: pl.DataFrame, col: str, name: str) -> None:
    idx = df[col].to_numpy()
    if len(idx) == 0 or idx.min() != 0 or idx.max() != len(idx) - 1 or len(set(idx.tolist())) != len(idx):
        raise ValueError(f"{name}.{col} must be a contiguous 0..n-1 index")


def load_dataset(data_dir: str | Path) -> Dataset:
    data_dir = Path(data_dir)
    train = pl.read_parquet(data_dir / "interactions" / "train.parquet")
    test = pl.read_parquet(data_dir / "interactions" / "test.parquet")
    problems = pl.read_parquet(data_dir / "problems.parquet").sort("problem_index")
    users = pl.read_csv(data_dir / "users.csv")
    if "user_index" not in users.columns and "user_idx" in users.columns:
        users = users.rename({"user_idx": "user_index"})
    tags = json.loads((data_dir / "tags.json").read_text())
    _check_contiguous(problems, "problem_index", "problems")
    for name, df in [("train", train), ("test", test)]:
        for col in ["user_index", "problem_index", "solved", "tries", "final_rating", "experience_years"]:
            if col not in df.columns:
                raise ValueError(f"{name} is missing column {col!r}; has {df.columns}")
        if df["problem_index"].max() >= problems.height:
            raise ValueError(f"{name} references problems outside problems.parquet")
    overlap = set(train["user_index"].unique().to_list()) & set(
        test["user_index"].unique().to_list()
    )
    if overlap:
        raise ValueError(f"train/test user overlap ({len(overlap)} users) — split is not user-disjoint")
    return Dataset(train=train, test=test, problems=problems, users=users, tags=tags)


def edge_features(df: pl.DataFrame, reference_experience: float | None = None) -> np.ndarray:
    """(n, 6) float32 features, row-aligned with df (no joins, so no reordering).

    recency is relative to the latest experience in the *context* frame,
    which is the same definition in training, evaluation and inference.
    """
    solved = df["solved"].cast(pl.Float32).to_numpy()
    tries = np.log1p(df["tries"].cast(pl.Float32).to_numpy()) / math.log(100.0)
    rating_raw = df["final_rating"].cast(pl.Float32).to_numpy()
    has_rating = (~np.isnan(rating_raw)).astype(np.float32)
    rating = np.nan_to_num(rating_raw, nan=0.0).clip(0, 4000) / 4000.0
    exp = df["experience_years"].cast(pl.Float32).to_numpy()
    ref = float(exp.max()) if reference_experience is None and len(exp) else (reference_experience or 0.0)
    recency = 1.0 / (1.0 + np.maximum(0.0, ref - exp))
    return np.stack(
        [solved, tries, rating, has_rating, exp.clip(0, 10) / 10.0, recency], axis=1
    ).astype(np.float32)


@dataclass
class UserHistory:
    user_index: int
    problem_index: np.ndarray  # sorted by experience_years ascending
    solved: np.ndarray
    experience: np.ndarray
    features: np.ndarray  # raw columns needed to rebuild edge features per context

    @property
    def seen(self) -> set[int]:
        return set(self.problem_index.tolist())


def build_histories(df: pl.DataFrame, user_ids: list[int] | None = None) -> dict[int, UserHistory]:
    if user_ids is not None:
        df = df.filter(pl.col("user_index").is_in(user_ids))
    df = df.sort(["user_index", "experience_years"])
    histories: dict[int, UserHistory] = {}
    for (uid,), group in df.group_by(["user_index"], maintain_order=True):
        histories[int(uid)] = UserHistory(
            user_index=int(uid),
            problem_index=group["problem_index"].to_numpy().astype(np.int64),
            solved=group["solved"].to_numpy().astype(bool),
            experience=group["experience_years"].to_numpy().astype(np.float64),
            features=edge_features(group),
        )
    return histories


def _context_tensors(histories, contexts: list[np.ndarray], device):
    """contexts: list of row positions into each history. Pads to max length."""
    batch = len(histories)
    width = max((len(c) for c in contexts), default=0)
    width = max(width, 1)
    probs = np.zeros((batch, width), dtype=np.int64)
    feats = np.zeros((batch, width, 6), dtype=np.float32)
    mask = np.zeros((batch, width), dtype=bool)
    for i, (hist, rows) in enumerate(zip(histories, contexts)):
        if len(rows) == 0:
            continue
        probs[i, : len(rows)] = hist.problem_index[rows]
        f = hist.features[rows].copy()
        # recency relative to latest context interaction, consistently
        ref = hist.experience[rows].max()
        f[:, 5] = 1.0 / (1.0 + np.maximum(0.0, ref - hist.experience[rows]))
        feats[i, : len(rows)] = f
        mask[i, : len(rows)] = True
    return (
        torch.tensor(probs, device=device),
        torch.tensor(feats, device=device),
        torch.tensor(mask, device=device),
    )


class NegativeSampler:
    """Popularity/uniform negatives over the rated pool, never seen items."""

    def __init__(self, train: pl.DataFrame, rated_pool: np.ndarray, temperature: float = 0.75):
        counts = (
            train.filter(pl.col("problem_index").is_in(rated_pool.tolist()))
            .group_by("problem_index")
            .len()
            .sort("problem_index")
        )
        count_map = dict(zip(counts["problem_index"].to_list(), counts["len"].to_list()))
        weights = np.array([count_map.get(int(p), 0) for p in rated_pool], dtype=np.float64)
        self.rated_pool = rated_pool
        self.pop_probs = weights**temperature
        self.pop_probs /= self.pop_probs.sum()
        self.popularity_scores = np.zeros(int(rated_pool.max()) + 1, dtype=np.float64)
        self.popularity_scores[rated_pool] = weights

    def sample(self, rng: np.random.Generator, seen_sets: list[set[int]], n_neg: int) -> np.ndarray:
        batch = len(seen_sets)
        out = np.empty((batch, n_neg), dtype=np.int64)
        for i, seen in enumerate(seen_sets):
            chosen: list[int] = []
            attempts = 0
            while len(chosen) < n_neg and attempts < 50:
                attempts += 1
                # mostly uniform, some popularity: popularity-only negatives
                # teach "not popular" and destroy the popularity signal.
                if rng.random() < 0.25:
                    cand = rng.choice(self.rated_pool, size=n_neg * 4, p=self.pop_probs)
                else:
                    cand = rng.choice(self.rated_pool, size=n_neg * 4)
                for c in cand.tolist():
                    if c not in seen and c not in chosen:
                        chosen.append(c)
                        if len(chosen) == n_neg:
                            break
            if len(chosen) < n_neg:  # user has seen (almost) the whole pool
                rest = [int(p) for p in self.rated_pool if int(p) not in seen and int(p) not in chosen]
                rng.shuffle(rest)
                chosen.extend(rest[: n_neg - len(chosen)])
            if len(chosen) < n_neg:
                raise ValueError("rated pool exhausted: cannot sample unseen negatives")
            out[i] = chosen
        return out


def make_train_batch(
    histories: list[UserHistory],
    rated_set: set[int],
    sampler: NegativeSampler,
    rng: np.random.Generator,
    context_size: int = 64,
    n_neg: int = 20,
    device: str = "cpu",
):
    """One leak-free BPR batch.

    Positive: a solved, rated problem from the user's latest 20% of
    interactions.  Context: interactions strictly before the positive
    (by experience), most recent ``context_size`` of them, positive excluded.
    Negatives: unseen rated problems.
    Returns None if no history in the batch has a usable positive.
    """
    kept, contexts, positives, seen_sets = [], [], [], []
    for hist in histories:
        pos_rows = np.where(
            hist.solved & np.array([p in rated_set for p in hist.problem_index])
        )[0]
        if len(pos_rows) < 5:
            continue
        # latest fifth of solved-rated interactions as candidate positives
        tail = pos_rows[max(0, int(len(pos_rows) * 0.8)) :]
        pos_row = int(rng.choice(tail))
        ctx_rows = np.where(hist.experience < hist.experience[pos_row])[0]
        ctx_rows = ctx_rows[hist.problem_index[ctx_rows] != hist.problem_index[pos_row]]
        if len(ctx_rows) < 3:
            continue
        ctx_rows = ctx_rows[-context_size:]
        kept.append(hist)
        contexts.append(ctx_rows)
        positives.append(int(hist.problem_index[pos_row]))
        seen_sets.append(hist.seen)
    if not kept:
        return None
    probs, feats, mask = _context_tensors(kept, contexts, device)
    negatives = sampler.sample(rng, seen_sets, n_neg)
    return {
        "context_problems": probs,
        "context_edge_feat": feats,
        "context_mask": mask,
        "pos": torch.tensor(positives, dtype=torch.long, device=device),
        "neg": torch.tensor(negatives, dtype=torch.long, device=device),
        "user_index": [h.user_index for h in kept],
    }


def temporal_split(hist: UserHistory, rated_set: set[int], context_frac: float = 0.8):
    """Earliest context_frac = context; targets = solved+rated in the rest."""
    n = len(hist.problem_index)
    split = max(1, int(n * context_frac))
    ctx_rows = np.arange(split)
    target_rows = np.arange(split, n)
    targets = {
        int(hist.problem_index[r])
        for r in target_rows
        if hist.solved[r] and int(hist.problem_index[r]) in rated_set
    }
    return ctx_rows, targets


def ranking_metrics(recs: list[list[int]], targets: list[set[int]], k: int) -> dict[str, float]:
    ndcgs, recalls, hits = [], [], []
    for rec, tgt in zip(recs, targets):
        if not tgt:
            continue
        top = rec[:k]
        hit = [1.0 if p in tgt else 0.0 for p in top]
        dcg = sum(h / math.log2(i + 2) for i, h in enumerate(hit))
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(tgt), k)))
        ndcgs.append(dcg / idcg if idcg else 0.0)
        recalls.append(sum(hit) / len(tgt))
        hits.append(1.0 if any(hit) else 0.0)
    n = len(ndcgs)
    return {
        f"ndcg@{k}": float(np.mean(ndcgs)) if n else 0.0,
        f"recall@{k}": float(np.mean(recalls)) if n else 0.0,
        f"hit@{k}": float(np.mean(hits)) if n else 0.0,
        "n_users": n,
    }


def problem_url(problem_id: str) -> str:
    if "." not in problem_id:
        return f"https://codeforces.com/problemset/problem/{problem_id}"
    contest, index = problem_id.split(".", 1)
    if not contest:
        return f"https://codeforces.com/problemsets/acmsguru/problem/99999/{index}"
    if contest.isdigit() and int(contest) >= 100000:
        return f"https://codeforces.com/gym/{contest}/problem/{index}"
    return f"https://codeforces.com/contest/{contest}/problem/{index}"
