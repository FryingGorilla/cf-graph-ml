"""Train + evaluate the recommender, with baselines, and save a bundle.

Example (CPU, a few minutes):
    python -m cf_recommender.train --data-dir data --download \
        --max-train-users 20000 --epochs 5 --eval-users 1000 \
        --out-dir models/gnn-v2

Evaluation is leak-free and scorer-consistent: test users are disjoint
from train users (asserted in load_dataset), each eval user's context is
their earliest 80% of interactions, targets are solved rated problems in
the latest 20%, context items are masked, and ranking uses exactly the
same Scorer + candidate representation as training and inference.
Popularity and random baselines are scored on the identical split/pool.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from .data import (
    Dataset,
    NegativeSampler,
    UserHistory,
    _context_tensors,
    build_histories,
    download_dataset,
    load_dataset,
    make_train_batch,
    problem_url,
    ranking_metrics,
    temporal_split,
)
from .model import CFRecommender


def build_model(ds: Dataset, device: str) -> CFRecommender:
    model = CFRecommender(n_tags=len(ds.tags)).to(device)
    problems = ds.problems
    # Train-set popularity (log-scaled): a legitimate candidate feature,
    # computed from train interactions only, never from test.
    counts = ds.train.group_by("problem_index").len()
    count_map = dict(zip(counts["problem_index"].to_list(), counts["len"].to_list()))
    raw = np.array([count_map.get(i, 0) for i in range(ds.n_problems)], dtype=np.float64)
    popularity = np.log1p(raw) / np.log1p(raw.max())
    model.set_problem_features(
        ratings=problems["problem_rating"].fill_null(0).to_list(),
        has_rating=problems["problem_rating"].is_not_null().to_list(),
        tag_lists=problems["problem_tags"].to_list(),
        popularity=popularity.tolist(),
    )
    model._popularity = popularity  # for bundle metadata
    return model


@torch.no_grad()
def evaluate(
    model: CFRecommender,
    ds: Dataset,
    sampler: NegativeSampler,
    eval_users: int = 1000,
    k: int = 50,
    seed: int = 42,
    device: str = "cpu",
    min_interactions: int = 20,
) -> dict:
    rated_pool = ds.rated_pool
    rated_set = set(rated_pool.tolist())
    counts = ds.test.group_by("user_index").len().filter(pl.col("len") >= min_interactions)
    rng = np.random.default_rng(seed)
    eligible = sorted(counts["user_index"].to_list())  # group_by order is not stable
    rng.shuffle(eligible)
    chosen = eligible[: min(eval_users, len(eligible))]
    histories = build_histories(ds.test, chosen)

    kept: list[UserHistory] = []
    contexts, targets_list = [], []
    for uid in chosen:
        hist = histories.get(uid)
        if hist is None:
            continue
        ctx_rows, targets = temporal_split(hist, rated_set)
        if len(ctx_rows) < 5 or not targets:
            continue
        kept.append(hist)
        contexts.append(ctx_rows)  # full context; encoding uses last 64
        targets_list.append(targets)
    if not kept:
        raise ValueError("no eligible evaluation users")

    model.eval()
    pool = torch.tensor(rated_pool, dtype=torch.long, device=device)
    pool_pos = {int(p): i for i, p in enumerate(rated_pool)}
    recs_model, recs_pop, recs_rand = [], [], []
    pop_scores_base = sampler.popularity_scores[rated_pool].astype(np.float64)
    rand_rng = np.random.default_rng(seed + 1)
    batch = 100
    for start in range(0, len(kept), batch):
        chunk_h = kept[start : start + batch]
        chunk_c = contexts[start : start + batch]
        probs, feats, mask = _context_tensors(chunk_h, [c[-64:] for c in chunk_c], device)
        user_emb = model.encode_users(probs, feats, mask)
        scores = model.score_all(user_emb, pool).cpu().numpy()
        for i, hist in enumerate(chunk_h):
            # Mask context problems only. Masking the full history would
            # also mask the held-out targets and zero every metric.
            context_problems = hist.problem_index[chunk_c[i]].tolist()
            seen_in_pool = [pool_pos[p] for p in context_problems if p in pool_pos]
            for arr_scores, sink in [
                (scores[i].copy(), recs_model),
                (pop_scores_base.copy(), recs_pop),
                (rand_rng.random(len(rated_pool)), recs_rand),
            ]:
                arr_scores[seen_in_pool] = -np.inf
                top = np.argpartition(-arr_scores, k)[:k]
                top = top[np.argsort(-arr_scores[top])]
                sink.append([int(rated_pool[j]) for j in top])
    return {
        "model": {**ranking_metrics(recs_model, targets_list, k), **ranking_metrics(recs_model, targets_list, 10)},
        "popularity": {**ranking_metrics(recs_pop, targets_list, k), **ranking_metrics(recs_pop, targets_list, 10)},
        "random": {**ranking_metrics(recs_rand, targets_list, k), **ranking_metrics(recs_rand, targets_list, 10)},
        "k": k,
        "candidate_pool": "rated problems only",
        "n_candidates": int(len(rated_pool)),
        "_recs": recs_model,
        "_kept": kept,
        "_targets": targets_list,
    }


def example_recommendations(ds: Dataset, eval_result: dict, n: int = 10) -> dict:
    kept, recs, targets = eval_result["_kept"], eval_result["_recs"], eval_result["_targets"]
    # a median-activity user, not the easiest one
    order = np.argsort([len(h.problem_index) for h in kept])
    i = int(order[len(order) // 2])
    hist = kept[i]
    handle_row = ds.users.filter(pl.col("user_index") == hist.user_index)
    handle = handle_row["handle"][0] if handle_row.height else str(hist.user_index)
    tag_names = {v: k for k, v in ds.tags.items()}
    ctx_rows, _ = temporal_split(hist, set(ds.rated_pool.tolist()))
    context_seen = set(hist.problem_index[ctx_rows].tolist())
    items = []
    for p in recs[i][:n]:
        row = ds.problems.row(p, named=True)
        items.append(
            {
                "problem_id": row["problem_id"],
                "rating": row["problem_rating"],
                "tags": [tag_names.get(t, str(t)) for t in (row["problem_tags"] or [])],
                "url": problem_url(row["problem_id"]),
                "was_in_held_out_targets": p in targets[i],
                "already_seen_in_context": p in context_seen,
            }
        )
    return {
        "handle": handle,
        "user_index": hist.user_index,
        "context_interactions": int(len(ctx_rows)),
        "total_interactions": int(len(hist.problem_index)),
        "recommendations": items,
    }


def save_bundle(model: CFRecommender, ds: Dataset, out_dir: Path, results: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "model.pt")
    metadata = {
        "config": {
            "n_tags": model.n_tags,
            "edge_dim": model.edge_dim,
            "tag_dim": model.tag_dim,
            "emb_dim": model.emb_dim,
        },
        "tags": ds.tags,
        "problems": {
            "problem_id": ds.problems["problem_id"].to_list(),
            "problem_rating": ds.problems["problem_rating"].to_list(),
            "problem_tags": ds.problems["problem_tags"].to_list(),
            "problem_popularity": [float(x) for x in getattr(model, "_popularity", [0.0] * ds.n_problems)],
        },
        "results": results,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--download", action="store_true", help="download dataset from Hugging Face if missing")
    ap.add_argument("--max-train-users", type=int, default=20000)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--context-size", type=int, default=64)
    ap.add_argument("--negatives", type=int, default=20)
    ap.add_argument("--positives-per-epoch", type=int, default=4,
                    help="times each train user is sampled per epoch (different positive each time)")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--eval-users", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="models/gnn-v2")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--graded-weights", action="store_true",
                    help="graded BPR weights (hard unsolved negatives, weak unattempted); hurt validation NDCG at reduced scale, off by default")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    if args.download:
        download_dataset(args.data_dir)
    ds = load_dataset(args.data_dir)
    rated_pool, rated_set = ds.rated_pool, set(ds.rated_pool.tolist())
    sampler = NegativeSampler(ds.train, rated_pool)

    counts = ds.train.group_by("user_index").len().filter(pl.col("len") >= 20)
    eligible = sorted(counts["user_index"].to_list())
    rng.shuffle(eligible)
    train_user_ids = eligible[: min(args.max_train_users, len(eligible))]
    print(f"train users: {len(train_user_ids)} of {len(eligible)} eligible; "
          f"problems: {ds.n_problems} ({len(rated_pool)} rated); device: {args.device}")
    histories_map = build_histories(ds.train, train_user_ids)
    histories = [histories_map[u] for u in train_user_ids if u in histories_map]

    model = build_model(ds, args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = max(1, -(-len(histories) * args.positives_per_epoch // args.batch_size))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=steps_per_epoch * args.epochs, pct_start=0.1
    )

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        order = rng.permutation(np.tile(np.arange(len(histories)), args.positives_per_epoch))
        total_loss, n_batches = 0.0, 0
        model.train()
        for start in range(0, len(order), args.batch_size):
            batch_h = [histories[i] for i in order[start : start + args.batch_size]]
            batch = make_train_batch(
                batch_h, rated_set, sampler, rng,
                context_size=args.context_size, n_neg=args.negatives, device=args.device,
                use_graded_weights=args.graded_weights,
            )
            if batch is None:
                continue
            user_emb = model.encode_users(
                batch["context_problems"], batch["context_edge_feat"], batch["context_mask"]
            )
            loss = model.bpr_loss(user_emb, batch["pos"], batch["neg"], neg_weights=batch.get("neg_weights"), pos_weights=batch.get("pos_weights"))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            scheduler.step()
            total_loss += loss.item()
            n_batches += 1
        print(f"epoch {epoch}/{args.epochs} loss={total_loss / max(n_batches,1):.4f} "
              f"batches={n_batches} [{time.time()-t0:.1f}s]")

    result = evaluate(model, ds, sampler, eval_users=args.eval_users, seed=args.seed, device=args.device)
    example = example_recommendations(ds, result)
    public = {k: v for k, v in result.items() if not k.startswith("_")}
    public["example"] = example
    public["training"] = {
        "train_users": len(histories),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "context_size": args.context_size,
        "negatives_per_positive": args.negatives,
        "device": args.device,
        "seed": args.seed,
    }
    print(json.dumps(public, indent=2))
    save_bundle(model, ds, Path(args.out_dir), public)
    print(f"saved bundle to {args.out_dir}")


if __name__ == "__main__":
    main()
