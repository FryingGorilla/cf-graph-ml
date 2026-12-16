"""Recommend unseen problems at a target solve probability.

    python -m cf_recommender.target_recommend --bundle models/solve-prob \
        --handle tourist --target-prob 0.70 --k 10

The probability is **p(solve within 2 submissions)** if the user
attempts the problem -- not eventual solve (that label is ~93% base
rate and a 0.70 target would select problems 1200+ points above the
user's rating).  At the default 0.70, recommendations land at a median of
about 100 points below the user's rating: challenging but doable.  Very
strong users may have no rated problem in the pool with p as low as
the target; then the closest available problems are returned and the
printed probabilities say so.

History comes from the public Codeforces API.  Empty/short history
falls back to the user's current rating (or 1200 if unrated) with
population-average context features, and the CLI says it is doing so.
"""

from __future__ import annotations

import argparse

import numpy as np
import polars as pl

from .data import problem_url
from .recommend import fetch_history_frame
from .solve_prob import (
    ProblemStats,
    SolveProbModel,
    UserContext,
    context_from_frame,
    feature_matrix,
    load_solve_bundle,
    quality_scores,
    select_recommendations,
)

MIN_PERSONAL_HISTORY = 10


def predict_pool(
    model: SolveProbModel, ctx: UserContext, stats: ProblemStats, pool: np.ndarray
) -> np.ndarray:
    X = feature_matrix(ctx, pool, stats)
    return model.predict_proba(X)


def recommend_for_context(
    model: SolveProbModel,
    stats: ProblemStats,
    tags: dict[str, int],
    ctx: UserContext,
    target_prob: float = 0.70,
    k: int = 10,
) -> list[dict]:
    if not 0.0 < target_prob < 1.0:
        raise ValueError("target_prob must be in (0, 1)")
    pool = stats.rated_pool
    probs = predict_pool(model, ctx, stats, pool)
    aux = model.predict_aux(feature_matrix(ctx, pool, stats)) if model.aux_heads else {}
    # Enforce ordinal ordering first-try <= within-2 <= eventual.
    aux_first = np.minimum(aux.get("first_try", probs), probs)
    aux_eventual = np.maximum(aux.get("eventual", probs), probs)
    bad_tags = {tags[t] for t in ("*special", "*broken", "interactive") if t in tags}
    quality = quality_scores(stats, bad_tag_ids=bad_tags)
    chosen = select_recommendations(
        probs, pool, ctx.seen, target_prob, k, quality, stats,
        aux_eventual=aux_eventual, aux_first_try=aux_first,
    )
    pool_pos = {int(p): j for j, p in enumerate(pool)}
    tag_names = {v: name for name, v in tags.items()}
    out = []
    for p in chosen:
        out.append(
            {
                "problem_id": stats.problem_ids[p],
                "rating": float(stats.ratings[p]),
                "tags": [tag_names.get(t, str(t)) for t in stats.tag_lists[p]],
                "p_solve_within_2_submissions": float(probs[pool_pos[p]]),
                "p_solve_first_try": float(aux_first[pool_pos[p]]),
                "p_solve_eventually": float(aux_eventual[pool_pos[p]]),
                "url": problem_url(stats.problem_ids[p]),
                "already_seen": p in ctx.seen,
            }
        )
    return out


def fetch_current_rating(handle: str) -> float | None:
    import requests

    res = requests.get(
        "https://codeforces.com/api/user.info", params={"handles": handle}, timeout=15
    )
    res.raise_for_status()
    payload = res.json()
    if payload.get("status") != "OK" or not payload.get("result"):
        raise ValueError(f"Codeforces user.info failed for {handle!r}")
    rating = payload["result"][0].get("rating")
    return float(rating) if rating else None


def recommend_for_handle(
    bundle_dir: str,
    handle: str,
    target_prob: float = 0.70,
    k: int = 10,
) -> tuple[list[dict], dict]:
    model, stats, metadata = load_solve_bundle(bundle_dir)
    pid_to_idx = {pid: i for i, pid in enumerate(stats.problem_ids)}
    history = fetch_history_frame(handle, pid_to_idx)
    current_rating = fetch_current_rating(handle)
    ctx = context_from_frame(history, stats, current_rating=current_rating)
    info = {
        "handle": handle,
        "current_rating": current_rating,
        "history_problems": int(history.height),
        "personalised": bool(history.height >= MIN_PERSONAL_HISTORY),
        "ability_estimate": ctx.ability,
        "theta_estimate": ctx.theta,
        "target_prob": target_prob,
    }
    recs = recommend_for_context(
        model, stats, metadata["tags"], ctx, target_prob=target_prob, k=k
    )
    return recs, info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", default="models/solve-prob")
    ap.add_argument("--handle", required=True)
    ap.add_argument("--target-prob", type=float, default=0.70)
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args()
    recs, info = recommend_for_handle(
        args.bundle, args.handle, target_prob=args.target_prob, k=args.k
    )
    if not info["personalised"]:
        print(
            f"Only {info['history_problems']} usable history problems for "
            f"{args.handle}; falling back to current rating "
            f"({info['current_rating']}) with population-average features."
        )
    print(
        f"{args.handle}: rating={info['current_rating']} "
        f"ability={info['ability_estimate']:.0f} theta={info['theta_estimate']:.0f} "
        f"target p(solve within 2 submissions)={args.target_prob:.2f}"
    )
    for rec in recs:
        print(
            f"{rec['url']}  rating={rec['rating']:.0f} "
            f"p_within_2={rec['p_solve_within_2_submissions']:.3f} "
            f"p_first_try={rec['p_solve_first_try']:.3f} "
            f"p_eventually={rec['p_solve_eventually']:.3f} tags={','.join(rec['tags'])}"
        )


if __name__ == "__main__":
    main()


def predict_pool_batch(model, contexts, stats, pool, chunk_users=25):
    """Predicted p(solve within 2 submissions) for every context x pool problem, batched.

    Returns a list of arrays aligned with ``contexts``.  Batching matters:
    per-user HGB prediction over a 12.7k pool is ~50x slower.
    """
    out = []
    for start in range(0, len(contexts), chunk_users):
        chunk = contexts[start : start + chunk_users]
        X = np.vstack([feature_matrix(ctx, pool, stats) for ctx in chunk])
        probs = model.predict_proba(X)
        out.extend(np.split(probs, len(chunk)))
    return out
