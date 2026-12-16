"""Recommend problems for a Codeforces handle using a saved bundle.

    python -m cf_recommender.recommend --bundle models/gnn-v2 --handle tourist

History is fetched from the public Codeforces API.  A user with no usable
history gets a popularity fallback instead of a crash.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import requests
import torch

from .data import _context_tensors, build_histories, problem_url
from .model import CFRecommender

HANDLED_VERDICTS = {
    "FAILED", "OK", "COMPILATION_ERROR", "RUNTIME_ERROR", "WRONG_ANSWER",
    "TIME_LIMIT_EXCEEDED", "MEMORY_LIMIT_EXCEEDED", "IDLENESS_LIMIT_EXCEEDED",
    "SECURITY_VIOLATED", "REJECTED",
}
SECONDS_PER_YEAR = 365.25 * 24 * 3600


def load_bundle(bundle_dir: str | Path, device: str = "cpu"):
    bundle_dir = Path(bundle_dir)
    metadata = json.loads((bundle_dir / "metadata.json").read_text())
    model = CFRecommender(**metadata["config"]).to(device)
    problems = metadata["problems"]
    model.set_problem_features(
        ratings=[r or 0 for r in problems["problem_rating"]],
        has_rating=[r is not None for r in problems["problem_rating"]],
        tag_lists=problems["problem_tags"],
        popularity=problems.get("problem_popularity"),
    )
    state = torch.load(bundle_dir / "model.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, metadata


def fetch_history_frame(handle: str, problem_id_to_index: dict[str, int]) -> pl.DataFrame:
    """Per-(user, problem) history in the training schema. Empty-safe."""
    schema = {
        "user_index": pl.Int64, "problem_index": pl.Int64, "solved": pl.Boolean,
        "tries": pl.Int64, "final_rating": pl.Int64, "experience_years": pl.Float64,
    }
    session = requests.Session()
    info = session.get(
        "https://codeforces.com/api/user.info", params={"handles": handle}, timeout=15
    )
    info.raise_for_status()
    payload = info.json()
    if payload.get("status") != "OK" or not payload.get("result"):
        raise ValueError(f"Codeforces user.info failed for {handle!r}: {payload.get('comment')}")
    reg_ts = payload["result"][0]["registrationTimeSeconds"]  # never mutated

    rating_res = session.get(
        "https://codeforces.com/api/user.rating", params={"handle": handle}, timeout=15
    )
    rating_history = rating_res.json().get("result", []) if rating_res.ok else []
    status_res = session.get(
        "https://codeforces.com/api/user.status", params={"handle": handle}, timeout=30
    )
    status_res.raise_for_status()
    submissions = status_res.json().get("result", [])

    by_problem: dict[str, list[dict]] = {}
    for sub in submissions:
        if sub.get("verdict") not in HANDLED_VERDICTS:
            continue
        problem = sub.get("problem") or {}
        if problem.get("type") != "PROGRAMMING":
            continue
        pid = f"{problem.get('contestId', '')}.{problem.get('index', '')}"
        if pid in problem_id_to_index:
            by_problem.setdefault(pid, []).append(sub)

    rows = []
    for pid, subs in by_problem.items():
        subs_chrono = list(reversed(subs))  # API returns newest first
        verdicts = [s.get("verdict") for s in subs_chrono]
        solved = "OK" in verdicts
        first_ok = verdicts.index("OK") if solved else None
        decisive = subs_chrono[first_ok] if solved else subs_chrono[-1]
        decisive_ts = decisive.get("creationTimeSeconds", reg_ts)
        historical_rating, best_ts = None, -1
        for entry in rating_history:
            t = entry.get("ratingUpdateTimeSeconds", 0)
            if t <= decisive_ts and t > best_ts:
                best_ts, historical_rating = t, entry.get("newRating")
        rows.append(
            {
                "user_index": 0,
                "problem_index": problem_id_to_index[pid],
                "solved": solved,
                "tries": (first_ok + 1) if solved else len(subs_chrono),
                "final_rating": historical_rating,
                "experience_years": max(0.0, (decisive_ts - reg_ts) / SECONDS_PER_YEAR),
            }
        )
    if not rows:
        return pl.DataFrame(schema=schema)
    return pl.DataFrame(rows, schema=schema)


@torch.no_grad()
def top_k(model, metadata, history: pl.DataFrame, k: int = 10, device: str = "cpu") -> list[dict]:
    problems = metadata["problems"]
    rated_pool = np.array(
        [i for i, r in enumerate(problems["problem_rating"]) if r is not None], dtype=np.int64
    )
    seen = set(history["problem_index"].to_list()) if history.height else set()
    if history.height == 0:
        # No usable history: empty-user embedding still gives a ranking,
        # but say so rather than pretending it is personalised.
        histories, contexts = [], []
        probs = torch.zeros((1, 1), dtype=torch.long, device=device)
        feats = torch.zeros((1, 1, model.edge_dim), device=device)
        mask = torch.zeros((1, 1), dtype=torch.bool, device=device)
        user_emb = model.encode_users(probs, feats, mask)
    else:
        histories_map = build_histories(history, [0])
        hist = histories_map[0]
        rows = np.arange(len(hist.problem_index))[-64:]
        probs, feats, mask = _context_tensors([hist], [rows], device)
        user_emb = model.encode_users(probs, feats, mask)
    pool = torch.tensor(rated_pool, dtype=torch.long, device=device)
    scores = model.score_all(user_emb, pool)[0].cpu().numpy()
    order = np.argsort(-scores)
    tag_names = {v: k for k, v in metadata["tags"].items()}
    out = []
    for j in order:
        p = int(rated_pool[j])
        if p in seen:
            continue
        out.append(
            {
                "problem_id": problems["problem_id"][p],
                "rating": problems["problem_rating"][p],
                "tags": [tag_names.get(t, str(t)) for t in (problems["problem_tags"][p] or [])],
                "score": float(scores[j]),
                "url": problem_url(problems["problem_id"][p]),
            }
        )
        if len(out) >= k:
            break
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", default="models/gnn-v2")
    ap.add_argument("--handle", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    model, metadata = load_bundle(args.bundle, args.device)
    pid_to_idx = {pid: i for i, pid in enumerate(metadata["problems"]["problem_id"])}
    history = fetch_history_frame(args.handle, pid_to_idx)
    if history.height == 0:
        print(f"No usable history for {args.handle}; showing unpersonalised ranking.")
    for rec in top_k(model, metadata, history, k=args.k, device=args.device):
        print(f"{rec['url']}  rating={rec['rating']} tags={','.join(rec['tags'])} score={rec['score']:.3f}")


if __name__ == "__main__":
    main()
