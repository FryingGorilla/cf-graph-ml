import numpy as np
import pytest
import polars as pl
import torch

from cf_recommender.data import (
    NegativeSampler,
    build_histories,
    edge_features,
    make_train_batch,
    ranking_metrics,
    temporal_split,
)
from cf_recommender.model import CFRecommender


def make_model():
    model = CFRecommender(n_tags=4, tag_dim=8, emb_dim=16)
    model.set_problem_features(
        ratings=[800, 1200, 0, 1600],
        has_rating=[1, 1, 0, 1],
        tag_lists=[[0, 1], [2], [3, 0], []],
        popularity=[0.1, 0.5, 0.0, 0.9],
    )
    return model


def test_tag_embedding_alignment():
    """Regression: notebook offset arithmetic gave each problem another
    problem's tags (problem 0 got [4, 5] instead of [0, 1])."""
    model = make_model()
    with torch.no_grad():
        model.tag_emb.weight.zero_()
        model.tag_emb.weight[2] = 1.0  # only tag 2 is "on"
    # problem 1 has exactly tag [2]; others must not contain it
    bag = model.tag_emb(
        model.flat_tags, torch.tensor([0, 2, 3, 5])
    )
    assert bag[1].abs().sum() > 0
    assert bag[0].abs().sum() == 0
    assert bag[2].abs().sum() == 0
    assert bag[3].abs().sum() == 0  # empty tag list -> zero vector, no crash


def test_problem_embeddings_shape_and_empty_tags():
    model = make_model()
    emb = model.problem_embeddings(torch.tensor([0, 1, 2, 3]))
    assert emb.shape == (4, 16)
    assert torch.isfinite(emb).all()


def test_buffers_follow_device_and_are_registered():
    model = make_model()
    names = {n for n, _ in model.named_buffers()}
    assert {"problem_ratings", "flat_tags", "tag_offsets"} <= names


def test_empty_history_user_embedding():
    model = make_model()
    emb = model.encode_users(
        torch.zeros(2, 1, dtype=torch.long),
        torch.zeros(2, 1, model.edge_dim),
        torch.zeros(2, 1, dtype=torch.bool),
    )
    assert emb.shape == (2, 16)
    assert torch.isfinite(emb).all()


def test_scorer_consistent_between_score_all_and_candidates():
    """Evaluation must use the same scorer as training/inference."""
    model = make_model().eval()
    user_emb = torch.randn(3, 16)
    pool = torch.tensor([0, 1, 3])
    with torch.no_grad():
        all_scores = model.score_all(user_emb, pool)
        pair_scores = model.score_candidates(user_emb, pool.unsqueeze(0).expand(3, -1))
    assert torch.allclose(all_scores, pair_scores, atol=1e-6)


def synthetic_frame(n_users=30, per_user=40):
    rng = np.random.default_rng(0)
    rows = []
    for u in range(n_users):
        problems = rng.choice(200, size=per_user, replace=False)
        for i, p in enumerate(problems):
            rows.append(
                {
                    "user_index": u,
                    "problem_index": int(p),
                    "solved": bool(rng.random() < 0.9),
                    "tries": int(rng.integers(1, 5)),
                    "final_rating": int(800 + 10 * u),
                    "experience_years": i / per_user,
                }
            )
    return pl.DataFrame(rows)


def test_train_batch_is_leak_free():
    df = synthetic_frame()
    histories = list(build_histories(df).values())
    rated = np.arange(200)
    sampler = NegativeSampler(df, rated)
    rng = np.random.default_rng(1)
    batch = make_train_batch(histories, set(rated.tolist()), sampler, rng, n_neg=10, use_graded_weights=True)
    assert batch is not None
    for i, uid in enumerate(batch["user_index"]):
        hist = next(h for h in histories if h.user_index == uid)
        ctx = batch["context_problems"][i][batch["context_mask"][i]].tolist()
        pos = int(batch["pos"][i])
        assert pos not in ctx, "positive leaked into context"
        assert pos in hist.seen
        negs = batch["neg"][i].tolist()
        assert len(set(negs)) == len(negs)
        # Graded negatives: unattempted = slight negative (weight 0.1),
        # attempted-unsolved outside context = hard negative (weight 1).
        weights = batch["neg_weights"][i].tolist()
        unsolved_seen = {
            int(p) for p, ok in zip(hist.problem_index, hist.solved) if not ok
        }
        for neg, w in zip(negs, weights):
            assert neg not in ctx and neg != pos
            if w == 1.0:
                assert neg in unsolved_seen
            else:
                assert w == pytest.approx(0.1)
                assert neg not in hist.seen
        assert 0.69 <= float(batch["pos_weights"][i]) <= 1.0


def test_temporal_split_targets_after_context():
    df = synthetic_frame(n_users=1)
    hist = list(build_histories(df).values())[0]
    ctx, targets = temporal_split(hist, set(range(200)))
    assert hist.experience[ctx].max() <= np.sort(hist.experience)[len(ctx)]
    assert not (set(hist.problem_index[ctx].tolist()) & targets)


def test_edge_features_row_aligned():
    df = pl.DataFrame(
        {
            "solved": [True, False],
            "tries": [1, 10],
            "final_rating": [1200, None],
            "experience_years": [0.0, 2.0],
        }
    )
    feats = edge_features(df)
    assert feats.shape == (2, 6)
    assert feats[0, 3] == 1.0 and feats[1, 3] == 0.0  # has_rating
    assert feats[1, 5] == 1.0  # most recent
    assert feats[0, 5] < feats[1, 5]


def test_ranking_metrics():
    m = ranking_metrics([[1, 2, 3]], [{2}], k=3)
    assert m["hit@3"] == 1.0
    assert 0 < m["ndcg@3"] < 1
    assert ranking_metrics([[1]], [{9}], k=1)["ndcg@1"] == 0.0
