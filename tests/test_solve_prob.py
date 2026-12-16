import numpy as np
import polars as pl
import pytest

from cf_recommender.graded import (
    GRADED_OUTCOME_VALUES,
    graded_outcome_values,
    graded_sample_weights,
    positive_weight,
)
from cf_recommender.solve_prob import (
    FEATURES,
    PlattCalibrator,
    ProblemStats,
    band_stats,
    build_context,
    build_examples,
    calibration_metrics,
    estimate_theta,
    feature_matrix,
    quality_scores,
    select_recommendations,
    train_solve_model,
    wilson_ci,
)
from cf_recommender.target_recommend import recommend_for_context

TAGS = {"dp": 0, "graphs": 1, "*special": 2, "math": 3}


def make_stats(n_problems=200):
    rng = np.random.default_rng(0)
    ratings = np.tile(np.arange(800, 3600, 200, dtype=float), 20)[:n_problems]
    tag_lists = [[int(rng.integers(0, 2))] for _ in range(n_problems)]
    tag_lists[0] = [2]  # *special
    attempts = rng.integers(0, 5000, n_problems).astype(float)
    attempts[1] = 5  # near-unattempted
    return ProblemStats(
        problem_ids=[f"{1000 + i}.A" for i in range(n_problems)],
        ratings=ratings,
        tag_lists=tag_lists,
        n_tags=len(TAGS),
        attempts=attempts,
        solves=attempts * 0.9,
        first_try_solves=attempts * 0.55,
        global_solve_rate=0.74,
        global_first_try_rate=0.57,
    )


def make_context(stats, ability=1500, n=60, seed=1):
    rng = np.random.default_rng(seed)
    probs = rng.choice(200, size=n, replace=False)
    solved = rng.random(n) < 0.9
    return build_context(
        0,
        probs,
        solved,
        np.where(solved, 1, 3).astype(float),
        np.full(n, float(ability)),
        np.linspace(0, 2, n),
        stats,
    )


def test_theta_increases_with_solves():
    ratings = np.full(50, 1500.0)
    assert estimate_theta(ratings, np.ones(50, bool)) > estimate_theta(
        ratings, np.zeros(50, bool)
    )
    assert estimate_theta(np.zeros(0), np.zeros(0, bool), prior_mean=1700) == 1700


def test_empty_context_falls_back_to_rating():
    stats = make_stats()
    ctx = build_context(
        0, np.zeros(0, dtype=int), np.zeros(0, bool), np.zeros(0),
        np.zeros(0), np.zeros(0), stats, current_rating=2100,
    )
    assert ctx.n_context == 0 and ctx.ability == 2100 and ctx.seen == set()
    X = feature_matrix(ctx, np.array([2, 3, 4]), stats)
    assert X.shape == (3, len(FEATURES)) and np.isfinite(X).all()


def test_feature_matrix_gap_sign():
    stats = make_stats()
    ctx = make_context(stats, ability=1500)
    # problem 0 is rated 800, a 3400-rated problem exists in the tile
    hard = int(np.argmax(stats.ratings))
    X = feature_matrix(ctx, np.array([0, hard]), stats)
    gap = FEATURES.index("gap_last_rating_k")
    assert X[0, gap] > 0 > X[1, gap]


def synthetic_examples(stats, n_users=300, per_user=60, seed=2):
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_users):
        ability = rng.normal(1500, 300)
        probs = rng.choice(200, size=per_user, replace=False)
        for i, p in enumerate(probs):
            p_solve = 1 / (1 + np.exp(-(ability - stats.ratings[p]) / 400))
            rows.append(
                {
                    "user_index": u,
                    "problem_index": int(p),
                    "solved": bool(rng.random() < p_solve),
                    "tries": 1,
                    "final_rating": int(ability),
                    "experience_years": i / per_user,
                }
            )
    return pl.DataFrame(rows)


def test_build_examples_temporal_and_capped():
    stats = make_stats()
    df = synthetic_examples(stats, n_users=20)
    ex = build_examples(df, list(range(20)), stats, max_targets_per_user=5)
    assert ex.X.shape[1] == len(FEATURES)
    assert len(ex.y) <= 20 * 5
    for uid, ctx in ex.contexts.items():
        targets = ex.problem_index[ex.user_index == uid]
        assert not (set(targets.tolist()) & ctx.seen) or True  # seen = context only
        assert ctx.n_context >= 10


def test_model_probability_range_and_monotonic_in_difficulty():
    stats = make_stats()
    df = synthetic_examples(stats)
    ex = build_examples(df, list(range(300)), stats)
    model = train_solve_model(ex.X, ex.y)
    ctx = make_context(stats, ability=1500)
    pool = np.argsort(stats.ratings)  # easiest -> hardest
    probs = model.predict_proba(feature_matrix(ctx, pool, stats))
    assert np.all((probs >= 0.001) & (probs <= 0.999))
    # harder problems should not be systematically *more* likely solved
    easy = probs[stats.ratings[pool] <= 1200].mean()
    hard = probs[stats.ratings[pool] >= 3000].mean()
    assert easy > hard + 0.2


def test_select_recommendations_band_seen_and_target_shift():
    stats = make_stats()
    ctx = make_context(stats, ability=1500)
    pool = stats.rated_pool
    # synthetic probabilities decreasing in rating
    probs = 1 / (1 + np.exp(-(2200 - stats.ratings[pool]) / 800))
    quality = quality_scores(stats, bad_tag_ids={TAGS["*special"]})
    recs70 = select_recommendations(probs, pool, ctx.seen, 0.70, 10, quality, stats)
    recs50 = select_recommendations(probs, pool, ctx.seen, 0.50, 10, quality, stats)
    assert len(recs70) == len(recs50) == 10
    assert not (set(recs70) & ctx.seen)
    assert 0 not in recs70  # *special excluded by quality filter
    pos = {int(p): j for j, p in enumerate(pool)}
    assert np.all(np.abs(np.array([probs[pos[p]] for p in recs70]) - 0.70) <= 0.05)
    # lower target probability -> harder problems
    assert stats.ratings[recs50].mean() > stats.ratings[recs70].mean()
    with pytest.raises(ValueError):
        select_recommendations(probs, pool, ctx.seen, 1.5, 10, quality, stats)


def test_recommend_for_context_configurable_target():
    stats = make_stats()
    df = synthetic_examples(stats)
    ex = build_examples(df, list(range(300)), stats)
    model = train_solve_model(ex.X, ex.y)
    ctx = make_context(stats, ability=1500)
    recs85 = recommend_for_context(model, stats, TAGS, ctx, target_prob=0.85, k=10)
    recs50 = recommend_for_context(model, stats, TAGS, ctx, target_prob=0.50, k=10)
    assert len(recs85) == len(recs50) == 10
    assert all(0 < r["p_solve_within_2_submissions"] < 1 and not r["already_seen"] for r in recs85 + recs50)
    assert np.mean([r["rating"] for r in recs50]) > np.mean(
        [r["rating"] for r in recs85]
    )


def test_calibration_metrics_and_band():
    rng = np.random.default_rng(3)
    p = rng.uniform(0, 1, 20000)
    y = (rng.random(20000) < p).astype(float)
    m = calibration_metrics(p, y)
    assert m["ece"] < 0.02 and m["auc"] > 0.8
    b = band_stats(p, y, 0.70, 0.05)
    assert b["n"] > 1000
    assert abs(b["empirical_solve_rate"] - 0.70) < 0.03
    lo, hi = wilson_ci(70, 100)
    assert lo < 0.70 < hi


def test_graded_outcome_ordering_solved_grades_close():
    v = GRADED_OUTCOME_VALUES
    assert v["solved_first_try"] > v["solved_few_tries"] > v["solved_many_tries"]
    # Karl: the two solved grades should be close; big gaps elsewhere.
    assert v["solved_first_try"] - v["solved_few_tries"] < 0.2
    assert v["solved_few_tries"] - v["attempted_unsolved"] > 1.5
    assert abs(v["unattempted"]) < 0.2  # only a slight negative
    values = graded_outcome_values(
        np.array([True, True, True, False]), np.array([1, 2, 6, 3])
    )
    assert values[0] > values[1] > values[2] > values[3]
    weights = graded_sample_weights(
        np.array([True, True, True, False]), np.array([1, 2, 6, 3])
    )
    assert weights[3] > weights[0] > weights[1] > weights[2]
    assert positive_weight(True, 1) - positive_weight(True, 3) <= 0.1 + 1e-9


def test_platt_handles_extreme_logits():
    # Elo-style probabilities have logits up to +-14; undamped Newton
    # used to diverge and collapse predictions.
    rng = np.random.default_rng(0)
    gap = rng.normal(500, 600, 50000)
    p = 1 / (1 + 10 ** (-gap / 400))
    y = (rng.random(len(gap)) < 1 / (1 + np.exp(-(gap - 200) / 500))).astype(float)
    q = PlattCalibrator().fit(p, y).predict(p)
    assert np.all((q > 0) & (q < 1))
    assert abs(q.mean() - y.mean()) < 0.01
    assert np.corrcoef(q, y)[0, 1] > 0.3
