"""Train + calibrate + evaluate the solve-probability recommender.

    python -m cf_recommender.train_solve --data-dir data --download \
        --out-dir models/solve-prob

Protocol (defined before tuning; see RESULTS.md):
* Fit users and calibration users are disjoint subsets of the dataset's
  train split.  Test users are the dataset's user-disjoint test split
  and are never used for fitting, calibration or model selection.
* Per user: context = earliest 80% of interactions (strictly before
  every target), targets = attempted rated problems in the latest 20%,
  at most 50 targets/user so heavy users don't dominate.
* Problem statistics come from fit users only (leave-one-out on fit rows).
* Calibration (Platt) is fitted on calibration users only.
* Headline proof: among held-out test targets with predicted
  p(solve within 2 submissions) in [0.65, 0.75], the empirical
  solved-within-2 rate,
  with n and a Wilson 95% CI; plus AUC/Brier/log-loss/ECE and the
  full calibration table, against Elo, rating-gap-logistic and
  rating/popularity-only baselines calibrated the same way.
* Recommendation proof: top-10 unseen problems at target p=0.70 (and
  0.60 / 0.80) for sampled test users; predicted-p distribution,
  coverage, rating-vs-ability gap, tag diversity, popularity.

Use --skip-test during development so the test split is not tuned on.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from .data import download_dataset, load_dataset, problem_url
from .solve_prob import (
    FEATURES,
    PlattCalibrator,
    band_stats,
    build_examples,
    build_problem_stats,
    calibration_metrics,
    estimate_theta,
    feature_matrix,
    quality_scores,
    save_solve_bundle,
    select_recommendations,
    train_aux_heads,
    train_solve_model,
)
from .target_recommend import predict_pool, predict_pool_batch

BAD_TAGS = ("*special", "*broken", "interactive")


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -35, 35)))


def fit_baselines(X_fit, y_fit, X_cal, y_cal, X_test):
    """Baselines, each Platt-calibrated on the calibration split."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    gap_idx = [FEATURES.index("gap_last_rating_k"), FEATURES.index("gap_theta_k")]
    pop_idx = [
        FEATURES.index(n)
        for n in (
            "problem_rating_k",
            "log_problem_attempts",
            "problem_solve_rate",
            "problem_first_try_rate",
            "popularity_pct_in_rating",
        )
    ]

    def elo(X):
        return 1 / (1 + 10 ** (-(X[:, FEATURES.index("gap_last_rating_k")] * 1000) / 400))

    raw = {"elo_rating_gap": (elo(X_cal), elo(X_test))}
    for name, cols in [
        ("logistic_rating_gap", gap_idx),
        ("logistic_rating_popularity_only", pop_idx),
    ]:
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        m.fit(X_fit[:, cols], y_fit)
        raw[name] = (m.predict_proba(X_cal[:, cols])[:, 1], m.predict_proba(X_test[:, cols])[:, 1])

    out = {}
    for name, (p_cal, p_test) in raw.items():
        cal = PlattCalibrator().fit(p_cal, y_cal)
        out[name] = cal.predict(p_test)
    return out


def evaluate_recommendations(model, stats, tags, contexts, users_df, target, k=10, seed=42, probs_list=None):
    """Top-k at ``target`` for each context; aggregate targeting stats."""
    pool = stats.rated_pool
    bad = {tags[t] for t in BAD_TAGS if t in tags}
    quality = quality_scores(stats, bad_tag_ids=bad)
    handle_of = {}
    if users_df is not None:
        handle_of = dict(
            zip(users_df["user_index"].to_list(), users_df["handle"].to_list())
        )
    per_user_p, gaps, pop_pcts, uniq_tags, seen_violations = [], [], [], [], 0
    aux_first_all, aux_eventual_all = [], []
    pool_pos = {int(p): j for j, p in enumerate(pool)}
    full_in_band = 0
    examples = []
    # median-ability user as the printed example (not the easiest)
    abilities = np.array([c.ability for c in contexts])
    median_pos = int(np.argsort(abilities)[len(abilities) // 2]) if len(abilities) else -1
    if probs_list is None:
        probs_list = predict_pool_batch(model, contexts, stats, pool)
    for pos, ctx in enumerate(contexts):
        probs = probs_list[pos]
        chosen = select_recommendations(probs, pool, ctx.seen, target, k, quality, stats)
        ps = np.array([probs[pool_pos[p]] for p in chosen])
        per_user_p.append(ps)
        if len(ps) == k and np.all(np.abs(ps - target) <= 0.05):
            full_in_band += 1
        gaps.extend((stats.ratings[chosen] - ctx.ability).tolist())
        if model.aux_heads and chosen:
            aux = model.predict_aux(feature_matrix(ctx, np.array(chosen), stats))
            aux_first_all.extend(np.minimum(aux["first_try"], ps).tolist())
            aux_eventual_all.extend(np.maximum(aux["eventual"], ps).tolist())
        pop_pcts.extend(stats.popularity_pct_in_rating[chosen].tolist())
        tag_set = set()
        for p in chosen:
            tag_set.update(stats.tag_lists[p])
            if p in ctx.seen:
                seen_violations += 1
        uniq_tags.append(len(tag_set))
        if pos == median_pos:
            tag_names = {v: n for n, v in tags.items()}
            examples.append(
                {
                    "handle": handle_of.get(ctx.user_index, str(ctx.user_index)),
                    "ability": ctx.ability,
                    "theta": ctx.theta,
                    "context_problems": ctx.n_context,
                    "recommendations": [
                        {
                            "problem_id": stats.problem_ids[p],
                            "rating": float(stats.ratings[p]),
                            "tags": [tag_names.get(t, str(t)) for t in stats.tag_lists[p]],
                            "p_solve_within_2_submissions": float(probs[pool_pos[p]]),
                            "url": problem_url(stats.problem_ids[p]),
                        }
                        for p in chosen
                    ],
                }
            )
    all_p = np.concatenate(per_user_p) if per_user_p else np.zeros(0)
    return {
        "target": target,
        "k": k,
        "n_users": len(contexts),
        "mean_pred_p": float(all_p.mean()) if len(all_p) else None,
        "median_pred_p": float(np.median(all_p)) if len(all_p) else None,
        "pct_within_0.05_of_target": float(np.mean(np.abs(all_p - target) <= 0.05)) if len(all_p) else None,
        "pct_within_0.10_of_target": float(np.mean(np.abs(all_p - target) <= 0.10)) if len(all_p) else None,
        "coverage_full_k_within_0.05": float(full_in_band / len(contexts)) if contexts else None,
        "median_rating_minus_ability": float(np.median(gaps)) if gaps else None,
        "median_popularity_pct_in_rating": float(np.median(pop_pcts)) if pop_pcts else None,
        "mean_unique_tags_per_list": float(np.mean(uniq_tags)) if uniq_tags else None,
        "seen_violations": int(seen_violations),
        "mean_pred_p_first_try": float(np.mean(aux_first_all)) if aux_first_all else None,
        "mean_pred_p_eventually": float(np.mean(aux_eventual_all)) if aux_eventual_all else None,
        "example_median_ability_user": examples[0] if examples else None,
    }


def naive_offset_recommendations(model, stats, contexts, offset=100, k=10, probs_list=None):
    """Rating-only rule: unseen problems closest to ability+offset.

    Scored with the calibrated model's predicted p (model-estimated
    targeting, not an empirical solve rate) for comparison.
    """
    pool = stats.rated_pool
    ps_all = []
    pool_pos = {int(p): j for j, p in enumerate(pool)}
    if probs_list is None:
        probs_list = predict_pool_batch(model, contexts, stats, pool)
    for ctx, probs in zip(contexts, probs_list):
        dist = np.abs(stats.ratings[pool] - (ctx.ability + offset))
        order = np.argsort(dist)
        chosen = [int(pool[j]) for j in order if int(pool[j]) not in ctx.seen][:k]
        ps_all.extend(probs[pool_pos[p]] for p in chosen)
    ps_all = np.array(ps_all)
    return {
        "rule": f"unseen rated problems with rating closest to ability+{offset}",
        "mean_model_pred_p": float(ps_all.mean()),
        "median_model_pred_p": float(np.median(ps_all)),
        "pct_within_0.05_of_0.70_model_est": float(np.mean(np.abs(ps_all - 0.70) <= 0.05)),
    }



def _corr(a, b):
    from scipy.stats import rankdata

    a, b = np.asarray(a, float), np.asarray(b, float)
    pearson = float(np.corrcoef(a, b)[0, 1])
    spearman = float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])
    slope, intercept = np.polyfit(a, b, 1)
    mapped = slope * a + intercept
    return {
        "n": int(len(a)),
        "pearson": pearson,
        "spearman": spearman,
        "slope": float(slope),
        "intercept": float(intercept),
        "mae_after_linear_map": float(np.mean(np.abs(mapped - b))),
        "rmse_after_linear_map": float(np.sqrt(np.mean((mapped - b) ** 2))),
    }


def irt_validation(ds, stats, eval_df, eval_user_ids):
    """Theta vs known CF ratings; problem-residual vs held-out rates.

    User side: theta is estimated from context outcomes only with a
    flat 1200 prior (NOT anchored to the user's rating, so the
    correlation is not tautological).  Reference rating is the median
    ``final_rating`` in the later target window -- a future snapshot
    never used as a feature.  Reliably rated = >=50 context
    interactions, >=10 rated context rows, last-10 context rating
    std <= 150, >=5 rated target rows.
    Problem side: official rating is a model input by construction,
    so correlating implied difficulty with it would be tautological.
    Instead validate the per-problem residual adjustment: fit-split
    solve-within-2 residual vs held-out residual, for rated problems
    with >=100 fit attempts and >=50 held-out attempts.
    """
    sub = eval_df.filter(pl.col("user_index").is_in(eval_user_ids)).sort(
        ["user_index", "experience_years"]
    )
    uid = sub["user_index"].to_numpy()
    pid = sub["problem_index"].to_numpy().astype(np.int64)
    solved = sub["solved"].to_numpy().astype(bool)
    tries = sub["tries"].cast(pl.Float64).to_numpy()
    final_rating = sub["final_rating"].cast(pl.Float64).to_numpy()
    thetas, abilities, refs = [], [], []
    for user in sorted(eval_user_ids):
        rows = np.where(uid == user)[0]
        if len(rows) < 60:
            continue
        split = int(len(rows) * 0.8)
        ctx, tgt = rows[:split], rows[split:]
        ctx_ratings = final_rating[ctx]
        ctx_ratings = ctx_ratings[np.isfinite(ctx_ratings) & (ctx_ratings > 0)]
        tgt_ratings = final_rating[tgt]
        tgt_ratings = tgt_ratings[np.isfinite(tgt_ratings) & (tgt_ratings > 0)]
        if len(ctx) < 50 or len(ctx_ratings) < 10 or len(tgt_ratings) < 5:
            continue
        if np.std(ctx_ratings[-10:]) > 150:
            continue
        prob_ratings = stats.ratings[pid[ctx]]
        rated = np.isfinite(prob_ratings)
        label = solved[ctx] & (tries[ctx] <= 2)
        thetas.append(
            estimate_theta(prob_ratings[rated], label[rated], prior_mean=1200.0)
        )
        abilities.append(float(ctx_ratings[-1]))
        refs.append(float(np.median(tgt_ratings)))
    thetas, abilities, refs = map(np.array, (thetas, abilities, refs))
    user_side = {
        "filter": ">=50 context interactions, >=10 rated context rows, "
        "last-10 context rating std<=150, >=5 rated target rows; "
        "reference = median final_rating in target window (future, not a feature); "
        "theta from context outcomes only, flat 1200 prior",
        "theta_vs_cf_rating": _corr(thetas, refs),
        "last_context_rating_vs_cf_rating": _corr(abilities, refs),
        "by_reference_band": [],
    }
    slope = user_side["theta_vs_cf_rating"]["slope"]
    intercept = user_side["theta_vs_cf_rating"]["intercept"]
    for lo, hi in [(0, 1200), (1200, 1600), (1600, 2000), (2000, 10000)]:
        mask = (refs >= lo) & (refs < hi)
        if mask.sum() >= 20:
            user_side["by_reference_band"].append(
                {
                    "band": [lo, hi if hi < 10000 else None],
                    "n": int(mask.sum()),
                    "mean_theta": float(thetas[mask].mean()),
                    "mean_reference_rating": float(refs[mask].mean()),
                    "mae_after_linear_map": float(
                        np.mean(np.abs(slope * thetas[mask] + intercept - refs[mask]))
                    ),
                }
            )
    # Problem residual validation.
    agg = (
        eval_df.group_by("problem_index")
        .agg(
            pl.len().alias("att"),
            (pl.col("solved") & (pl.col("tries") <= 2)).sum().alias("sol"),
        )
    )
    test_att = np.zeros(stats.n_problems)
    test_sol = np.zeros(stats.n_problems)
    test_att[agg["problem_index"].to_numpy()] = agg["att"].to_numpy()
    test_sol[agg["problem_index"].to_numpy()] = agg["sol"].to_numpy()
    rated = np.isfinite(stats.ratings)
    mask = rated & (stats.attempts >= 100) & (test_att >= 50)
    fit_residual = stats.solve_rate(np.arange(stats.n_problems)) - stats.bucket_solve_rate
    test_rate = np.where(test_att > 0, test_sol / np.maximum(test_att, 1), np.nan)
    test_bucket = np.full(stats.n_problems, np.nan)
    for rating in np.unique(stats.ratings[rated]):
        idx = np.where(stats.ratings == rating)[0]
        if test_att[idx].sum() > 0:
            test_bucket[idx] = test_sol[idx].sum() / test_att[idx].sum()
    test_residual = test_rate - test_bucket
    problem_side = {
        "filter": "rated problems, >=100 fit attempts, >=50 held-out attempts",
        "note": "official rating is a model input, so difficulty-vs-rating "
        "correlation would be tautological; this validates the residual "
        "adjustment beyond official rating instead",
        "fit_residual_vs_heldout_residual": _corr(
            fit_residual[mask], test_residual[mask]
        ),
    }
    return {"user_theta": user_side, "problem_residual": problem_side}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--calib-users", type=int, default=6000)
    ap.add_argument("--max-targets-per-user", type=int, default=50)
    ap.add_argument("--rec-eval-users", type=int, default=1000)
    ap.add_argument("--out-dir", default="models/solve-prob")
    ap.add_argument("--skip-test", action="store_true",
                    help="development only: evaluate on calibration users, don't touch test")
    args = ap.parse_args()
    t0 = time.time()

    if args.download:
        download_dataset(args.data_dir)
    ds = load_dataset(args.data_dir)
    rng = np.random.default_rng(args.seed)
    train_users = np.array(sorted(ds.train["user_index"].unique().to_list()))
    rng.shuffle(train_users)
    calib_users = sorted(train_users[: args.calib_users].tolist())
    fit_users = sorted(train_users[args.calib_users :].tolist())
    print(f"fit users {len(fit_users)}, calib users {len(calib_users)}, "
          f"test users {ds.test['user_index'].n_unique()}")

    fit_df = ds.train.filter(pl.col("user_index").is_in(fit_users))
    stats = build_problem_stats(ds.problems, fit_df, n_tags=len(ds.tags))
    del fit_df

    fit_ex = build_examples(ds.train, fit_users, stats, loo=True,
                            max_targets_per_user=args.max_targets_per_user)
    cal_ex = build_examples(ds.train, calib_users, stats,
                            max_targets_per_user=args.max_targets_per_user)
    print(f"fit examples {fit_ex.X.shape} base {fit_ex.y.mean():.4f}; "
          f"calib {cal_ex.X.shape} base {cal_ex.y.mean():.4f} [{time.time()-t0:.0f}s]")

    # Graded sample weights were ablated on validation and hurt
    # (AUC 0.7802 -> 0.7763 strong / 0.7791 mild), so the final model
    # is unweighted; graded signal enters via context features and
    # the ordinal aux heads.  See RESULTS.md.
    model = train_solve_model(fit_ex.X, fit_ex.y, seed=args.seed)
    print(f"trained blend [{time.time()-t0:.0f}s]")
    model.calibrator = PlattCalibrator().fit(model.predict_raw(cal_ex.X), cal_ex.y)
    train_aux_heads(
        model,
        fit_ex.X,
        {"first_try": fit_ex.y_first_try, "eventual": fit_ex.y_eventual},
        cal_ex.X,
        {"first_try": cal_ex.y_first_try, "eventual": cal_ex.y_eventual},
    )

    if args.skip_test:
        eval_ex, eval_name = cal_ex, "calibration (development; calibrator fitted here)"
        eval_users_df = ds.users
    else:
        test_users = sorted(ds.test["user_index"].unique().to_list())
        eval_ex = build_examples(ds.test, test_users, stats,
                                 max_targets_per_user=args.max_targets_per_user)
        eval_name = "test (user-disjoint, untouched by fit/calibration)"
        eval_users_df = ds.users
    print(f"eval examples {eval_ex.X.shape} base {eval_ex.y.mean():.4f} [{time.time()-t0:.0f}s]")

    p_eval = model.predict_proba(eval_ex.X)
    results = {
        "label": "solved within 2 submissions | attempted rated problem",
        "eval_split": eval_name,
        "training": {
            "fit_users": len(fit_ex.contexts),
            "calib_users": len(cal_ex.contexts),
            "fit_examples": int(len(fit_ex.y)),
            "calib_examples": int(len(cal_ex.y)),
            "max_targets_per_user": args.max_targets_per_user,
            "context_frac": 0.8,
            "seed": args.seed,
            "model": "logit-average blend: logistic(all features) + monotonic HistGradientBoosting, graded context features, Platt-calibrated on calib users; ordinal aux heads P(first try)/P(eventually)",
        },
        "model": {
            **calibration_metrics(p_eval, eval_ex.y),
            "band_0.70": band_stats(p_eval, eval_ex.y, 0.70, 0.05),
            "band_0.60": band_stats(p_eval, eval_ex.y, 0.60, 0.05),
            "band_0.80": band_stats(p_eval, eval_ex.y, 0.80, 0.05),
        },
        "baselines": {},
        "ordinal_aux_heads": {},
    }
    aux_pred = model.predict_aux(eval_ex.X)
    for name, y_aux in (
        ("first_try", eval_ex.y_first_try),
        ("eventual", eval_ex.y_eventual),
    ):
        if name in aux_pred:
            results["ordinal_aux_heads"][name] = {
                **calibration_metrics(aux_pred[name], y_aux),
            }
    if not args.skip_test:
        baseline_preds = fit_baselines(fit_ex.X, fit_ex.y, cal_ex.X, cal_ex.y, eval_ex.X)
        for name, p in baseline_preds.items():
            results["baselines"][name] = {
                **calibration_metrics(p, eval_ex.y),
                "band_0.70": band_stats(p, eval_ex.y, 0.70, 0.05),
            }

    # Recommendation evaluation on a sample of eval contexts.
    contexts = list(eval_ex.contexts.values())
    rec_rng = np.random.default_rng(args.seed)
    if len(contexts) > args.rec_eval_users:
        pick = rec_rng.choice(len(contexts), args.rec_eval_users, replace=False)
        contexts = [contexts[i] for i in sorted(pick.tolist())]
    probs_list = predict_pool_batch(model, contexts, stats, stats.rated_pool)
    print(f"pool predictions for {len(contexts)} users [{time.time()-t0:.0f}s]")
    results["recommendations"] = {
        f"target_{t:.2f}": evaluate_recommendations(
            model, stats, ds.tags, contexts, eval_users_df, t, probs_list=probs_list
        )
        for t in (0.70, 0.60, 0.80)
    }
    results["recommendations"]["naive_rating_offset_baseline"] = (
        naive_offset_recommendations(
            model, stats, contexts[:200], probs_list=probs_list[:200]
        )
    )
    if args.skip_test:
        results["irt_validation"] = irt_validation(ds, stats, ds.train, calib_users)
    else:
        results["irt_validation"] = irt_validation(
            ds, stats, ds.test, sorted(ds.test["user_index"].unique().to_list())
        )
    results["wall_time_seconds"] = time.time() - t0

    out = Path(args.out_dir)
    save_solve_bundle(model, stats, ds.tags, out, metrics=results)
    (out / "metrics.json").write_text(json.dumps(results, indent=2))
    summary = {
        "eval_split": eval_name,
        "model": {k: v for k, v in results["model"].items() if k != "calibration_table"},
        "baselines": {
            n: {k: v for k, v in b.items() if k != "calibration_table"}
            for n, b in results["baselines"].items()
        },
        "recommendations": {
            n: {k: v for k, v in r.items() if k != "example_median_ability_user"}
            for n, r in results["recommendations"].items()
        },
        "wall_time_seconds": results["wall_time_seconds"],
    }
    print(json.dumps(summary, indent=2))
    print(f"saved bundle + metrics to {out}")


if __name__ == "__main__":
    main()
