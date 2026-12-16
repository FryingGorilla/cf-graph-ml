"""Calibrated solve-probability model: challenging-but-doable problems.

Label definition (important): the target is **solved within
``LABEL_MAX_TRIES`` (=2) submissions**, i.e. ``solved and tries <= 2``
in the cf-interactions dataset.  Why not "eventually solved"?  That
label has a ~93% base rate and even problems rated 1200+ points above
the user's rating are eventually solved ~75% of the time among users
who attempted them, so p(eventual)=0.70 selects absurdly hard problems.
Empirically (train split, by user-rating minus problem-rating):
p(first submission)=0.55 and p(within 2)=0.70 and p(within 3)=0.80 all
land at a problem rating roughly 0-150 points above the user's rating
-- a stretch, not trivial, not absurd.  "70% chance to solve within
2 submissions" is the headline target because it keeps the intuitive
70% number at that sensible difficulty.  Base rate of the label is
~74% among attempted problems.  Labels are conditional on attempting:
users choose what to attempt, so held-out calibration is a proxy for
recommended unseen problems, not a real-world guarantee.

Leak-free protocol:
* A user's context is their earliest interactions; targets are later
  attempted, rated problems.  Context rows must have strictly smaller
  ``experience_years`` than every target row, and target outcomes
  (solved/tries/rating at decisive submission) are never features.
* Problem statistics (popularity, empirical solve-within-2 rate) come
  from the *fit* users only.  For fit rows they are leave-one-out
  adjusted so a row's own label does not leak into its features.
* Calibration (Platt / isotonic) is fitted on separate validation
  users, never on the test users used for the headline numbers.
"""


from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from .graded import graded_outcome_values, graded_sample_weights

# ---------------------------------------------------------------- features

LABEL_MAX_TRIES = 2  # label: solved within this many submissions

FEATURES = [
    "problem_rating_k",
    "gap_last_rating_k",
    "gap_theta_k",
    "gap_solved_p80_k",
    "gap_recent_solved_mean_k",
    "ability_k",
    "theta_k",
    "has_last_rating",
    "log_context_size",
    "context_solve_rate",
    "context_first_try_rate",
    "recent_solve_rate",
    "solved_rating_mean_k",
    "solved_rating_p90_k",
    "attempted_rating_mean_k",
    "experience_span_years",
    "mean_log_tries",
    "rating_trend_k",
    "log_problem_attempts",
    "problem_solve_rate",
    "problem_first_try_rate",
    "problem_solve_rate_residual",
    "tag_affinity_mean",
    "tag_affinity_min",
    "log_tag_attempts_mean",
    "tag_solved_rating_gap_k",
    "n_tags",
    "contest_number_k",
    "problem_letter",
    "popularity_pct_in_rating",
    "context_graded_mean",
    "tag_graded_affinity_mean",
    "tag_graded_affinity_min",
]
N_FEATURES = len(FEATURES)
_IDX = {name: i for i, name in enumerate(FEATURES)}

THETA_SCALE = 500.0  # logit = (theta - problem_rating) / THETA_SCALE


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -35, 35)))


def estimate_theta(
    problem_ratings: np.ndarray,
    solved: np.ndarray,
    prior_mean: float = 1200.0,
    prior_sd: float = 500.0,
) -> float:
    """1-parameter IRT ability from context outcomes (Newton, Gaussian prior)."""
    ratings = np.asarray(problem_ratings, dtype=np.float64)
    y = np.asarray(solved, dtype=np.float64)
    ok = np.isfinite(ratings)
    ratings, y = ratings[ok], y[ok]
    if len(ratings) == 0:
        return float(prior_mean)
    theta = float(prior_mean)
    for _ in range(50):
        p = _sigmoid((theta - ratings) / THETA_SCALE)
        grad = np.sum(y - p) / THETA_SCALE - (theta - prior_mean) / prior_sd**2
        hess = -np.sum(p * (1 - p)) / THETA_SCALE**2 - 1.0 / prior_sd**2
        step = grad / hess
        theta -= step
        if abs(step) < 1e-6:
            break
    return float(np.clip(theta, 0, 4500))


# ------------------------------------------------------------- problem stats


@dataclass
class ProblemStats:
    """Static per-problem data + fit-split empirical statistics."""

    problem_ids: list[str]
    ratings: np.ndarray  # float, NaN where unrated
    tag_lists: list[list[int]]
    n_tags: int
    attempts: np.ndarray  # fit-split attempt counts
    solves: np.ndarray
    first_try_solves: np.ndarray
    global_solve_rate: float = 0.74
    global_first_try_rate: float = 0.57
    _tag_matrix: np.ndarray | None = field(default=None, repr=False)
    _popularity_pct: np.ndarray | None = field(default=None, repr=False)
    _bucket_rate: np.ndarray | None = field(default=None, repr=False)
    _contest: np.ndarray | None = field(default=None, repr=False)
    _letter: np.ndarray | None = field(default=None, repr=False)

    @property
    def n_problems(self) -> int:
        return len(self.problem_ids)

    @property
    def rated_pool(self) -> np.ndarray:
        return np.where(np.isfinite(self.ratings))[0].astype(np.int64)

    @property
    def tag_matrix(self) -> np.ndarray:
        if self._tag_matrix is None:
            m = np.zeros((self.n_problems, self.n_tags), dtype=np.float32)
            for i, tags in enumerate(self.tag_lists):
                if tags:
                    m[i, tags] = 1.0
            self._tag_matrix = m
        return self._tag_matrix

    @property
    def popularity_pct_in_rating(self) -> np.ndarray:
        if self._popularity_pct is None:
            pct = np.zeros(self.n_problems, dtype=np.float64)
            log_att = np.log1p(self.attempts)
            for rating in np.unique(self.ratings[np.isfinite(self.ratings)]):
                idx = np.where(self.ratings == rating)[0]
                order = np.argsort(np.argsort(log_att[idx]))
                pct[idx] = order / max(len(idx) - 1, 1)
            self._popularity_pct = pct
        return self._popularity_pct

    @property
    def bucket_solve_rate(self) -> np.ndarray:
        """Mean fit solve rate among problems with the same rating."""
        if self._bucket_rate is None:
            rate = np.full(self.n_problems, self.global_solve_rate)
            for rating in np.unique(self.ratings[np.isfinite(self.ratings)]):
                idx = np.where(self.ratings == rating)[0]
                att = self.attempts[idx].sum()
                if att > 0:
                    rate[idx] = self.solves[idx].sum() / att
            self._bucket_rate = rate
        return self._bucket_rate

    @property
    def contest_numbers(self) -> np.ndarray:
        if self._contest is None:
            self._contest = np.array([contest_number(pid) for pid in self.problem_ids])
        return self._contest

    @property
    def problem_letters(self) -> np.ndarray:
        if self._letter is None:
            self._letter = np.array([problem_letter(pid) for pid in self.problem_ids])
        return self._letter

    def solve_rate(self, idx: np.ndarray, loo_labels: np.ndarray | None = None) -> np.ndarray:
        att = self.attempts[idx].astype(np.float64)
        sol = self.solves[idx].astype(np.float64)
        if loo_labels is not None:  # remove the row's own contribution
            att = np.maximum(att - 1, 0)
            sol = np.maximum(sol - loo_labels, 0)
        return (sol + 50 * self.global_solve_rate) / (att + 50)

    def first_try_rate(self, idx: np.ndarray, loo_labels: np.ndarray | None = None) -> np.ndarray:
        att = self.attempts[idx].astype(np.float64)
        sol = self.first_try_solves[idx].astype(np.float64)
        if loo_labels is not None:
            att = np.maximum(att - 1, 0)
            sol = np.maximum(sol - loo_labels, 0)
        return (sol + 50 * self.global_first_try_rate) / (att + 50)


def build_problem_stats(
    problems: pl.DataFrame, fit_interactions: pl.DataFrame, n_tags: int
) -> ProblemStats:
    problems = problems.sort("problem_index")
    n = problems.height
    attempts = np.zeros(n, dtype=np.float64)
    solves = np.zeros(n, dtype=np.float64)
    first = np.zeros(n, dtype=np.float64)
    agg = (
        fit_interactions.group_by("problem_index")
        .agg(
            pl.len().alias("att"),
            (pl.col("solved") & (pl.col("tries") <= LABEL_MAX_TRIES)).sum().alias("sol"),
            (pl.col("solved") & (pl.col("tries") == 1)).sum().alias("first"),
        )
    )
    idx = agg["problem_index"].to_numpy()
    attempts[idx] = agg["att"].to_numpy()
    solves[idx] = agg["sol"].to_numpy()
    first[idx] = agg["first"].to_numpy()
    total = max(attempts.sum(), 1)
    return ProblemStats(
        problem_ids=problems["problem_id"].to_list(),
        ratings=problems["problem_rating"].cast(pl.Float64).to_numpy(),
        tag_lists=[list(t or []) for t in problems["problem_tags"].to_list()],
        n_tags=n_tags,
        attempts=attempts,
        solves=solves,
        first_try_solves=first,
        global_solve_rate=float(solves.sum() / total),
        global_first_try_rate=float(first.sum() / total),
    )


def contest_number(problem_id: str) -> float:
    m = re.match(r"(\d+)\.", problem_id or "")
    if not m:
        return 0.0
    n = int(m.group(1))
    return float(n) if n < 100000 else 0.0  # gym ids are not recency


def problem_letter(problem_id: str) -> float:
    if "." not in (problem_id or ""):
        return 0.0
    index = problem_id.split(".", 1)[1]
    return float(ord(index[0].upper()) - ord("A") + 1) if index else 0.0


# -------------------------------------------------------------- user context


@dataclass
class UserContext:
    user_index: int
    seen: set[int]
    n_context: int
    ability: float  # best ability estimate (last rating or theta)
    last_rating: float
    has_last_rating: bool
    theta: float
    solve_rate: float
    first_try_rate: float
    recent_solve_rate: float
    solved_rating_mean: float
    solved_rating_p80: float
    solved_rating_p90: float
    recent_solved_mean: float
    attempted_rating_mean: float
    experience_span: float
    mean_log_tries: float
    rating_trend: float
    tag_attempts: np.ndarray
    tag_solves: np.ndarray
    tag_solved_rating_sum: np.ndarray
    tag_solved_rating_count: np.ndarray
    graded_mean: float = 0.0
    tag_graded_sum: np.ndarray | None = None


def build_context(
    user_index: int,
    problem_index: np.ndarray,
    solved: np.ndarray,
    tries: np.ndarray,
    final_rating: np.ndarray,
    experience: np.ndarray,
    stats: ProblemStats,
    current_rating: float | None = None,
) -> UserContext:
    """Context features from history rows only (already time-sorted)."""
    problem_index = np.asarray(problem_index, dtype=np.int64)
    solved = np.asarray(solved, dtype=bool)
    tries = np.asarray(tries, dtype=np.float64)
    final_rating = np.asarray(final_rating, dtype=np.float64)
    experience = np.asarray(experience, dtype=np.float64)
    n = len(problem_index)
    prob_ratings = stats.ratings[problem_index] if n else np.zeros(0)
    rated = np.isfinite(prob_ratings)

    known_ratings = final_rating[np.isfinite(final_rating) & (final_rating > 0)]
    if current_rating is not None and current_rating > 0:
        last_rating, has_last = float(current_rating), True
    elif len(known_ratings):
        last_rating, has_last = float(known_ratings[-1]), True
    else:
        last_rating, has_last = 1200.0, False

    label = solved & (tries <= LABEL_MAX_TRIES)
    theta = estimate_theta(
        prob_ratings[rated], label[rated], prior_mean=last_rating if has_last else 1200.0
    )
    ability = last_rating if has_last else theta

    solved_ratings = prob_ratings[rated & solved]
    recent = slice(max(0, n - 50), n)
    recent_solved = prob_ratings[recent][np.isfinite(prob_ratings[recent]) & solved[recent]]

    def _q(a: np.ndarray, q: float, default: float) -> float:
        return float(np.quantile(a, q)) if len(a) else default

    graded = graded_outcome_values(solved, tries) if n else np.zeros(0)
    tag_attempts = np.zeros(stats.n_tags)
    tag_solves = np.zeros(stats.n_tags)
    tag_sr_sum = np.zeros(stats.n_tags)
    tag_sr_cnt = np.zeros(stats.n_tags)
    if n:
        tm = stats.tag_matrix[problem_index]  # (n, n_tags)
        tag_attempts = tm.sum(axis=0).astype(np.float64)
        tag_solves = (tm * label[:, None]).sum(axis=0).astype(np.float64)
        tag_graded_sum = (tm * graded[:, None]).sum(axis=0).astype(np.float64)
        solved_rated = rated & solved
        if solved_rated.any():
            w = np.where(solved_rated, prob_ratings, 0.0)
            tag_sr_sum = (tm * w[:, None]).sum(axis=0).astype(np.float64)
            tag_sr_cnt = (tm * solved_rated[:, None]).sum(axis=0).astype(np.float64)

    if n == 0:
        tag_graded_sum = np.zeros(stats.n_tags)
    trend = 0.0
    if len(known_ratings) >= 10:
        trend = float(np.median(known_ratings[-10:]) - np.median(known_ratings[:10]))

    return UserContext(
        user_index=int(user_index),
        seen=set(problem_index.tolist()),
        n_context=n,
        ability=float(ability),
        last_rating=float(last_rating),
        has_last_rating=has_last,
        theta=float(theta),
        solve_rate=float(label.mean()) if n else stats.global_solve_rate,
        first_try_rate=float((solved & (tries == 1)).mean()) if n else stats.global_first_try_rate,
        recent_solve_rate=float(label[recent].mean()) if n else stats.global_solve_rate,
        solved_rating_mean=float(solved_ratings.mean()) if len(solved_ratings) else ability,
        solved_rating_p80=_q(solved_ratings, 0.8, ability),
        solved_rating_p90=_q(solved_ratings, 0.9, ability),
        recent_solved_mean=float(recent_solved.mean()) if len(recent_solved) else ability,
        attempted_rating_mean=float(prob_ratings[rated].mean()) if rated.any() else ability,
        experience_span=float(experience.max() - experience.min()) if n else 0.0,
        mean_log_tries=float(np.log1p(tries).mean()) if n else 0.0,
        rating_trend=trend,
        tag_attempts=tag_attempts,
        tag_solves=tag_solves,
        tag_solved_rating_sum=tag_sr_sum,
        tag_solved_rating_count=tag_sr_cnt,
        graded_mean=float(graded.mean()) if n else 0.0,
        tag_graded_sum=tag_graded_sum,
    )


def context_from_frame(
    history: pl.DataFrame,
    stats: ProblemStats,
    user_index: int = 0,
    current_rating: float | None = None,
) -> UserContext:
    if history.height:
        history = history.sort("experience_years")
    return build_context(
        user_index,
        history["problem_index"].to_numpy() if history.height else np.zeros(0, dtype=int),
        history["solved"].to_numpy() if history.height else np.zeros(0, dtype=bool),
        history["tries"].cast(pl.Float64).to_numpy() if history.height else np.zeros(0),
        history["final_rating"].cast(pl.Float64).to_numpy() if history.height else np.zeros(0),
        history["experience_years"].to_numpy() if history.height else np.zeros(0),
        stats,
        current_rating=current_rating,
    )


# ------------------------------------------------------------ feature matrix


def feature_matrix(
    ctx: UserContext,
    candidate_idx: np.ndarray,
    stats: ProblemStats,
    loo_labels: np.ndarray | None = None,
    loo_first_try: np.ndarray | None = None,
) -> np.ndarray:
    """(len(candidate_idx), N_FEATURES) float32 for one user context."""
    idx = np.asarray(candidate_idx, dtype=np.int64)
    m = len(idx)
    X = np.zeros((m, N_FEATURES), dtype=np.float32)
    if m == 0:
        return X
    rating = stats.ratings[idx]
    rating_filled = np.where(np.isfinite(rating), rating, ctx.ability)

    X[:, _IDX["problem_rating_k"]] = rating_filled / 1000
    X[:, _IDX["gap_last_rating_k"]] = (ctx.last_rating - rating_filled) / 1000
    X[:, _IDX["gap_theta_k"]] = (ctx.theta - rating_filled) / 1000
    X[:, _IDX["gap_solved_p80_k"]] = (ctx.solved_rating_p80 - rating_filled) / 1000
    X[:, _IDX["gap_recent_solved_mean_k"]] = (ctx.recent_solved_mean - rating_filled) / 1000
    X[:, _IDX["ability_k"]] = ctx.ability / 1000
    X[:, _IDX["theta_k"]] = ctx.theta / 1000
    X[:, _IDX["has_last_rating"]] = float(ctx.has_last_rating)
    X[:, _IDX["log_context_size"]] = math.log1p(ctx.n_context)
    X[:, _IDX["context_solve_rate"]] = ctx.solve_rate
    X[:, _IDX["context_first_try_rate"]] = ctx.first_try_rate
    X[:, _IDX["recent_solve_rate"]] = ctx.recent_solve_rate
    X[:, _IDX["solved_rating_mean_k"]] = ctx.solved_rating_mean / 1000
    X[:, _IDX["solved_rating_p90_k"]] = ctx.solved_rating_p90 / 1000
    X[:, _IDX["attempted_rating_mean_k"]] = ctx.attempted_rating_mean / 1000
    X[:, _IDX["experience_span_years"]] = min(ctx.experience_span, 15.0)
    X[:, _IDX["mean_log_tries"]] = ctx.mean_log_tries
    X[:, _IDX["rating_trend_k"]] = ctx.rating_trend / 1000

    att = stats.attempts[idx].astype(np.float64)
    if loo_labels is not None:
        att = np.maximum(att - 1, 0)
    X[:, _IDX["log_problem_attempts"]] = np.log1p(att)
    sr = stats.solve_rate(idx, loo_labels)
    X[:, _IDX["problem_solve_rate"]] = sr
    X[:, _IDX["problem_first_try_rate"]] = stats.first_try_rate(idx, loo_first_try)
    X[:, _IDX["problem_solve_rate_residual"]] = sr - stats.bucket_solve_rate[idx]

    # Tag affinity: smoothed per-tag solve rate minus the user's overall rate.
    overall = ctx.solve_rate
    tag_rate = (ctx.tag_solves + 20 * overall) / (ctx.tag_attempts + 20)
    affinity = tag_rate - overall  # (n_tags,)
    tm = stats.tag_matrix[idx]  # (m, n_tags)
    n_tags = tm.sum(axis=1)
    safe = np.maximum(n_tags, 1)
    X[:, _IDX["tag_affinity_mean"]] = (tm @ affinity) / safe
    # min affinity among the candidate's tags (0 when untagged)
    aff_masked = np.where(tm > 0, affinity[None, :], np.inf)
    aff_min = aff_masked.min(axis=1)
    X[:, _IDX["tag_affinity_min"]] = np.where(np.isfinite(aff_min), aff_min, 0.0)
    X[:, _IDX["log_tag_attempts_mean"]] = np.log1p((tm @ ctx.tag_attempts) / safe)
    tag_solved_mean = np.where(
        ctx.tag_solved_rating_count > 0,
        ctx.tag_solved_rating_sum / np.maximum(ctx.tag_solved_rating_count, 1),
        ctx.solved_rating_mean,
    )
    X[:, _IDX["tag_solved_rating_gap_k"]] = (
        (tm @ tag_solved_mean) / safe - rating_filled
    ) / 1000
    X[:, _IDX["n_tags"]] = n_tags
    X[:, _IDX["contest_number_k"]] = stats.contest_numbers[idx] / 1000
    X[:, _IDX["problem_letter"]] = stats.problem_letters[idx]
    X[:, _IDX["popularity_pct_in_rating"]] = stats.popularity_pct_in_rating[idx]
    # Graded outcome signal (see graded.py): first-try 1.0, few-tries
    # 0.85 (close), many-tries 0.6, attempted-unsolved -1.0.
    X[:, _IDX["context_graded_mean"]] = ctx.graded_mean
    tag_graded_sum = (
        ctx.tag_graded_sum if ctx.tag_graded_sum is not None else np.zeros(stats.n_tags)
    )
    tag_graded_mean = (tag_graded_sum + 20 * ctx.graded_mean) / (ctx.tag_attempts + 20)
    graded_affinity = tag_graded_mean - ctx.graded_mean
    X[:, _IDX["tag_graded_affinity_mean"]] = (tm @ graded_affinity) / safe
    g_masked = np.where(tm > 0, graded_affinity[None, :], np.inf)
    g_min = g_masked.min(axis=1)
    X[:, _IDX["tag_graded_affinity_min"]] = np.where(np.isfinite(g_min), g_min, 0.0)
    return X


# ---------------------------------------------------------- example building


@dataclass
class Examples:
    X: np.ndarray
    y: np.ndarray
    user_index: np.ndarray
    problem_index: np.ndarray
    contexts: dict[int, UserContext]
    sample_weight: np.ndarray | None = None
    y_first_try: np.ndarray | None = None
    y_eventual: np.ndarray | None = None


def build_examples(
    df: pl.DataFrame,
    user_ids: list[int],
    stats: ProblemStats,
    context_frac: float = 0.8,
    min_context: int = 10,
    max_targets_per_user: int = 50,
    loo: bool = False,
    seed: int = 42,
) -> Examples:
    """Temporal examples: earliest context_frac = context, rest = targets.

    Targets are attempted *rated* problems.  Context rows must precede
    every target in experience_years.  At most ``max_targets_per_user``
    targets per user (evenly spaced) so heavy users don't dominate.
    """
    rated = np.isfinite(stats.ratings)
    sub = df.filter(pl.col("user_index").is_in(user_ids)).sort(
        ["user_index", "experience_years"]
    )
    uid = sub["user_index"].to_numpy()
    pid = sub["problem_index"].to_numpy().astype(np.int64)
    solved = sub["solved"].to_numpy().astype(bool)
    tries = sub["tries"].cast(pl.Float64).to_numpy()
    final_rating = sub["final_rating"].cast(pl.Float64).to_numpy()
    experience = sub["experience_years"].to_numpy().astype(np.float64)

    boundaries = np.searchsorted(uid, np.array(sorted(user_ids), dtype=uid.dtype), side="left")
    boundaries = np.append(boundaries, len(uid))
    sorted_users = sorted(user_ids)

    Xs, ys, us, ps, ws, y1s, yes = [], [], [], [], [], [], []
    contexts: dict[int, UserContext] = {}
    for ui, user in enumerate(sorted_users):
        lo, hi = boundaries[ui], boundaries[ui + 1]
        # searchsorted boundaries assume every requested user is present;
        # guard against absent users shifting the slices.
        if lo >= hi or uid[lo] != user:
            # fall back to a direct slice lookup
            rows = np.where(uid == user)[0]
            if len(rows) == 0:
                continue
            lo, hi = rows[0], rows[-1] + 1
        n = hi - lo
        split = int(n * context_frac)
        if split < min_context or split >= n:
            continue
        target_rows = np.arange(lo + split, hi)
        target_rows = target_rows[rated[pid[target_rows]]]
        if len(target_rows) == 0:
            continue
        first_target_exp = experience[target_rows].min()
        ctx_rows = np.arange(lo, lo + split)
        ctx_rows = ctx_rows[experience[ctx_rows] < first_target_exp]
        if len(ctx_rows) < min_context:
            continue
        if len(target_rows) > max_targets_per_user:
            pick = np.linspace(0, len(target_rows) - 1, max_targets_per_user).round().astype(int)
            target_rows = target_rows[np.unique(pick)]
        ctx = build_context(
            user,
            pid[ctx_rows],
            solved[ctx_rows],
            tries[ctx_rows],
            final_rating[ctx_rows],
            experience[ctx_rows],
            stats,
        )
        contexts[user] = ctx
        cand = pid[target_rows]
        labels = (solved[target_rows] & (tries[target_rows] <= LABEL_MAX_TRIES)).astype(np.float64)
        first_try = (solved[target_rows] & (tries[target_rows] == 1)).astype(np.float64)
        Xs.append(
            feature_matrix(
                ctx,
                cand,
                stats,
                loo_labels=labels if loo else None,
                loo_first_try=first_try if loo else None,
            )
        )
        ys.append(labels)
        ws.append(graded_sample_weights(solved[target_rows], tries[target_rows]))
        y1s.append(first_try)
        yes.append(solved[target_rows].astype(np.float64))
        us.append(np.full(len(cand), user, dtype=np.int64))
        ps.append(cand)
    if not Xs:
        raise ValueError("no examples built (check min_context / user ids)")
    return Examples(
        X=np.vstack(Xs),
        y=np.concatenate(ys),
        user_index=np.concatenate(us),
        problem_index=np.concatenate(ps),
        contexts=contexts,
        sample_weight=np.concatenate(ws),
        y_first_try=np.concatenate(y1s),
        y_eventual=np.concatenate(yes),
    )


# --------------------------------------------------------------- calibration


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class PlattCalibrator:
    """p_cal = sigmoid(a*logit(p) + b), fitted by damped Newton's method.

    Logits are standardized internally: raw Elo-style probabilities
    have logits up to +-14, which makes undamped Newton diverge.
    """

    def fit(self, p: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        x = _logit(np.asarray(p, dtype=np.float64))
        y = np.asarray(y, dtype=np.float64)
        self._mu = float(x.mean())
        self._sd = float(x.std()) or 1.0
        z = (x - self._mu) / self._sd
        a, b = self._sd, self._mu  # identity map in z-space

        def nll(a, b):
            q = np.clip(_sigmoid(a * z + b), 1e-12, 1 - 1e-12)
            return -float(np.sum(y * np.log(q) + (1 - y) * np.log(1 - q)))

        cur = nll(a, b)
        for _ in range(100):
            q = _sigmoid(a * z + b)
            r = q - y
            w = np.maximum(q * (1 - q), 1e-9)
            grad = np.array([np.sum(r * z) + 1e-6 * a, np.sum(r)])
            hess = np.array(
                [[np.sum(w * z * z) + 1e-6, np.sum(w * z)],
                 [np.sum(w * z), np.sum(w)]]
            )
            step = np.linalg.solve(hess, grad)
            scale = 1.0
            while scale > 1e-8:
                na, nb = a - scale * step[0], b - scale * step[1]
                val = nll(na, nb)
                if np.isfinite(val) and val <= cur:
                    break
                scale *= 0.5
            a, b, cur = na, nb, val
            if scale * np.max(np.abs(step)) < 1e-10:
                break
        # back to raw-logit space: a_raw * x + b_raw
        self.a_ = float(a / self._sd)
        self.b_ = float(b - a * self._mu / self._sd)
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        return _sigmoid(self.a_ * _logit(np.asarray(p, dtype=np.float64)) + self.b_)


class IsotonicCalibrator:
    def fit(self, p: np.ndarray, y: np.ndarray) -> "IsotonicCalibrator":
        from sklearn.isotonic import IsotonicRegression

        self._iso = IsotonicRegression(out_of_bounds="clip", y_min=0.001, y_max=0.999)
        self._iso.fit(np.asarray(p), y)
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        return np.clip(self._iso.predict(np.asarray(p)), 0.001, 0.999)


# ------------------------------------------------------------------- metrics


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    phat = k / n
    denom = 1 + z**2 / n
    centre = (phat + z**2 / (2 * n)) / denom
    half = z * math.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def calibration_metrics(p: np.ndarray, y: np.ndarray) -> dict:
    from sklearn.metrics import log_loss, roc_auc_score

    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    y = np.asarray(y, dtype=np.float64)
    bins = [0.0, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0]
    table, ece = [], 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (p >= lo) & (p < hi if hi < 1.0 else p <= hi)
        n = int(mask.sum())
        if n == 0:
            table.append({"lo": lo, "hi": hi, "n": 0, "mean_pred": None, "solve_rate": None})
            continue
        mean_pred, rate = float(p[mask].mean()), float(y[mask].mean())
        ece += n / len(y) * abs(mean_pred - rate)
        table.append(
            {"lo": lo, "hi": hi, "n": n, "mean_pred": mean_pred, "solve_rate": rate}
        )
    return {
        "n": int(len(y)),
        "base_rate": float(y.mean()),
        "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else None,
        "brier": float(np.mean((p - y) ** 2)),
        "log_loss": float(log_loss(y, p)),
        "ece": float(ece),
        "calibration_table": table,
    }


def band_stats(p: np.ndarray, y: np.ndarray, target: float = 0.70, half_width: float = 0.05) -> dict:
    p = np.asarray(p)
    y = np.asarray(y)
    mask = (p >= target - half_width) & (p <= target + half_width)
    n = int(mask.sum())
    k = int(y[mask].sum()) if n else 0
    lo, hi = wilson_ci(k, n)
    return {
        "target": target,
        "band": [target - half_width, target + half_width],
        "n": n,
        "share_of_examples": float(n / len(y)) if len(y) else 0.0,
        "mean_pred": float(p[mask].mean()) if n else None,
        "empirical_solve_rate": float(k / n) if n else None,
        "wilson_95_ci": [lo, hi],
    }


# ------------------------------------------------------- recommendation pick


def quality_scores(stats: ProblemStats, bad_tag_ids: set[int] | None = None) -> np.ndarray:
    """Within-band ranking quality: popularity-forward, slight recency.

    Validation (496 calibration users, in-band top-10): ranking by
    popularity alone gave held-out attempted hit@10 0.361 but only
    10.0 unique tags/list; a diversity-first quality score gave
    0.218 hit@10 with 17.3 tags.  This popularity-forward score with
    the greedy tag-diversity penalty in select_recommendations gave
    0.327 hit@10 with 14.5 tags -- most of the engagement gain,
    keeping real tag diversity.  GNN+popularity was best (0.393) but
    needs a second trained model for +0.03 over popularity alone;
    see RESULTS.md.
    """
    bad = bad_tag_ids or set()
    attempts = stats.attempts.astype(np.float64)
    quality = 0.35 * (np.log1p(attempts) - 7.0)
    if stats.contest_numbers is not None:
        contest = np.nan_to_num(stats.contest_numbers, nan=0.0)
        quality = quality + 0.15 * np.clip((contest - 1000.0) / 1000.0, -1.0, 1.0)
    quality[stats.ratings <= 0] = -np.inf
    quality[attempts < 20] = -np.inf
    for i, tags in enumerate(stats.tag_lists):
        if bad.intersection(tags):
            quality[i] = -np.inf
    return quality


def select_recommendations(
    probs: np.ndarray,
    pool: np.ndarray,
    seen: set[int],
    target: float,
    k: int,
    quality: np.ndarray,
    stats: ProblemStats,
    diversity_penalty: float = 0.35,
    aux_eventual: np.ndarray | None = None,
    aux_first_try: np.ndarray | None = None,
) -> list[int]:
    """Greedy top-k unseen problems with p close to target.

    Uses the narrowest band around ``target`` that still contains at
    least k quality-eligible unseen problems; within the band, ranks by
    quality minus a tag-overlap (Jaccard) diversity penalty and a small
    closeness term.
    """
    if not 0.0 < target < 1.0:
        raise ValueError("target must be in (0, 1)")
    probs = np.asarray(probs, dtype=np.float64)
    eligible = np.array(
        [j for j, p in enumerate(pool) if int(p) not in seen and np.isfinite(quality[p])],
        dtype=np.int64,
    )
    if len(eligible) < k:  # relax quality filter rather than return too few
        eligible = np.array(
            [j for j, p in enumerate(pool) if int(p) not in seen], dtype=np.int64
        )
    chosen_pool_idx: list[int] = []
    for half_width in (0.05, 0.10, 0.15, 0.25, 1.0):
        in_band = eligible[np.abs(probs[eligible] - target) <= half_width]
        if len(in_band) >= k or half_width == 1.0:
            chosen_pool_idx = in_band.tolist()
            break
    # Greedy quality + diversity selection within the band.  Pre-filter
    # to the best 200 by quality/closeness so this stays fast on a
    # 12.7k pool evaluated for many users.
    if len(chosen_pool_idx) > 200:
        cand = np.array(chosen_pool_idx)
        q = np.where(np.isfinite(quality[pool[cand]]), quality[pool[cand]], -1.0)
        score = q - 2.0 * np.abs(probs[cand] - target)
        if aux_eventual is not None:
            score = score + 0.4 * aux_eventual[cand]
        if aux_first_try is not None:
            score = score - 0.4 * np.clip(aux_first_try[cand] - 0.75, 0, 0.25) / 0.25
        chosen_pool_idx = cand[np.argsort(-score)[:200]].tolist()
    remaining = set(chosen_pool_idx)
    tag_sets = {j: set(stats.tag_lists[int(pool[j])]) for j in remaining}
    base_score = {}
    for j in remaining:
        q = quality[int(pool[j])]
        score = (q if np.isfinite(q) else -1.0) - 2.0 * abs(probs[j] - target)
        if aux_eventual is not None:
            score += 0.4 * aux_eventual[j]
        if aux_first_try is not None:
            score -= 0.4 * float(np.clip(aux_first_try[j] - 0.75, 0, 0.25)) / 0.25
        base_score[j] = score
    selected: list[int] = []
    selected_tags: list[set[int]] = []
    while remaining and len(selected) < k:
        best_j, best_score = None, -np.inf
        for j in remaining:
            score = base_score[j]
            tags = tag_sets[j]
            for prev in selected_tags:
                union = tags | prev
                if union:
                    score -= diversity_penalty * len(tags & prev) / len(union)
            if score > best_score:
                best_j, best_score = j, score
        selected.append(int(pool[best_j]))
        selected_tags.append(set(stats.tag_lists[int(pool[best_j])]))
        remaining.remove(best_j)
    return selected


# --------------------------------------------------------------------- model


def _monotonic_constraints(feature_names=None) -> np.ndarray:
    names = feature_names or FEATURES
    mono = np.zeros(len(names), dtype=int)
    for i, name in enumerate(names):
        if name.startswith("gap_") or name in (
            "problem_solve_rate",
            "problem_first_try_rate",
            "tag_affinity_mean",
            "tag_affinity_min",
            "ability_k",
            "theta_k",
        ):
            mono[i] = 1
        if name == "problem_rating_k":
            mono[i] = -1
    return mono


@dataclass
class SolveProbModel:
    """Logit-average blend of logistic regression and monotonic HGB.

    The logistic part extrapolates smoothly to problems far above a
    user's rating (where a 70% eventual-solve target lives); the
    monotonic gradient-boosted part captures interactions.  On
    validation users the blend beat either part alone on AUC/Brier and
    its Platt-calibrated 0.65-0.75 band is the headline calibration
    check in RESULTS.md.  ``calibrator`` is fitted on validation users only.
    """

    logistic: object = None
    hgb: object = None
    calibrator: object = None
    blend_weight_hgb: float = 0.5
    # Ordinal cumulative heads: {"first_try": (model, calibrator),
    # "eventual": (model, calibrator)} -- logistic-only, same features.
    aux_heads: dict = field(default_factory=dict)

    def predict_raw(self, X: np.ndarray) -> np.ndarray:
        p_log = self.logistic.predict_proba(X)[:, 1]
        p_hgb = self.hgb.predict_proba(X)[:, 1]
        w = self.blend_weight_hgb
        return _sigmoid((1 - w) * _logit(p_log) + w * _logit(p_hgb))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = self.predict_raw(X)
        if self.calibrator is not None:
            p = self.calibrator.predict(p)
        return np.clip(p, 0.001, 0.999)

    def predict_aux(self, X: np.ndarray) -> dict[str, np.ndarray]:
        out = {}
        for name, (head, calibrator) in self.aux_heads.items():
            p = head.predict_proba(X)[:, 1]
            if calibrator is not None:
                p = calibrator.predict(p)
            out[name] = np.clip(p, 0.001, 0.999)
        return out


def train_solve_model(X: np.ndarray, y: np.ndarray, seed: int = 42, sample_weight: np.ndarray | None = None, feature_names=None) -> SolveProbModel:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    logistic = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000)
    )
    logistic.fit(X, y, logisticregression__sample_weight=sample_weight)
    hgb = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.06,
        max_leaf_nodes=31,
        min_samples_leaf=200,
        l2_regularization=1.0,
        monotonic_cst=_monotonic_constraints(feature_names),
        random_state=seed,
    )
    hgb.fit(X, y, sample_weight=sample_weight)
    return SolveProbModel(logistic=logistic, hgb=hgb)


def train_aux_heads(model: SolveProbModel, X_fit, aux_fit: dict, X_cal, aux_cal: dict) -> None:
    """Ordinal cumulative heads P(first try) and P(eventually solve).

    Logistic-only (cheap, smooth extrapolation), Platt-calibrated on
    the calibration split.  Together with the headline
    P(within 2 tries) they form the ordered thresholds
    first-try <= within-2 <= eventual (enforced at predict time in
    recommend_for_context by clipping, since heads are fit separately).
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    for name in ("first_try", "eventual"):
        head = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        head.fit(X_fit, aux_fit[name])
        calibrator = PlattCalibrator().fit(
            head.predict_proba(X_cal)[:, 1], aux_cal[name]
        )
        model.aux_heads[name] = (head, calibrator)


# -------------------------------------------------------------------- bundle


def save_solve_bundle(
    model: SolveProbModel,
    stats: ProblemStats,
    tags: dict[str, int],
    out_dir,
    metrics: dict | None = None,
) -> None:
    """Save model + problem stats.  The pickle is our own trained bundle;
    only load bundles you trained yourself."""
    import json
    import pickle
    from pathlib import Path

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "model.pkl", "wb") as f:
        pickle.dump(model, f)
    metadata = {
        "kind": "solve_probability",
        "label": "solved within 2 submissions | attempted rated problem",
        "features": FEATURES,
        "tags": tags,
        "global_solve_rate": stats.global_solve_rate,
        "global_first_try_rate": stats.global_first_try_rate,
        "problems": {
            "problem_id": stats.problem_ids,
            "problem_rating": [
                None if not np.isfinite(r) else float(r) for r in stats.ratings
            ],
            "problem_tags": stats.tag_lists,
            "attempts": stats.attempts.tolist(),
            "solves": stats.solves.tolist(),
            "first_try_solves": stats.first_try_solves.tolist(),
        },
        "metrics": metrics or {},
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2))


def load_solve_bundle(bundle_dir):
    import json
    import pickle
    from pathlib import Path

    bundle = Path(bundle_dir)
    metadata = json.loads((bundle / "metadata.json").read_text())
    if metadata.get("kind") != "solve_probability":
        raise ValueError(f"{bundle} is not a solve-probability bundle")
    with open(bundle / "model.pkl", "rb") as f:
        model = pickle.load(f)  # own trained bundle only; see save_solve_bundle
    probs = metadata["problems"]
    stats = ProblemStats(
        problem_ids=probs["problem_id"],
        ratings=np.array(
            [np.nan if r is None else r for r in probs["problem_rating"]], dtype=float
        ),
        tag_lists=[list(t or []) for t in probs["problem_tags"]],
        n_tags=len(metadata["tags"]),
        attempts=np.array(probs["attempts"], dtype=float),
        solves=np.array(probs["solves"], dtype=float),
        first_try_solves=np.array(probs["first_try_solves"], dtype=float),
        global_solve_rate=metadata["global_solve_rate"],
        global_first_try_rate=metadata["global_first_try_rate"],
    )
    return model, stats, metadata
