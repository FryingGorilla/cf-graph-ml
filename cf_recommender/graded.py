"""Graded outcome signal (Karl's specification).

Ordering, strongest to weakest:

* solved on first try            -> big positive
* solved after a couple of tries -> positive, *close* to first-try
* solved after many tries        -> weaker positive
* not attempted                  -> only a slight negative
* attempted and gave up          -> big negative

The two solved grades are deliberately close (1.0 vs 0.85): the big
gaps in the scale are solved-vs-gave-up and attempted-vs-unattempted,
not first-try-vs-few-tries.

Where each part is used:

* Context encoding: a user's history is summarised with these graded
  values (overall and per tag), so a first-try solve counts a little
  more than a few-tries solve and an unsolved attempt counts strongly
  against that tag/ability estimate.
* Solve-probability training: ordinal cumulative heads P(first try),
  P(within 2 tries), P(eventually) sharing the same features.
  Graded sample weights (below) were ablated on validation and hurt
  AUC/Brier/band calibration, so they are not used in the final
  solve model -- see RESULTS.md.
* Ranking (BPR) training: attempted-unsolved problems are hard
  negatives with full weight; unattempted problems are weak negatives
  with ``UNATTEMPTED_NEGATIVE_WEIGHT``; positives are weighted by
  tries with first-try only slightly above few-tries.

Guardrail: unattempted problems are *never* used as negative labels
for calibrating p(solve).  Most unattempted problems are simply
unseen, so treating them as failures would destroy the probability
meaning.  The slight-negative treatment belongs in ranking /
negative-sampling weights only; calibration stays on attempted
outcomes.
"""

from __future__ import annotations

import numpy as np

GRADED_OUTCOME_VALUES = {
    "solved_first_try": 1.0,
    "solved_few_tries": 0.85,  # 2-3 tries; close to first-try by design
    "solved_many_tries": 0.6,  # 4+ tries
    "unattempted": -0.1,  # slight negative, ranking only
    "attempted_unsolved": -1.0,  # big negative
}

# Sample weights for the binary p(solve within 2 tries) training.
# Solved-in->=3-tries rows carry label 0 for that threshold but are
# graded positives, so they are down-weighted rather than treated as
# equivalent to giving up.  First-try is only slightly above
# second-try, per the "the 2 solved ones should be close" spec.
GRADED_SAMPLE_WEIGHTS = {
    "attempted_unsolved": 1.5,
    "solved_first_try": 1.1,
    "solved_second_try": 1.0,
    "solved_many_tries": 0.4,  # label 0 for within-2, but a positive outcome
}

UNATTEMPTED_NEGATIVE_WEIGHT = 0.1
ATTEMPTED_UNSOLVED_NEGATIVE_WEIGHT = 1.0
POSITIVE_WEIGHTS = {
    "solved_first_try": 1.0,
    "solved_few_tries": 0.9,  # close to first-try
    "solved_many_tries": 0.7,
}


def graded_outcome_values(solved: np.ndarray, tries: np.ndarray) -> np.ndarray:
    solved = np.asarray(solved, dtype=bool)
    tries = np.asarray(tries, dtype=np.float64)
    values = np.full(len(solved), GRADED_OUTCOME_VALUES["attempted_unsolved"])
    values[solved & (tries >= 4)] = GRADED_OUTCOME_VALUES["solved_many_tries"]
    values[solved & (tries >= 2) & (tries <= 3)] = GRADED_OUTCOME_VALUES[
        "solved_few_tries"
    ]
    values[solved & (tries == 1)] = GRADED_OUTCOME_VALUES["solved_first_try"]
    return values


def graded_sample_weights(solved: np.ndarray, tries: np.ndarray) -> np.ndarray:
    solved = np.asarray(solved, dtype=bool)
    tries = np.asarray(tries, dtype=np.float64)
    weights = np.full(len(solved), GRADED_SAMPLE_WEIGHTS["attempted_unsolved"])
    weights[solved & (tries >= 3)] = GRADED_SAMPLE_WEIGHTS["solved_many_tries"]
    weights[solved & (tries == 2)] = GRADED_SAMPLE_WEIGHTS["solved_second_try"]
    weights[solved & (tries == 1)] = GRADED_SAMPLE_WEIGHTS["solved_first_try"]
    return weights


def positive_weight(solved: bool, tries: float) -> float:
    if not solved:
        return 0.0
    if tries == 1:
        return POSITIVE_WEIGHTS["solved_first_try"]
    if tries <= 3:
        return POSITIVE_WEIGHTS["solved_few_tries"]
    return POSITIVE_WEIGHTS["solved_many_tries"]
