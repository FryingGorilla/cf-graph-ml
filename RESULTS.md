# Recommender results

Held-out evaluation of the fixed recommender (`cf_recommender`) on the real
[najrum/cf-interactions](https://huggingface.co/datasets/najrum/cf-interactions)
dataset.

## Setup

- Train split: 11,983,445 interactions / 47,151 users. Test split:
  1,289,383 interactions / 5,240 users, **user-disjoint** from train
  (asserted in `load_dataset`).
- Training used a subset for CPU practicality: 20,000 train users
  (≥20 interactions each), 5 epochs, batch 256, context 64 most recent
  interactions, 4 sampled positives per user per epoch, 20 negatives per
  positive, seed 42, CPU (torch 2.8.0+cpu). Wall time ≈ 15 minutes.
- Positives are solved, rated problems from each user's latest 20% of
  interactions; the context contains only earlier interactions and never
  the positive itself (no target-edge leakage). Negatives are unseen
  rated problems (popularity/uniform mix).
- Evaluation: 989 held-out test users (≥20 interactions, seed 42). For each,
  context = earliest 80% of interactions, targets = solved rated problems
  in the latest 20%. All context problems are masked. Candidates are the
  12,732 rated problems (unrated/gym problems are excluded — they have no
  rating/tags to rank by). Ranking uses exactly the same scorer and
  candidate representation as training and inference.
- Baselines (popularity from train counts only, and random) are scored on
  the identical split, candidate pool and masking.

## Metrics

| model      | NDCG@10 | Recall@10 | Hit@10 | NDCG@50 | Recall@50 | Hit@50 |
|------------|--------:|----------:|-------:|--------:|----------:|-------:|
| recommender | 0.1137 |    0.0453 | 0.5177 |  0.1376 |    0.1582 | 0.8251 |
| popularity  | 0.0664 |    0.0248 | 0.2447 |  0.1003 |    0.1197 | 0.6613 |
| random      | 0.0039 |    0.0011 | 0.0394 |  0.0048 |    0.0038 | 0.1618 |

The model beats the popularity baseline on every metric (NDCG@50
0.1376 vs 0.1003, Hit@10 0.52 vs 0.24) and random by ~30×. Popularity is a
strong baseline here because held-out targets are mostly popular, easy
problems.

## Example recommendations

Median-activity held-out user `lkm0018` (120 context interactions of 150
total). Top-10 are all unseen in context; one (`698.A`) was actually solved
in the held-out window:

| problem | rating | tags |
|---------|-------:|------|
| [862.B](https://codeforces.com/contest/862/problem/B) | 1300 | dfs and similar, graphs, trees |
| [1143.C](https://codeforces.com/contest/1143/problem/C) | 1400 | dfs and similar, trees |
| [1195.C](https://codeforces.com/contest/1195/problem/C) | 1400 | dp |
| [2172.M](https://codeforces.com/contest/2172/problem/M) | 1300 | graphs, shortest paths |
| [698.A](https://codeforces.com/contest/698/problem/A) | 1400 | dp — **held-out hit** |
| [1842.C](https://codeforces.com/contest/1842/problem/C) | 1500 | dp |
| [1741.E](https://codeforces.com/contest/1741/problem/E) | 1600 | dp |
| [1881.E](https://codeforces.com/contest/1881/problem/E) | 1500 | dp |
| [1037.D](https://codeforces.com/contest/1037/problem/D) | 1700 | dfs and similar, graphs, shortest paths, trees |
| [1676.G](https://codeforces.com/contest/1676/problem/G) | 1300 | dfs and similar, dp, graphs, trees |

Live inference was also checked against the Codeforces API: for handle
`tourist` the trained bundle recommends unseen 2200–2800-rated problems
(e.g. 1856.E2, 2048.F, 1442.D), which is the right difficulty band.

## Reproduce

```bash
pip install -r requirements.txt
python -m cf_recommender.train --data-dir data --download \
    --max-train-users 20000 --epochs 5 --eval-users 1000 \
    --out-dir models/gnn-v2
python -m cf_recommender.recommend --bundle models/gnn-v2 --handle tourist --k 10
python -m pytest tests -q   # 16 passed
```

## Limitations

- Trained on 20k of 47k eligible train users for 5 epochs on CPU; more
  users/epochs (or a GPU) should improve metrics.
- Candidates/targets are rated problems only (12,732 of 35,839 problems);
  unrated and gym problems are never recommended.
- The temporal split uses `experience_years` as the time proxy, as stored
  in the dataset.
- The trained bundle (`models/gnn-v2/`) is gitignored and not committed;
  regenerate it with the command above. The old `models/gnn/model.pt`
  checkpoint is incompatible with the fixed code (it was trained with
  scrambled tag features and selected by a mismatched evaluation).

---

# Challenging-but-doable recommendations: p(solve within 2 submissions) ≈ 0.70

Goal (Karl): recommend good unseen problems that are challenging but
doable, around a configurable target solve probability (default 70%).
70% was a placeholder, so the label was chosen from the data.

## Choosing the label

In `najrum/cf-interactions`, `solved` means *eventually* solved (any
number of submissions, no time limit). Base rates on attempted rated
problems (train split) and empirical rates by
`gap = user final_rating − problem rating`:

| label | base rate | rate at gap 0 | rate at gap −200 | rate at gap −800 |
|---|---:|---:|---:|---:|
| first submission | 0.569 | 0.566 | 0.486 | 0.382 |
| **within 2 submissions** | **0.738** | **0.748** | **0.672** | **0.539** |
| within 3 submissions | 0.818 | 0.836 | 0.770 | 0.609 |
| eventually | 0.929 | 0.947 | 0.919 | 0.806 |

p(eventual)=0.70 would select problems ~1200+ points above the user's
rating — not training, just frustration. **Headline label:
p(solve within 2 submissions | attempted), default target 0.70.**
That lands near the user's level (median recommended rating = ability
−99 on held-out users, see below), with mean predicted
p(first try)=0.48 and p(eventually)=0.91: you will probably get it,
probably not immediately. `--target-prob` moves the target
(0.60 = harder stretch, 0.80 = easier). The existing dataset already
has tries, 13M interactions and a user-disjoint test split, so no new
data was gathered; fresher problems would not materially change
calibration and new problems lack rating/attempt statistics.

## Protocol (leak-free)

- Dataset train users split seed 42 into fit (41,151 users) and
  calibration (6,000 users), disjoint. Dataset test split (5,240
  users, user-disjoint) untouched by fitting, calibration and model
  selection; all headline numbers below are on test.
- Per user: context = earliest 80% of interactions, strictly before
  every target in `experience_years`; targets = attempted rated
  problems in the latest 20%, max 50/user evenly spaced.
  Fit examples 992,518, calibration 144,353, test 126,347.
  Within-2 base rates 0.749 / 0.750 / 0.748.
- Problem statistics computed from fit users only (leave-one-out on
  fit rows). Platt calibration fitted on calibration users only.
- Model: logit-average blend of logistic regression (33 context /
  problem / tag / graded features) and monotonic
  HistGradientBoosting; ordinal auxiliary heads for p(first try) and
  p(eventually), also Platt-calibrated on calibration users.
- Selection: unseen rated problems, hard-excluding `*special`,
  `*broken`, interactive and <20-attempt problems; narrowest
  probability band around the target containing ≥k candidates, then
  popularity-forward quality + greedy tag-diversity ranking.

## Calibration on held-out test users

n=126,347 attempted rated problems, base rate 0.748.

| model | AUC | Brier | log loss | ECE | band 0.65–0.75: n | mean pred | empirical |
|---|---:|---:|---:|---:|---:|---:|---:|
| **solve-prob blend** | **0.781** | **0.152** | **0.466** | **0.007** | 17,514 | 0.703 | **0.693** |
| logistic rating+popularity only | 0.739 | 0.163 | 0.495 | 0.011 | 20,257 | 0.704 | 0.691 |
| logistic rating gap | 0.702 | 0.171 | 0.518 | 0.021 | 30,019 | 0.706 | 0.676 |
| Elo rating gap | 0.672 | 0.177 | 0.533 | 0.025 | 37,922 | 0.709 | 0.672 |

All baselines Platt-calibrated on the same calibration split.
**Headline: predicted p∈[0.65,0.75] → empirical solve-within-2 rate
0.693, n=17,514, Wilson 95% CI [0.686, 0.700]** — within 0.7pp of the
0.70 target. Other bands: target 0.60 → empirical 0.591 (n=12,322,
CI [0.582,0.599]); target 0.80 → 0.796 (n=26,249, CI [0.791,0.801]).

Calibration table (test): predicted 0.368→actual 0.377 (n=15,958);
0.552→0.546 (10,652); 0.653→0.638 (14,568); 0.753→0.743 (21,439);
0.826→0.823 (14,358); 0.876→0.878 (17,067); 0.926→0.932 (19,729);
0.966→0.972 (12,576). Slight over-prediction in the 0.6–0.8 range
(~1pp), well inside the ±5pp criterion.

Ordinal auxiliary heads (test): p(first try) AUC 0.755, Brier 0.197,
ECE 0.005; p(eventually) AUC 0.799, Brier 0.068, ECE 0.005.

## Recommendation targeting (1,000 held-out test users, top-10)

| target | mean pred p | % within ±0.05 | full-k coverage in ±0.05 | median rating−ability | mean p(first) | mean p(eventual) | unique tags/list |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.60 | 0.605 | 100% | 100% | −18 | 0.39 | 0.87 | 15.1 |
| **0.70** | **0.705** | **99.9%** | **99.9%** | **−99** | **0.48** | **0.91** | **14.5** |
| 0.80 | 0.804 | 99.5% | 99.4% | −187 | 0.59 | 0.94 | 13.4 |

Seen violations: 0. Median popularity percentile within rating ≈0.96
(popularity-forward quality; see GNN section for the tradeoff).
Naive baseline (unseen problems rated closest to ability+100): mean
model-estimated p=0.685 but only 21% within ±0.05 of 0.70, vs 99.9%
for the model — a fixed rating offset cannot target a probability
because tag affinity and problem-specific rates move p a lot.

Example, median-ability test user `rajdeep2007` (ability 1103,
48 context problems), target 0.70: ratings 800–1300, p_within_2
0.65–0.75, tags spanning math/greedy/dp/graphs/binary search/etc.
(e.g. [2051.D](https://codeforces.com/contest/2051/problem/D) 1200
p=0.73, [2121.D](https://codeforces.com/contest/2121/problem/D) 1300
p=0.72, [2149.C](https://codeforces.com/contest/2149/problem/C) 900
p=0.75).

Live CLI (public Codeforces API history, final bundle):
`tourist` (rating 3408) at target 0.70 got unseen 2700–3500 problems
with p_within_2 0.66–0.75 (e.g. 2183.I1/H 3500 p≈0.66, 843.D 3400
p=0.75); at target 0.60 the pool cannot go that low for him (closest
p≈0.63) and the printed probabilities say so. `rajdeep2007`
(rating 1011) at 0.70 got 800–1500 problems, p 0.66–0.75.
Empty/short history (<10 usable) falls back to current rating (or
1200) with population context features, and the CLI says so.

## Graded signal

Karl's ordering, explicit in `cf_recommender/graded.py`: first-try
solve +1.0, few-tries (2–3) solve +0.85 (close to first-try, per
Karl), many-tries solve +0.6, unattempted −0.1 (slight negative),
attempted-and-gave-up −1.0 (big negative). Unattempted problems are
**never** calibration labels — most are simply unseen; the slight
negative belongs in ranking/negative-sampling weights only.
Calibration stays on attempted outcomes.

Ablation (cross-calibration within calibration users):

| variant | AUC | Brier | ECE | band empirical |
|---|---:|---:|---:|---:|
| no graded features | 0.7798 | 0.1515 | 0.0059 | 0.697 |
| **+ graded context/tag features** | **0.7802** | **0.1514** | **0.0059** | **0.697** |
| + strong graded sample weights | 0.7763 | 0.1524 | 0.0094 | 0.690 |
| + mild graded sample weights | 0.7791 | 0.1515 | 0.0051 | 0.696 |

Graded features help slightly and are kept; graded sample weights
hurt and are not used in the final solve model. For GNN BPR training,
graded weights (hard attempted-unsolved negatives at weight 1.0,
unattempted at 0.1, positives weighted by tries) are implemented
opt-in (`--graded-weights`) but **hurt** validation ranking at
reduced scale (8,000 users, 2 epochs, 496 calibration users:
NDCG@50 0.123 ungraded vs 0.110 graded, 0.119 with unattempted
weight tuned to 0.5), so they are off by default.

## Could the GNN be useful for anything?

Tested at reduced scale (8,000 fit users, 2 epochs; PR #1 used
20,000/5), 496 calibration users, in-band (p∈[0.65,0.75]) top-10,
held-out attempted/solved-within-2 hit@10:

| within-band ranking | attempted hit@10 | solved hit@10 | mean pred p | unique tags |
|---|---:|---:|---:|---:|
| diversity-first quality | 0.218 | 0.159 | 0.702 | 17.3 |
| popularity-forward quality (shipped) | 0.327 | 0.270 | 0.704 | 14.5 |
| popularity only | 0.361 | 0.290 | 0.707 | 10.0 |
| GNN score only | 0.365 | 0.288 | 0.708 | 10.7 |
| popularity + 0.5·GNN | 0.393 | 0.325 | 0.707 | 10.0 |

As a solve-probability feature, GNN score adds nothing (validation
AUC 0.7779 → 0.7779, Brier 0.1518 → 0.1517). Answer: the GNN is a
preference/engagement ranker, not a difficulty model. Within the
calibrated band it beats quality ranking and, combined with
popularity, is the best engagement proxy — but popularity alone
captures most of that gain, tag diversity drops from 14.5 to 10.0,
and it needs a second trained model at serving time. Not integrated;
the shipped popularity-forward quality is the measured compromise.
Calibration of the selected set is unaffected by within-band ranking
(mean pred p 0.70–0.71 for every method).

## IRT correlation validation

User side (test users; filter: ≥50 context interactions, ≥10 rated
context rows, last-10 context rating SD ≤150, ≥5 rated target rows;
reference = median `final_rating` in the target window, a future
snapshot never used as a feature; theta from context within-2
outcomes only, flat 1200 prior, not anchored to user rating):

- theta vs CF rating, n=3,114 reliably rated users: **Pearson 0.605,
  Spearman 0.567**, linear map slope 0.655 intercept 182,
  MAE after mapping 241, RMSE 319.
- By reference band (mean theta vs mean reference): <1200: 1487 vs
  951 (n=1,473, MAE 247); 1200–1600: 1685 vs 1370 (n=1,067, MAE 158);
  1600–2000: 1937 vs 1745 (n=405, MAE 303); 2000+: 2355 vs 2282
  (n=169, MAE 558). Theta is compressed and offset — it measures
  practice solve-within-2 propensity against self-selected problems,
  not contest rating. For comparison, last context rating vs future
  reference: Pearson 0.974, MAE 62 (rating persistence, not model
  discovery). This is why ability (last rating) anchors the model
  and theta is only one feature.

Problem side: official rating is a model input, so a
difficulty-vs-rating correlation would be tautological. Instead the
per-problem residual adjustment (fit solve rate minus rating-bucket
rate) was validated against held-out residuals: rated problems with
≥100 fit attempts and ≥50 held-out attempts, n=4,740: **Pearson
0.951, Spearman 0.946**, slope 1.06, MAE after mapping 0.030. The
model's beyond-rating difficulty signal is real and stable.

## Reproduce

```bash
python -m cf_recommender.train_solve --data-dir data --download \
    --out-dir models/solve-prob --rec-eval-users 1000
python -m cf_recommender.target_recommend --bundle models/solve-prob \
    --handle tourist --target-prob 0.70 --k 10
python -m pytest tests -q   # 26 passed
```

Training+eval wall time ≈10 minutes CPU. The bundle is a pickle of
our own trained model plus metadata; only load bundles you trained.

## Limitations

- **Selection bias:** labels are solve-within-2 *conditional on
  attempting*. Held-out calibration is a proxy for recommended unseen
  problems, not a real-world guarantee; users attempt problems they
  expect to solve, and recommended problems may be attempted with
  different effort.
- Dataset snapshot: problem pool and statistics are as of the
  dataset; very new problems are absent and ratings/attempt counts
  drift. Rated problems only (12,732).
- `experience_years` is the timing proxy for context/target order;
  `tries` counts submissions, not time or sessions.
- Popularity-forward selection (median popularity percentile 0.96)
  trades some novelty/diversity for engagement; tag diversity is
  still 14.5 unique tags per top-10.
- Elite users may have no unseen rated problem as hard as a low
  target (tourist at 0.60: closest p≈0.63); very weak users similarly
  at high targets. Printed probabilities disclose this.
- Theta correlates only 0.61 with CF rating (see above); do not use
  it as a rating estimate.
