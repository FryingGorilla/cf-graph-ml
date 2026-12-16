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
