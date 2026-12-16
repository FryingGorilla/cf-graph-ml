# cf-graph-ml

ML models and tools for analysing Codeforces competitive-programming data:
a problem recommender (`cf_recommender`) and an Item Response Theory model
for difficulty-targeted recommendations.

Dataset: [najrum/cf-interactions](https://huggingface.co/datasets/najrum/cf-interactions)
on Hugging Face.

## Recommender

The recommender encodes a user's interaction history (attention pooling over
problem embeddings built from rating, popularity and tags, plus per-edge
features) and scores unseen problems with an MLP. Training, evaluation and
inference all use the same scorer and the same candidate representation;
evaluation is on held-out users with a temporal split. See
[RESULTS.md](RESULTS.md) for held-out metrics vs popularity/random baselines.

```bash
pip install -r requirements.txt   # CPU-only? install the CPU torch wheel first:
                                  # pip install torch --index-url https://download.pytorch.org/whl/cpu

# Download data (~200 MB), train, evaluate, save a bundle to models/gnn-v2/
python -m cf_recommender.train --data-dir data --download \
    --max-train-users 20000 --epochs 5 --eval-users 1000 \
    --out-dir models/gnn-v2

# Recommend unseen problems for a Codeforces handle
python -m cf_recommender.recommend --bundle models/gnn-v2 --handle tourist --k 10

# Tests
python -m pytest tests -q
```

`notebooks/gnn_recommender.ipynb` runs the same pipeline interactively.

## Challenging-but-doable recommendations (solve probability)

The headline recommender targets a calibrated
**p(solve within 2 submissions) ≈ 0.70** (configurable with
`--target-prob`).  "Within 2 submissions" matters: the dataset's
eventual-solve label has a ~93% base rate, so p(eventual)=0.70 would
select problems 1200+ points above the user's rating.  At
p(within 2)=0.70, recommendations land at a median of 99 points below the
user's rating, with mean predicted p(first try) ≈ 0.48 and
p(eventually solve) ≈ 0.91 on held-out users.  See RESULTS.md for the
label comparison, calibration proof, graded-signal ablation, GNN
hybrid test and IRT correlation validation.

```bash
# Train + calibrate + evaluate on held-out test users, save bundle
python -m cf_recommender.train_solve --data-dir data --download     --out-dir models/solve-prob

# Recommend unseen problems at p(solve within 2 submissions) ~= 0.70
python -m cf_recommender.target_recommend --bundle models/solve-prob     --handle tourist --target-prob 0.70 --k 10
# ...or an easier/harder stretch:
python -m cf_recommender.target_recommend --bundle models/solve-prob     --handle tourist --target-prob 0.80 --k 10
```

Outcomes are treated as a graded signal (first-try solve = big
positive, few-tries solve = positive and close to first-try,
attempted-and-gave-up = big negative, unattempted = only a slight
negative in ranking/negative sampling -- never as a calibration
label).  See `cf_recommender/graded.py`.

> Note: `models/gnn/model.pt` is the old notebook checkpoint. It was trained
> with scrambled tag features and selected by an evaluation that scored with
> a different function than training, so it is not usable with the current
> code — retrain with the command above.

## IRT model

`notebooks/train_irt.ipynb` trains the IRT model (note: on the old, lost
dataset schema — see the note in the notebook) and
`notebooks/predict_irt.ipynb` recommends unseen problems whose predicted
solve probability is closest to a target, using the saved
`models/irt/` model and maps. Shared, unit-tested logic lives in
`cf_recommender/irt.py`.

## Data pipeline tools

```bash
python tools/fetch_data.py        # scrape Codeforces -> data/ (resumable, stable indices)
python tools/fix_neg_years.py     # fix negative experience_years -> data/interactions/fixed.parquet
python tools/upload_to_hf.py --dry-run   # build user-disjoint train/test splits, no upload
python tools/upload_to_hf.py             # upload to Hugging Face (needs HF_TOKEN)
```

`fetch_data.py` keeps resume state in `data/.state.json` (done handles,
problem/tag maps, next partition). User/problem/tag indices are stable
across resumes; a legacy data directory without `.state.json` is refused
rather than silently remapped.

## Docker

```bash
./run.sh                  # CPU
BACKEND=cuda ./run.sh     # NVIDIA GPU
BACKEND=rocm ./run.sh     # AMD ROCm
```

Jupyter is published on `127.0.0.1:8888` only. Set `JUPYTER_TOKEN` in the
environment if you want token auth (required before exposing it further).
