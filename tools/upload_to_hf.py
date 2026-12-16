"""Split interactions by user and upload the dataset to Hugging Face.

Usage: python tools/upload_to_hf.py [--data-dir data] [--repo-id najrum/cf-interactions] [--dry-run]
"""

import argparse
import os
from pathlib import Path

import polars as pl
from dotenv import load_dotenv


def prepare_splits(df: pl.DataFrame, seed: int = 42, train_fraction: float = 0.9):
    """Add has_rating and split users (not rows) into train/test.

    The interactions schema has final_rating, not rating; the original
    script read df['rating'] and used polars item assignment, both of
    which raise.
    """
    for col in ["user_index", "final_rating"]:
        if col not in df.columns:
            raise ValueError(f"interactions is missing column {col!r}; has {df.columns}")
    df = df.with_columns(pl.col("final_rating").is_not_null().alias("has_rating"))
    users = df.select("user_index").unique().sort("user_index")
    train_users = users.sample(fraction=train_fraction, seed=seed)
    train_ids = train_users["user_index"].implode()
    train = df.filter(pl.col("user_index").is_in(train_ids))
    test = df.filter(~pl.col("user_index").is_in(train_ids))
    overlap = set(train["user_index"].unique().to_list()) & set(test["user_index"].unique().to_list())
    if overlap:
        raise AssertionError(f"train/test user overlap: {len(overlap)} users")
    return train, test


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--repo-id", default="najrum/cf-interactions")
    ap.add_argument("--dry-run", action="store_true", help="prepare splits locally, upload nothing")
    args = ap.parse_args()
    load_dotenv()
    data_dir = Path(args.data_dir)

    df = pl.read_parquet(data_dir / "interactions" / "fixed.parquet")
    train, test = prepare_splits(df)
    train.write_parquet(data_dir / "interactions" / "train.parquet")
    test.write_parquet(data_dir / "interactions" / "test.parquet")
    print(f"train {train.height:,} rows / {train['user_index'].n_unique():,} users; "
          f"test {test.height:,} rows / {test['user_index'].n_unique():,} users")

    # Normalise users.csv to the user_index column everything downstream uses.
    users = pl.read_csv(data_dir / "users.csv")
    if "user_index" not in users.columns and "user_idx" in users.columns:
        users = users.rename({"user_idx": "user_index"})
        users.write_csv(data_dir / "users.csv")
        print("renamed users.csv user_idx -> user_index")

    if args.dry_run:
        print("dry run: nothing uploaded")
        return
    token = os.getenv("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN not found (set it in the environment or .env)")
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=args.repo_id, repo_type="dataset", exist_ok=True)
    files = {
        data_dir / "users.csv": "users.csv",
        data_dir / "tags.json": "tags.json",
        data_dir / "problems.parquet": "problems.parquet",
        data_dir / "interactions" / "train.parquet": "interactions/train.parquet",
        data_dir / "interactions" / "test.parquet": "interactions/test.parquet",
        data_dir / "interactions" / "fixed.parquet": "interactions/full.parquet",
    }
    for local_path, repo_path in files.items():
        if not local_path.exists():
            print(f"skipping {repo_path}: {local_path} not found")
            continue
        print(f"uploading {repo_path}...")
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=repo_path,
            repo_id=args.repo_id,
            repo_type="dataset",
            commit_message=f"Update {repo_path}",
        )
    print(f"upload complete: https://huggingface.co/datasets/{args.repo_id}")


if __name__ == "__main__":
    main()
