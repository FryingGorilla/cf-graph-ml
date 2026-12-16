"""Fix negative experience_years in collected interactions.

Negative values happen when a decisive submission predates the recorded
registration time.  For those rows, experience is recomputed from the
user's earliest decisive submission instead.

Usage: python tools/fix_neg_years.py [--data-dir data]
Writes <data-dir>/interactions/fixed.parquet.
"""

import argparse
from pathlib import Path

import polars as pl

SECS_PER_YEAR = 365.25 * 24 * 3600


def fix_negative_years(users: pl.DataFrame, interactions: pl.DataFrame) -> pl.DataFrame:
    # fetch_data.py historically wrote user_idx; the published dataset and
    # everything downstream use user_index.  Accept both.
    if "user_index" not in users.columns and "user_idx" in users.columns:
        users = users.rename({"user_idx": "user_index"})
    for col in ["user_index", "registration_time_seconds"]:
        if col not in users.columns:
            raise ValueError(f"users is missing column {col!r}; has {users.columns}")
    for col in ["user_index", "experience_years"]:
        if col not in interactions.columns:
            raise ValueError(f"interactions is missing column {col!r}; has {interactions.columns}")

    joined = interactions.join(
        users.select(["user_index", "registration_time_seconds"]),
        on="user_index",
        how="left",
    )
    missing = joined["registration_time_seconds"].null_count()
    if missing:
        raise ValueError(f"{missing} interactions reference users missing from users.csv")

    return (
        joined.with_columns(
            (pl.col("experience_years") * SECS_PER_YEAR + pl.col("registration_time_seconds"))
            .alias("decisive_ts")
        )
        .with_columns(pl.col("decisive_ts").min().over("user_index").alias("first_submission_ts"))
        .with_columns(
            pl.when(pl.col("experience_years") < 0)
            .then(
                ((pl.col("decisive_ts") - pl.col("first_submission_ts")) / SECS_PER_YEAR)
                .clip(lower_bound=24 * 3600 / SECS_PER_YEAR)
            )
            .otherwise(pl.col("experience_years"))
            .alias("experience_years")
        )
        .drop(["registration_time_seconds", "decisive_ts", "first_submission_ts"])
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data")
    args = ap.parse_args()
    data_dir = Path(args.data_dir)
    users = pl.read_csv(data_dir / "users.csv")
    interactions = pl.read_parquet(str(data_dir / "interactions" / "part_*.parquet"))
    before = (interactions["experience_years"] < 0).sum()
    fixed = fix_negative_years(users, interactions)
    after = (fixed["experience_years"] < 0).sum()
    out = data_dir / "interactions" / "fixed.parquet"
    fixed.write_parquet(out)
    print(f"{interactions.height:,} interactions; negative experience_years {before} -> {after}; wrote {out}")


if __name__ == "__main__":
    main()
