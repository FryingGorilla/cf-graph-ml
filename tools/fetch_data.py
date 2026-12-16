"""
Codeforces interaction data collection pipeline.

Collects user submissions + rating histories, derives per-(user, problem)
interaction features, and writes partitioned Parquet files for downstream ML.

Outputs (all under DATA_DIR):
  users.csv                         – handle, user_index, registration_time_seconds
  interactions/part_NNN.parquet     – edge list with features
  tags.json                         – {tag_name: tag_index}
  problems.parquet                  – problem metadata
  .state.json                       – resume state (done handles, problem/tag
                                      maps, next partition index)

Stop at any time with Ctrl-C: in-flight edges are flushed, state is saved,
and the next run resumes from where it left off.  User/problem/tag indices
are stable across resumes: existing users.csv indices are reused (new
handles are appended), and the problem/tag maps are persisted in
.state.json.  (The original version shuffled and re-indexed users on every
run and kept the maps only in memory, so resuming silently remapped every
index and overwrote partitions.)
"""

import os
import json
import time
import signal
import random
import logging
import threading
from pathlib import Path
from queue import Queue, Empty
from typing import Optional

import polars as pl
from dotenv import load_dotenv

from cf_api import CodeForcesAPI

# ── configuration ─────────────────────────────────────────────────────────────
load_dotenv()

DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
PROXY_FILE = Path("proxylist.txt")
RATE_LIMIT = 2  # seconds between CF API calls per thread
RETRY = 5
TIMEOUT = 15
FLUSH_EVERY = 5_000_000  # edges per parquet partition
NUM_THREADS = 20
STATE_FILE = DATA_DIR / ".state.json"
LEGACY_PROGRESS_FILE = DATA_DIR / ".progress.json"
PROXY_FAIL_LIMIT = 5  # consecutive failures before killing the thread

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("pipeline")

# ── shutdown flag ─────────────────────────────────────────────────────────────

_stop = threading.Event()  # set → workers finish current user then exit


def _handle_sigint(sig, frame):
    if _stop.is_set():
        logger.warning("Second Ctrl-C — forcing exit")
        raise SystemExit(1)
    logger.warning(
        "Ctrl-C received — finishing in-flight users, then stopping …  (Ctrl-C again to force)"
    )
    _stop.set()


signal.signal(signal.SIGINT, _handle_sigint)

# ── shared mutable state ──────────────────────────────────────────────────────

problem_lock = threading.Lock()
tag_lock = threading.Lock()
flush_lock = threading.Lock()
part_idx_lock = threading.Lock()
progress_lock = threading.Lock()
done_lock = threading.Lock()

problem_map: dict[str, dict] = {}  # problem_id → {idx, rating, tags(indices)}
tag_map: dict[str, int] = {}  # tag_name → tag_index
done_handles: set[str] = set()  # handles already saved to disk
part_idx = 1

users_done = 0
users_total = 0
pipeline_start_time = 0.0

# ── helpers ───────────────────────────────────────────────────────────────────


def fmt_duration(seconds: float) -> str:
    seconds = max(0.0, seconds)
    if seconds < 60:
        return f"{seconds:.0f}s"
    m, s = divmod(int(seconds), 60)
    if m < 60:
        return f"{m}m{s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m{s:02d}s"


def progress_str(done: int, total: int, elapsed: float) -> str:
    pct = 100.0 * done / total if total else 0.0
    if done > 0 and elapsed > 0:
        rate = done / elapsed
        remaining = (total - done) / rate
        eta = f"ETA {fmt_duration(remaining)} @ {rate:.1f} users/s"
    else:
        eta = "ETA unknown"
    return f"{done:,}/{total:,} ({pct:.1f}%) — {eta}"


def load_proxies() -> list[Optional[dict]]:
    if not PROXY_FILE.exists():
        logger.warning("proxylist.txt not found — running without proxies")
        return [None]
    lines = [l.strip() for l in PROXY_FILE.read_text().splitlines() if l.strip()]
    if not lines:
        return [None]
    proxies = [{"http": l, "https": l} for l in lines]
    logger.info(f"Loaded {len(proxies)} proxies")
    return proxies


def load_state(interactions_dir: Path) -> None:
    """Restore done handles + problem/tag maps + partition index.

    Refuses to resume from a legacy .progress.json alone: without the
    maps, indices cannot be reconstructed and resuming would corrupt
    the dataset.  Start from a fresh DATA_DIR in that case.
    """
    global done_handles, problem_map, tag_map, part_idx
    if STATE_FILE.exists():
        data = json.loads(STATE_FILE.read_text())
        done_handles = set(data.get("done_handles", []))
        problem_map = data.get("problem_map", {})
        tag_map = data.get("tag_map", {})
        part_idx = int(data.get("part_idx", 1))
        logger.info(
            f"Resuming — {len(done_handles):,} users done, "
            f"{len(problem_map):,} problems, {len(tag_map)} tags, next partition {part_idx}"
        )
    elif LEGACY_PROGRESS_FILE.exists() or any(interactions_dir.glob("part_*.parquet")):
        raise SystemExit(
            "Found existing partitions/progress but no .state.json: indices "
            "from the previous run cannot be reconstructed, and resuming "
            "would remap user/problem/tag indices. Move the old data aside "
            "and start from a fresh DATA_DIR."
        )
    # Never overwrite an existing partition, whatever the state says.
    existing = sorted(interactions_dir.glob("part_*.parquet"))
    if existing:
        highest = max(int(f.stem.split("_")[1]) for f in existing)
        part_idx = max(part_idx, highest + 1)


def save_state() -> None:
    """Persist resume state atomically. Caller must hold flush_lock or be
    the only writer, so maps/part_idx are consistent with flushed edges."""
    with done_lock:
        done_snapshot = sorted(done_handles)
    with problem_lock:
        problems_snapshot = dict(problem_map)
    with tag_lock:
        tags_snapshot = dict(tag_map)
    payload = {
        "done_handles": done_snapshot,
        "problem_map": problems_snapshot,
        "tag_map": tags_snapshot,
        "part_idx": part_idx,
    }
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False))
    tmp.replace(STATE_FILE)


def get_or_add_tag(tag: str) -> int:
    with tag_lock:
        if tag not in tag_map:
            tag_map[tag] = len(tag_map)
        return tag_map[tag]


def get_or_add_problem(p: dict) -> str:
    contest_id = p.get("contestId", "")
    index = p.get("index", "")
    problem_id = f"{contest_id}.{index}"
    with problem_lock:
        if problem_id not in problem_map:
            tag_indices = [get_or_add_tag(t) for t in p.get("tags", [])]
            problem_map[problem_id] = {
                "idx": len(problem_map),
                "rating": p.get("rating"),
                "tags": tag_indices,
            }
        else:
            entry = problem_map[problem_id]
            if entry.get("rating") is None and p.get("rating") is not None:
                entry["rating"] = p["rating"]
            if not entry.get("tags") and p.get("tags"):
                entry["tags"] = [get_or_add_tag(t) for t in p["tags"]]
    return problem_id


def nearest_rating_at(rating_history: list[dict], ts: int) -> Optional[int]:
    best_rating, best_ts = None, -1
    for entry in rating_history:
        t = entry.get("ratingUpdateTimeSeconds", 0)
        if t <= ts and t > best_ts:
            best_ts = t
            best_rating = entry.get("newRating")
    return best_rating


def flush_edges(edges: list[dict], out_dir: Path, handles: list[str] | None = None) -> None:
    """Write a partition, then mark its handles done and persist state.

    Handles are only marked done after their edges are on disk; marking
    them earlier (the original behaviour) loses a user's edges if the
    process dies before the buffer is flushed.  Caller holds flush_lock.
    """
    global part_idx
    if edges:
        t0 = time.perf_counter()
        with part_idx_lock:
            idx = part_idx
            part_idx += 1
        fname = out_dir / f"part_{idx:03d}.parquet"
        if fname.exists():
            raise RuntimeError(f"refusing to overwrite existing partition {fname}")
        pl.DataFrame(edges).write_parquet(fname)
        logger.info(
            f"[flush] {len(edges):,} edges → {fname.name} ({fmt_duration(time.perf_counter() - t0)})"
        )
        edges.clear()
    if handles:
        with done_lock:
            done_handles.update(handles)
        handles.clear()
    save_state()


# ── worker ────────────────────────────────────────────────────────────────────


def worker(
    queue: Queue,
    user_map: dict[str, dict],
    api: CodeForcesAPI,
    out_dir: Path,
    proxy_label: str,  # human-readable proxy id for log messages
) -> None:
    global users_done

    handled_verdicts = {
        "FAILED",
        "OK",
        "COMPILATION_ERROR",
        "RUNTIME_ERROR",
        "WRONG_ANSWER",
        "TIME_LIMIT_EXCEEDED",
        "MEMORY_LIMIT_EXCEEDED",
        "IDLENESS_LIMIT_EXCEEDED",
        "SECURITY_VIOLATED",
        "REJECTED",
    }

    name = threading.current_thread().name
    local_edges: list[dict] = []
    local_done_handles: list[str] = []
    local_done = 0
    log_every = 50
    consecutive_failures = 0  # resets to 0 on any successful user

    while not _stop.is_set():
        try:
            handle, user_idx = queue.get(timeout=1)
        except Empty:
            if queue.empty():
                break
            continue

        reg_ts = user_map[handle]["registration_time_seconds"]
        t_user = time.perf_counter()
        user_ok = False

        try:
            submissions: list[dict] = api.request(
                "user.status",
                {"handle": handle},
                timeout=TIMEOUT,
                retry=RETRY,
            )
            try:
                rating_history: list[dict] = api.request(
                    "user.rating",
                    {"handle": handle},
                    timeout=TIMEOUT,
                    retry=RETRY,
                )
            except Exception:
                rating_history = []

            problem_subs: dict[str, list[dict]] = {}
            for sub in submissions:
                if sub.get("verdict") not in handled_verdicts:
                    continue
                problem = sub.get("problem") or {}
                if problem.get("type") != "PROGRAMMING":
                    continue
                if not problem.get("contestId") or not problem.get("index"):
                    continue  # would mint a bogus ".X" problem id
                pid = get_or_add_problem(problem)
                problem_subs.setdefault(pid, []).append(sub)

            for pid, subs in problem_subs.items():
                subs_chrono = list(reversed(subs))
                verdicts = [s.get("verdict") for s in subs_chrono]
                solved = "OK" in verdicts
                first_ok_idx = verdicts.index("OK") if solved else None
                tries = (first_ok_idx + 1) if solved else len(subs_chrono)
                decisive_sub = subs_chrono[first_ok_idx] if solved else subs_chrono[-1]
                decisive_ts = decisive_sub.get("creationTimeSeconds", reg_ts)
                final_rating = nearest_rating_at(rating_history, decisive_ts)
                experience_yrs = (decisive_ts - reg_ts) / (365.25 * 24 * 3600)

                local_edges.append(
                    {
                        "user_index": user_idx,
                        "problem_index": problem_map[pid]["idx"],
                        "solved": solved,
                        "tries": tries,
                        "final_rating": final_rating,
                        "experience_years": experience_yrs,
                    }
                )

            # Marked done only when these edges are flushed to disk.
            local_done_handles.append(handle)
            user_ok = True

        except Exception as e:
            logger.error(f"[{name}] Failed for user {handle!r}: {e}")
        finally:
            queue.task_done()

        # ── proxy health tracking ─────────────────────────────────────────────
        if user_ok:
            consecutive_failures = 0
        else:
            consecutive_failures += 1
            if consecutive_failures >= PROXY_FAIL_LIMIT:
                logger.error(
                    f"[{name}] Proxy {proxy_label!r} failed {consecutive_failures} users "
                    f"in a row — killing thread"
                )
                break

        user_elapsed = time.perf_counter() - t_user
        local_done += 1

        with progress_lock:
            users_done += 1
            global_done = users_done
            wall = time.perf_counter() - pipeline_start_time

        if local_done % log_every == 0:
            logger.info(
                f"[{name}] {progress_str(global_done, users_total, wall)} "
                f"| last user {fmt_duration(user_elapsed)} "
                f"| {len(local_edges):,} edges buffered"
            )

        if len(local_edges) >= FLUSH_EVERY:
            with flush_lock:
                flush_edges(local_edges, out_dir, local_done_handles)

    # ── thread is exiting (queue empty, _stop set, or proxy dead) ─────────────
    if local_edges or local_done_handles:
        with flush_lock:
            flush_edges(local_edges, out_dir, local_done_handles)

    with progress_lock:
        wall = time.perf_counter() - pipeline_start_time
    logger.info(f"[{name}] done — {local_done:,} users in {fmt_duration(wall)} total")


# ── main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    global users_total, pipeline_start_time, done_handles

    api_key = os.getenv("CF_API_KEY")
    api_secret = os.getenv("CF_SECRET")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    interactions_dir = DATA_DIR / "interactions"
    interactions_dir.mkdir(exist_ok=True)

    proxies = load_proxies()

    # ── 1. fetch all rated users ──────────────────────────────────────────────
    logger.info("Fetching rated user list …")
    t0 = time.perf_counter()
    bootstrap_api = CodeForcesAPI(api_key, api_secret, rate_limit=RATE_LIMIT)
    users_raw: list[dict] = bootstrap_api.request(
        "user.ratedList",
        {"includeRetired": "false", "activeOnly": "false"},
        timeout=30,
        retry=RETRY,
    )
    logger.info(
        f"Got {len(users_raw):,} rated users in {fmt_duration(time.perf_counter() - t0)}"
    )

    # ── 2. stable user indices: reuse users.csv, append new handles ─────────
    # Shuffling/re-indexing here (the original behaviour) remapped every
    # user_index on resume, corrupting already-written partitions.
    user_map: dict[str, dict] = {}
    users_csv = DATA_DIR / "users.csv"
    if users_csv.exists():
        existing = pl.read_csv(users_csv)
        if "user_index" not in existing.columns and "user_idx" in existing.columns:
            existing = existing.rename({"user_idx": "user_index"})
        for row in existing.iter_rows(named=True):
            user_map[row["handle"]] = {
                "user_index": int(row["user_index"]),
                "registration_time_seconds": int(row["registration_time_seconds"]),
            }
        logger.info(f"Reusing {len(user_map):,} existing user indices from users.csv")
    next_idx = max((m["user_index"] for m in user_map.values()), default=-1) + 1
    for u in users_raw:
        handle = u["handle"]
        if handle not in user_map:
            user_map[handle] = {
                "user_index": next_idx,
                "registration_time_seconds": u["registrationTimeSeconds"],
            }
            next_idx += 1
    rows = [
        {"handle": h, "user_index": m["user_index"],
         "registration_time_seconds": m["registration_time_seconds"]}
        for h, m in sorted(user_map.items(), key=lambda kv: kv[1]["user_index"])
    ]
    pl.DataFrame(rows).write_csv(users_csv)
    logger.info(f"Saved {len(rows):,} users → users.csv")

    # ── 3. load resume state, fill work queue (shuffled order only) ─────────
    load_state(interactions_dir)
    random.shuffle(users_raw)
    users_to_process = [u for u in users_raw if u["handle"] not in done_handles]
    users_total = len(users_to_process)

    if not users_to_process:
        logger.info("All users already processed — nothing to do")
        save_outputs()
        return

    logger.info(f"Queueing {users_total:,} users ({len(done_handles):,} skipped)")
    queue: Queue = Queue()
    for u in users_to_process:
        h = u["handle"]
        queue.put((h, user_map[h]["user_index"]))

    # ── 4. start worker threads ───────────────────────────────────────────────
    n_threads = min(
        NUM_THREADS, len(proxies) if proxies[0] is not None else NUM_THREADS
    )
    threads: list[threading.Thread] = []

    pipeline_start_time = time.perf_counter()
    for i in range(n_threads):
        proxy = proxies[i % len(proxies)]
        proxy_label = proxy["http"] if proxy else "none"
        thread_api = CodeForcesAPI(
            api_key, api_secret, rate_limit=RATE_LIMIT, proxy=proxy
        )
        t = threading.Thread(
            target=worker,
            args=(queue, user_map, thread_api, interactions_dir, proxy_label),
            daemon=True,
            name=f"worker-{i:02d}",
        )
        t.start()
        threads.append(t)
        logger.info(f"Started {t.name} (proxy={proxy_label!r})")

    logger.info(f"All {n_threads} workers running — {users_total:,} users queued")

    for t in threads:
        t.join()

    wall = time.perf_counter() - pipeline_start_time
    stopped_early = _stop.is_set()
    logger.info(
        f"{'Stopped' if stopped_early else 'All workers finished'} — "
        f"{users_done:,} users in {fmt_duration(wall)} ({users_done / max(wall, 1):.1f} users/s)"
    )

    # ── 5. persist state + outputs (also when stopped early) ────────────────
    with flush_lock:
        save_state()
    logger.info(f"State saved ({len(done_handles):,} total done handles)")
    save_outputs()
    if stopped_early:
        logger.info("Run was interrupted — restart to continue from this checkpoint")
        return
    logger.info(
        f"Pipeline complete ✓ — total runtime {fmt_duration(time.perf_counter() - pipeline_start_time)}"
    )


def save_outputs() -> None:
    """Write tags.json + problems.parquet from the current maps."""
    tags_path = DATA_DIR / "tags.json"
    tags_path.write_text(json.dumps(tag_map, ensure_ascii=False, indent=2))
    logger.info(f"Saved {len(tag_map)} tags → tags.json")
    if problem_map:
        items = sorted(problem_map.items(), key=lambda kv: kv[1]["idx"])
        pl.DataFrame(
            {
                "problem_id": [pid for pid, _ in items],
                "problem_index": [m["idx"] for _, m in items],
                "problem_rating": [m["rating"] for _, m in items],
                "problem_tags": [m["tags"] for _, m in items],
            }
        ).write_parquet(DATA_DIR / "problems.parquet")
        logger.info(f"Saved {len(items):,} problems → problems.parquet")


if __name__ == "__main__":
    main()
