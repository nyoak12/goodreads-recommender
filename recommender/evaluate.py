"""Evaluate Goodreads book recommendations against held-out ratings.

Use ratings from before the evaluation window as reader history. A hit
is an exact book_id match between a top-10 recommendation and an eligible
4- or 5-star rating in the held-out window. Exclude previously rated works
from both recommendations and evaluation targets.

Report the reader count and mean Precision@10, Recall@10, and F1@10
for each method. Average over readers with at least one eligible target.

Run from the project root with python -m recommender.evaluate.
"""

import numpy as np
import pandas as pd
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from math import ceil
from multiprocessing import get_context
from time import perf_counter
from recommender.data import PROCESSED_DIR
from recommender.content import ContentBasedRecommender
from recommender.collaborative import ItemBasedCollaborativeRecommender
from recommender.popularity import PopularityRecommender
from recommender.hybrid import HybridRecommender

READER_LIMIT = 50

def summarize_results(results, model):
    summary = {}
    summary["method"] = model
    summary["reader count"] =  len(results)

    metrics = ["precision@10", "recall@10", "F1@10"]
    for metric in metrics:
        avg = average_metric(results, metric)
        summary[metric] = avg

    if summary["reader count"] == 0:
        summary["status"] = "No readers had evaluation targets"

    return summary

def average_metric(results, metric_name):
    if len(results) == 0:
        return None
    else:
        total = 0
        for result in results:
            total += result[metric_name]

        avg = total / len(results)
        return avg

def filter_editions(scores, rated_book_ids, edition_keys, *, keep_one_per_work=True):
    def lookup_keys(book_ids):
        keys = book_ids.map(edition_keys)
        missing = keys.isna()
        if missing.any():
            keys.loc[missing] = "book:" + book_ids.loc[missing].astype(str)
        return keys

    seen_works = lookup_keys(pd.Series(rated_book_ids))
    keys = lookup_keys(scores["book_id"])
    eligible = ~keys.isin(seen_works)
    if keep_one_per_work:
        eligible &= ~keys.duplicated()
    return scores.loc[eligible]

def evaluate_readers(
    selected_readers, train_by_reader, validation_by_reader, model, edition_keys,
    *, on_progress=None,
):

    results = []
    for reader_number, user_id in enumerate(selected_readers, start=1):

        reader_train = train_by_reader.get_group(user_id)
        reader_validation = validation_by_reader.get_group(user_id)
        rated_book_ids = reader_train["book_id"]

        # Keep each eligible book ID so either liked edition can count as a hit.
        liked_books = reader_validation.loc[reader_validation["liked"], ["book_id"]]
        eligible_likes = filter_editions(
            liked_books, rated_book_ids, edition_keys, keep_one_per_work=False
        )
        liked_not_in_train = eligible_likes["book_id"].drop_duplicates()

        #skip calculation because undefined when no targets
        if not liked_not_in_train.empty:
            # ranked content scores
            scores = model.score_user(user_id, reader_train)
            scores = filter_editions(scores, rated_book_ids, edition_keys)

            top_book_ids = scores.head(10)["book_id"]
            model_hits = top_book_ids.isin(liked_not_in_train)
            hits_count = model_hits.sum()

            precision = hits_count / 10
            recall = hits_count / len(liked_not_in_train)
            if precision + recall != 0.0:
                f1 = (2 * precision * recall) / (precision + recall)
            else:
                f1 = 0.0

            results.append({
                "recommended_book_ids": top_book_ids.tolist(),
                "precision@10": precision,
                "recall@10": recall,
                "F1@10": f1,
            })

        if on_progress is not None:
            on_progress(reader_number)

    return results


def _init_evaluation_worker(model, edition_keys):
    # Each worker receives the fitted model once and reuses it for its batches.
    global _worker_model, _worker_edition_keys
    _worker_model = model
    _worker_edition_keys = edition_keys


def _evaluate_reader_batch(reader_ids, train, validation):
    return evaluate_readers(
        reader_ids, train.groupby("user_id"), validation.groupby("user_id"),
        _worker_model, _worker_edition_keys,
    )


def evaluate_readers_in_batches(
    selected_readers, train_by_reader, validation_by_reader, model, edition_keys,
    *, jobs=2, batch_size=20, on_progress=None,
):
    """Run the existing reader evaluator on batches in separate processes."""
    if jobs < 1 or batch_size < 1:
        raise ValueError("jobs and batch_size must be at least 1")

    reader_ids = list(selected_readers)
    if not reader_ids:
        return []

    batch_starts = range(0, len(reader_ids), batch_size)
    results = []
    with ProcessPoolExecutor(
        max_workers=min(jobs, len(batch_starts)),
        mp_context=get_context("spawn"),
        initializer=_init_evaluation_worker,
        initargs=(model, edition_keys),
    ) as pool:
        tasks = []
        for start in batch_starts:
            batch = reader_ids[start:start + batch_size]
            batch_users = dict.fromkeys(batch)
            batch_train = pd.concat([train_by_reader.get_group(user_id) for user_id in batch_users])
            batch_validation = pd.concat([
                validation_by_reader.get_group(user_id) for user_id in batch_users
            ])
            tasks.append(pool.submit(_evaluate_reader_batch, batch, batch_train, batch_validation))

        # Collect in submission order to match the serial reader order.
        for batch_number, task in enumerate(tasks, start=1):
            results.extend(task.result())
            if on_progress is not None:
                on_progress(min(batch_number * batch_size, len(reader_ids)))

    return results


def choose_reader_workers(speedup, reader_count):
    if speedup == 1 or reader_count < 200:
        return 1

    readers_per_worker, worker_limit = {2: (400, 3), 3: (200, 5)}[speedup]
    available_cpus = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    return min(ceil(reader_count / readers_per_worker), worker_limit, available_cpus)


def main(*, compare_content=False, jobs=2, reader_limit=READER_LIMIT, speedup=1) -> None:
    run_start = perf_counter()
    books = pd.read_parquet(PROCESSED_DIR / "books.parquet")
    train = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    validation = pd.read_parquet(PROCESSED_DIR / "validation.parquet")
    work_ids = books.set_index("book_id")["work_id"].fillna("").str.strip()
    edition_keys = ("work:" + work_ids).where(
        work_ids.ne(""), "book:" + work_ids.index.to_series().astype(str)
    )

    #print parquets
    print(f"Books: {len(books):,}")
    print(f"Training ratings: {len(train):,}")
    print(f"Validation ratings: {len(validation):,}")

    # users in both train and validation
    in_validation = train["user_id"].isin(validation["user_id"])

    matching_ids = train.loc[in_validation, "user_id"]

    selected_readers = matching_ids.drop_duplicates().sample(n=reader_limit, random_state=42)
    print("selected readers sample: ", selected_readers.nunique())

    # The first pass of the content comparison always uses the serial evaluator.
    score_readers = evaluate_readers
    if not compare_content:
        reader_workers = choose_reader_workers(speedup, len(selected_readers))
        print(f"Reader workers for speedup preset {speedup}: {reader_workers}")
        if reader_workers > 1:
            score_readers = partial(evaluate_readers_in_batches, jobs=reader_workers)

    train_by_reader = train.groupby("user_id")

    validation_by_reader = validation.groupby("user_id")
    if compare_content:
        # Build the parent-side group indexes before timing either scoring path.
        _ = train_by_reader.indices, validation_by_reader.indices
    print(f"Data setup took {perf_counter() - run_start:.2f}s")

    #initialize content model once
    print("building content model... \n")
    content_model = ContentBasedRecommender()
    stage_start = perf_counter()
    content_model.fit(books)
    print(f"Content model fit took {perf_counter() - stage_start:.2f}s")
    print("Model fitted: ", content_model.fitted)

    stage_start = perf_counter()
    content_results = score_readers(selected_readers, train_by_reader, validation_by_reader, content_model, edition_keys)
    content_seconds = perf_counter() - stage_start
    print(f"Content reader evaluation took {content_seconds:.2f}s")
    print(json.dumps(summarize_results(content_results, "content model"), indent=2))
    # print(json.dumps(summarize_results({}, "content_model"), indent=2))

    if compare_content:
        stage_start = perf_counter()
        parallel_results = evaluate_readers_in_batches(
            selected_readers, train_by_reader, validation_by_reader, content_model, edition_keys,
            jobs=jobs,
        )
        parallel_seconds = perf_counter() - stage_start
        print(f"Parallel content reader evaluation took {parallel_seconds:.2f}s")
        print(json.dumps(summarize_results(parallel_results, "content model"), indent=2))

        if content_results != parallel_results:
            raise RuntimeError("Serial and parallel content evaluation produced different results.")
        print("Content A/B match: exact recommendations and metrics for every evaluated reader.")
        print(f"Content A/B speedup: {content_seconds / parallel_seconds:.2f}x")
        return

    # collaborative model
    print("building Collaborative model... \n")
    collaborative_model = ItemBasedCollaborativeRecommender()
    stage_start = perf_counter()
    collaborative_model.fit(train)
    print(f"Collaborative model fit took {perf_counter() - stage_start:.2f}s")

    stage_start = perf_counter()
    collaborative_results = score_readers(selected_readers, train_by_reader, validation_by_reader, collaborative_model, edition_keys)
    print(f"Collaborative reader evaluation took {perf_counter() - stage_start:.2f}s")
    print(json.dumps(summarize_results(collaborative_results, "collaborative model"), indent=2))

    #popularity baseline
    print("building Popularity baseline... \n")
    popularity_model = PopularityRecommender()
    stage_start = perf_counter()
    popularity_model.fit(books, train)
    print(f"Popularity model fit took {perf_counter() - stage_start:.2f}s")

    stage_start = perf_counter()
    baseline = score_readers(selected_readers, train_by_reader, validation_by_reader, popularity_model, edition_keys)
    print(f"Popularity reader evaluation took {perf_counter() - stage_start:.2f}s")
    print(json.dumps(summarize_results(baseline, "popularity baseline"), indent=2))

    #hybrid model + alpha sweep
    print("building hybrid model alpha sweep... \n")
    sweep_start = perf_counter()
    hybrid_model = HybridRecommender(content_model, collaborative_model)
    print(f"Hybrid model setup took {perf_counter() - sweep_start:.2f}s")
    for alpha in (0.25, 0.5, 0.75, 0.9):
        hybrid_model.alpha = alpha
        stage_start = perf_counter()
        hybrid_results = score_readers(
            selected_readers, train_by_reader, validation_by_reader, hybrid_model, edition_keys
        )
        print(f"Hybrid reader evaluation at alpha {alpha} took {perf_counter() - stage_start:.2f}s")
        summary = summarize_results(hybrid_results, "hybrid model")
        summary["alpha"] = alpha
        print(json.dumps(summary, indent=2))

    print(f"Hybrid alpha sweep took {perf_counter() - sweep_start:.2f}s")
    print(f"Total validation run took {perf_counter() - run_start:.2f}s")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--compare-content", action="store_true", help="Compare serial and parallel content scoring.")
    parser.add_argument("--jobs", type=int, default=2, help="Number of workers to use in the comparison.")
    parser.add_argument("--reader-limit", type=int, default=READER_LIMIT)
    parser.add_argument(
        "--speedup", type=int, choices=(1, 2, 3), default=1,
        help="Reader scoring preset for the full run. Use 1 for serial scoring.",
    )
    args = parser.parse_args()
    if args.jobs < 1 or args.reader_limit < 1:
        parser.error("--jobs and --reader-limit must be at least 1")

    main(
        compare_content=args.compare_content, jobs=args.jobs,
        reader_limit=args.reader_limit, speedup=args.speedup,
    )
