"""Evaluate Goodreads recommenders on the held-out test window.

Use training and validation ratings as reader history. Compare content,
collaborative, popularity, and hybrid recommendations on the same test
readers, averaging Precision@10, Recall@10, and F1@10 over readers with
at least one eligible held-out like.

Use the hybrid weight selected on validation for the final comparison.
Run with python -m recommender.evaluate_test and pass --alpha to override
the default weight of 0.5. Use --speedup and --reader-limit to configure
parallel reader scoring.
"""

from functools import partial

from recommender.data import PROCESSED_DIR
from recommender.content import ContentBasedRecommender
from recommender.collaborative import ItemBasedCollaborativeRecommender
from recommender.popularity import PopularityRecommender
from recommender.hybrid import HybridRecommender
from recommender.evaluate import (
    choose_reader_workers,
    evaluate_readers,
    evaluate_readers_in_batches,
    summarize_results,
)
import numpy as np
import pandas as pd
import json

READER_LIMIT = 50


def evaluate_test(
    alpha=0.5, reader_limit=READER_LIMIT, *, speedup=1, on_progress=None,
    content_model=None, collaborative_model=None,
    content_model_loader=None, collaborative_model_loader=None,
):
    """Evaluate held-out ratings, optionally reusing models fitted for this window."""
    setup_steps = 4
    total_steps = setup_steps + 4

    def report_progress(completed_steps, stage, scoring_fraction=None):
        if on_progress is not None:
            on_progress(completed_steps / total_steps, stage, scoring_fraction)

    report_progress(0, "Loading data")
    books = pd.read_parquet(PROCESSED_DIR / "books.parquet")
    train = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    validation = pd.read_parquet(PROCESSED_DIR / "validation.parquet")
    test = pd.read_parquet(PROCESSED_DIR / "test.parquet")

    history = pd.concat([train, validation], ignore_index=True)
    prior_like_counts = history.loc[history["rating"].between(4, 5), "book_id"].value_counts()
    in_test = history["user_id"].isin(test["user_id"])
    selected_readers = history.loc[in_test, "user_id"].drop_duplicates()

    if reader_limit is not None:
        selected_readers = selected_readers.sample(
            n=min(reader_limit, len(selected_readers)), random_state=42
        )

    reader_count = len(selected_readers)
    print(f"Selected test readers: {reader_count:,}")
    reader_workers = choose_reader_workers(speedup, reader_count)
    print(f"Reader workers for speedup preset {speedup}: {reader_workers}")
    score_readers = evaluate_readers
    if reader_workers > 1:
        score_readers = partial(evaluate_readers_in_batches, jobs=reader_workers)

    history_by_reader = history.groupby("user_id")
    test_by_reader = test.groupby("user_id")

    work_ids = books.set_index("book_id")["work_id"].fillna("").str.strip()
    edition_keys = ("work:" + work_ids).where(
        work_ids.ne(""), "book:" + work_ids.index.to_series().astype(str)
    )

    if content_model is None:
        if content_model_loader is not None:
            report_progress(1, "Preparing content model")
            content_model = content_model_loader()
        if content_model is None:
            report_progress(1, "Fitting content model")
            content_model = ContentBasedRecommender().fit(books)
    else:
        report_progress(1, "Using fitted content model")

    if collaborative_model is None:
        if collaborative_model_loader is not None:
            report_progress(2, "Content model ready · Preparing collaborative model")
            collaborative_model = collaborative_model_loader()
        if collaborative_model is None:
            report_progress(2, "Fitting collaborative model")
            collaborative_model = ItemBasedCollaborativeRecommender().fit(history)
    else:
        report_progress(2, "Using fitted collaborative model")

    report_progress(3, "Content and collaborative models ready · Fitting popularity baseline")
    popularity_model = PopularityRecommender()
    popularity_model.fit(books, history)

    hybrid_model = HybridRecommender(content_model, collaborative_model, alpha=alpha)

    models = [
        ("content model", content_model),
        ("collaborative model", collaborative_model),
        ("popularity baseline", popularity_model),
        ("hybrid model", hybrid_model),
    ]

    summaries = []
    for model_index, (method, model) in enumerate(models):
        stage = f"Evaluating {method}"
        report_progress(setup_steps + model_index, stage, model_index / len(models))

        def report_readers(completed_readers):
            if completed_readers < reader_count:
                completed_models = model_index + completed_readers / reader_count
                report_progress(setup_steps + completed_models, stage, completed_models / len(models))

        results = score_readers(
            selected_readers, history_by_reader, test_by_reader, model, edition_keys,
            on_progress=report_readers if on_progress is not None else None,
        )
        summary = summarize_results(results, method)

        recommended_book_ids = []
        for result in results:
            recommended_book_ids.extend(result["recommended_book_ids"])

        summary["mean prior likes per recommendation"] = None
        if recommended_book_ids:
            prior_likes = pd.Series(recommended_book_ids).map(prior_like_counts).fillna(0)
            summary["mean prior likes per recommendation"] = float(prior_likes.mean())

        if model is hybrid_model:
            summary["alpha"] = alpha

        summaries.append(summary)
        print(json.dumps(summary, indent=2))

    report_progress(total_steps, "Evaluation complete", 1.0)
    return summaries


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--reader-limit", type=int, default=READER_LIMIT)
    parser.add_argument(
        "--speedup", type=int, choices=(1, 2, 3), default=1,
        help="Reader scoring preset. Use 1 for serial scoring.",
    )
    args = parser.parse_args()
    if args.reader_limit < 1:
        parser.error("--reader-limit must be at least 1")

    evaluate_test(alpha=args.alpha, reader_limit=args.reader_limit, speedup=args.speedup)
