"""Evaluate Goodreads recommenders on the held-out test window.

Use training and validation ratings as reader history. Compare content,
collaborative, popularity, and hybrid recommendations on the same test
readers, averaging Precision@10, Recall@10, and F1@10 over readers with
at least one eligible held-out like.

Use the hybrid weight selected on validation for the final comparison.
Run with python -m recommender.evaluate_test and pass --alpha to override
the default weight of 0.5.
"""

from recommender.data import PROCESSED_DIR
from recommender.content import ContentBasedRecommender
from recommender.collaborative import ItemBasedCollaborativeRecommender
from recommender.popularity import PopularityRecommender
from recommender.hybrid import HybridRecommender
from recommender.evaluate import evaluate_readers, summarize_results
import numpy as np
import pandas as pd
import json

def evaluate_test(alpha=0.5, reader_limit=50):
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

    print(f"Selected test readers: {len(selected_readers):,}")

    history_by_reader = history.groupby("user_id")
    test_by_reader = test.groupby("user_id")

    work_ids = books.set_index("book_id")["work_id"].fillna("").str.strip()
    edition_keys = ("work:" + work_ids).where(
        work_ids.ne(""), "book:" + work_ids.index.to_series().astype(str)
    )

    content_model = ContentBasedRecommender()
    content_model.fit(books)

    collaborative_model = ItemBasedCollaborativeRecommender()
    collaborative_model.fit(history)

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
    for method, model in models:
        results = evaluate_readers(
            selected_readers, history_by_reader, test_by_reader, model, edition_keys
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

    return summaries


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha", type=float, default=0.5)
    args = parser.parse_args()

    evaluate_test(alpha=args.alpha)