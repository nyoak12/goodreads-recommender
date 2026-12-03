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
from recommender.data import PROCESSED_DIR
from recommender.content import ContentBasedRecommender
from recommender.collaborative import ItemBasedCollaborativeRecommender
from recommender.popularity import PopularityRecommender
from recommender.hybrid import HybridRecommender

READER_LIMIT = 50

# TODO: Compare popularity, collaborative, content, and hybrid on the same users and candidates.
# TODO: Report how popular the recommended books were using ratings before the evaluation cutoff.
# TODO: Evaluate cold-start users and books. Consider coverage, diversity, and novelty.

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

def evaluate_readers(selected_readers, train_by_reader, validation_by_reader, model, edition_keys):

    results = []
    for user_id in selected_readers:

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

    return results


def main() -> None:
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

    selected_readers = matching_ids.drop_duplicates().sample(n=READER_LIMIT, random_state=42)
    print("selected readers sample: ", selected_readers.nunique())

    train_by_reader = train.groupby("user_id")

    validation_by_reader = validation.groupby("user_id")

    #initialize content model once
    print("building content model... \n")
    content_model = ContentBasedRecommender()
    content_model.fit(books)
    print("Model fitted: ", content_model.fitted)

    content_results = evaluate_readers(selected_readers, train_by_reader, validation_by_reader, content_model, edition_keys)
    print(json.dumps(summarize_results(content_results, "content model"), indent=2))
    # print(json.dumps(summarize_results({}, "content_model"), indent=2))

    # collaborative model
    print("building Collaborative model... \n")
    collaborative_model = ItemBasedCollaborativeRecommender()
    collaborative_model.fit(train)

    collaborative_results = evaluate_readers(selected_readers, train_by_reader, validation_by_reader, collaborative_model, edition_keys)
    print(json.dumps(summarize_results(collaborative_results, "collaborative model"), indent=2))

    #popularity baseline
    print("building Popularity baseline... \n")
    popularity_model = PopularityRecommender()
    popularity_model.fit(books, train)

    baseline = evaluate_readers(selected_readers, train_by_reader, validation_by_reader, popularity_model, edition_keys)
    print(json.dumps(summarize_results(baseline, "popularity baseline"), indent=2))

    #hybrid model + alpha sweep
    print("building hybrid model alpha sweep... \n")
    hybrid_model = HybridRecommender(content_model, collaborative_model)

    for alpha in (0.25, 0.5, 0.75, 0.9):
        hybrid_model.alpha = alpha
        hybrid_results = evaluate_readers(
            selected_readers, train_by_reader, validation_by_reader, hybrid_model, edition_keys
        )
        summary = summarize_results(hybrid_results, "hybrid model")
        summary["alpha"] = alpha
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()