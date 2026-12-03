"""Evaluate Goodreads book recommendations against held-out ratings.

Use ratings from before the evaluation window as reader history. A hit
is an exact book_id match between a top-10 recommendation and a book
the reader rated 4 or 5 stars for the first time in the held-out window.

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

READER_LIMIT = 100

# TODO: Compare popularity, collaborative, content, and hybrid on the same users and candidates.
# TODO: Select the hybrid weight on validation and report results on the held-out test window.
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

def evaluate_readers(selected_readers, train_by_reader, validation_by_reader, model):

    results = []
    for user_id in selected_readers:

        reader_train = train_by_reader.get_group(user_id)
        reader_validation = validation_by_reader.get_group(user_id)

        #get book IDs this reader liked in validation
        liked_books = reader_validation.loc[reader_validation["liked"], "book_id"]

        # check which of liked books user rated in train
        liked_in_train = liked_books.isin(reader_train["book_id"])

        # books liked, not rated in train (the opposite of liked in train)
        liked_not_in_train = liked_books.loc[~liked_in_train].drop_duplicates()

        #skip calculation because undefined when no targets
        if not liked_not_in_train.empty:
            # ranked content scores
            scores = model.score_user(user_id, reader_train)

            model_hits = scores.head(10)["book_id"].isin(liked_not_in_train)
            hits_count = model_hits.sum()

            precision = hits_count / 10
            recall = hits_count / len(liked_not_in_train)
            if precision + recall != 0.0:
                f1 = (2 * precision * recall) / (precision + recall)
            else: 
                f1 = 0.0
            
            results.append({
                "precision@10": precision,
                "recall@10": recall, 
                "F1@10": f1,
            })

    return results


def main() -> None:
    books = pd.read_parquet(PROCESSED_DIR / "books.parquet")
    train = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    validation = pd.read_parquet(PROCESSED_DIR / "validation.parquet")

    #print parquets
    print(f"Books: {len(books):,}")
    print(f"Training ratings: {len(train):,}")
    print(f"Validation ratings: {len(validation):,}")

    # users in both train and validation
    in_validation = train["user_id"].isin(validation["user_id"])

    matching_ids = train.loc[in_validation, "user_id"]

    selected_readers = matching_ids.drop_duplicates().sample(n=READER_LIMIT)
    print("selected readers sample: ", selected_readers.nunique())

    # selected_readers = matching_ids.drop_duplicates().iloc[24:29]

    train_by_reader = train.groupby("user_id")

    validation_by_reader = validation.groupby("user_id")

    #initialize content model once
    print("building content model... \n")
    content_model = ContentBasedRecommender()
    content_model.fit(books)
    print("Model fitted: ", content_model.fitted)

    content_results = evaluate_readers(selected_readers, train_by_reader, validation_by_reader, content_model)
    print(json.dumps(summarize_results(content_results, "content model"), indent=2))
    # print(json.dumps(summarize_results({}, "content_model"), indent=2))

    # collaborative model
    print("building Collaborative model... \n")
    collaborative_model = ItemBasedCollaborativeRecommender()
    collaborative_model.fit(train)

    collaborative_results = evaluate_readers(selected_readers, train_by_reader, validation_by_reader, collaborative_model)
    print(json.dumps(summarize_results(collaborative_results, "collaborative model"), indent=2))

    #hybrid model
    user_id = selected_readers.iloc[0]
    reader_train = train_by_reader.get_group(user_id)

    hybrid_model = HybridRecommender(content_model, collaborative_model)
    hybrid_results = evaluate_readers(selected_readers, train_by_reader, validation_by_reader, hybrid_model)
    print(json.dumps(summarize_results(hybrid_results, "hybrid model"), indent=2))
    

    #popularity baseline
    print("building Popularity baseline... \n")
    popularity_model = PopularityRecommender()
    popularity_model.fit(books, train)

    baseline = evaluate_readers(selected_readers, train_by_reader, validation_by_reader, popularity_model)
    print(json.dumps(summarize_results(baseline, "popularity baseline"), indent=2))

if __name__ == "__main__":
    main()
