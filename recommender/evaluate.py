import numpy as np
import pandas as pd

from recommender.data import PROCESSED_DIR
from recommender.content import ContentBasedRecommender 


# TODO: Compare popularity, collaborative, content, and hybrid on the same users and candidates.
# TODO: Compute Precision@10, Recall@10, and F1@10 per user against new held-out likes.
#       Average each metric across the users in the evaluation window.
# TODO: Select the hybrid weight on validation and report results on the held-out test window.
# TODO: Report how popular the recommended books were using ratings before the evaluation cutoff.
# TODO: Evaluate cold-start users and books. Consider coverage, diversity, and novelty.

def main() -> None:
    books = pd.read_parquet(PROCESSED_DIR / "books.parquet")
    train = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    validation = pd.read_parquet(PROCESSED_DIR / "validation.parquet")

    print(f"Books: {len(books):,}")
    print(f"Training ratings: {len(train):,}")
    print(f"Validation ratings: {len(validation):,}")

    # one-reader validation

    #show sample of 5 rows what validation and train holds 
    print(train.head().to_string(index=False))
    print(validation.head().to_string(index=False))

    #first user in train at position 0
    user_id = train["user_id"].iloc[0]

    # hold row if user_id matches in train ratings
    reader_train = train.loc[train["user_id"] == user_id]
    #shows upto 5 rows 
    print(reader_train[["book_id", "rating"]].head())

    #checks if first user is in validation 
    reader_validation = validation.loc[validation["user_id"] == user_id]
    print(len(reader_validation))

    # users in both train and validation
    in_validation = train["user_id"].isin(validation["user_id"])
    print(in_validation.head())
    matching_ids = train.loc[in_validation, "user_id"]
    print(matching_ids.head())
    user_id = matching_ids.iloc[0]

    #every book a user has rated for evaluating results from train
    reader_train = train.loc[train["user_id"] == user_id]
    print(reader_train.head(50))

    # all validation ratings for selected reader from user_id thats in both train and validation
    reader_validation = validation.loc[validation["user_id"] == user_id]
    print(reader_validation.head(20))
    print(len(reader_validation))

    #get book IDs this reader liked in validation
    book_items = reader_validation[["book_id", "liked"]].to_string(index=False)
    liked_books = reader_validation.loc[reader_validation["liked"], "book_id"]
    print(book_items)
    print(liked_books.head())
    # check which of liked books user rated in train
    liked_in_train = liked_books.isin(reader_train["book_id"])
    print(liked_in_train.sum())

    # books liked not in train (the opposite of liked in train)
    liked_not_in_train = liked_books.loc[~liked_in_train]
    print(liked_not_in_train.head(10))

    #initialize content model 
    content_model = ContentBasedRecommender()
    content_model.fit(books)
    print(content_model.fitted)

    # ranked content scores
    scores = content_model.score_user(user_id, reader_train)
    print(scores.head(10))

    # check for top 10 content scores in the liked not in train list
    content_model_hits = scores.head(10)["book_id"].isin(liked_not_in_train)
    hits_count = content_model_hits.sum()

    precision = hits_count / 10
    recall = hits_count / len(liked_not_in_train)
    if precision + recall != 0.0:
        f1 = (2 * precision * recall) / (precision + recall)
    else: 
        f1 = 0.0

    print("precision@10 = ", precision, "recall@10 = ", recall, "F1@10 = ", f1)


if __name__ == "__main__":
    main()