"""
Full-dataset integration tests for the content-based recommender.

Uses the processed Goodreads dataset rather than sample data.
"""

from pathlib import Path

import pandas as pd
import pytest

from recommender.content import ContentBasedRecommender


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"

BOOKS_PATH = DATA_DIR / "books.parquet"
TRAIN_PATH = DATA_DIR / "train.parquet"


@pytest.fixture(scope="module")
def full_data():
    """Load the full processed Goodreads dataset."""

    if not BOOKS_PATH.exists() or not TRAIN_PATH.exists():
        pytest.skip("Full processed Goodreads dataset is unavailable.")

    books = pd.read_parquet(BOOKS_PATH)
    train = pd.read_parquet(TRAIN_PATH)

    return books, train


@pytest.fixture(scope="module")
def fitted_model(full_data):
    """Fit the content model once using the full book catalog."""

    books, _ = full_data

    model = ContentBasedRecommender()
    model.fit(books)

    return model


def test_full_dataset_model_fits(fitted_model, full_data):
    """Verify the model fits the complete book catalog."""

    books, _ = full_data

    assert fitted_model.fitted
    assert fitted_model.tfidf_matrix is not None
    assert len(fitted_model.books) > 0
    assert fitted_model.tfidf_matrix.shape[0] == len(fitted_model.books)

    print("Books in source dataset:", len(books))
    print("Books used by model:", len(fitted_model.books))
    print("TF-IDF matrix:", fitted_model.tfidf_matrix.shape)


def test_full_dataset_recommendations(fitted_model, full_data):
    """Verify recommendations can be generated from full training data."""

    _, train = full_data

    liked_ratings = train[train["rating"] >= 4]
    assert not liked_ratings.empty

    user_id = liked_ratings.iloc[0]["user_id"]

    recommendations = fitted_model.recommend(
        user_id=user_id,
        ratings=train,
        top_n=10
    )

    assert not recommendations.empty
    assert len(recommendations) <= 10

    assert {"book_id", "title", "content_score"}.issubset(
        recommendations.columns
    )

    print("\nTest user:", user_id)
    print("\nRecommendations:")
    print(recommendations.to_string(index=False))


def test_full_dataset_excludes_previously_rated_books(
    fitted_model, full_data
):
    """Verify previously rated books are never recommended."""

    _, train = full_data

    liked_ratings = train[train["rating"] >= 4]
    user_id = liked_ratings.iloc[0]["user_id"]

    recommendations = fitted_model.recommend(
        user_id=user_id,
        ratings=train,
        top_n=10
    )

    rated_books = set(
        train.loc[
            train["user_id"].astype(str) == str(user_id),
            "book_id"
        ].astype(str)
    )

    recommended_books = set(
        recommendations["book_id"].astype(str)
    )

    assert rated_books.isdisjoint(recommended_books)


def test_full_dataset_scores_are_sorted(fitted_model, full_data):
    """Verify recommendations are ordered by descending content score."""

    _, train = full_data

    liked_ratings = train[train["rating"] >= 4]
    user_id = liked_ratings.iloc[0]["user_id"]

    recommendations = fitted_model.recommend(
        user_id=user_id,
        ratings=train,
        top_n=10
    )

    scores = recommendations["content_score"].tolist()

    assert scores == sorted(scores, reverse=True)
