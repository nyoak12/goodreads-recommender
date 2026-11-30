import pandas as pd
import pytest

from recommender.content import ContentBasedRecommender


@pytest.fixture
def sample_data():
    books = pd.read_json(
        "data/sample/books.jsonl",
        lines=True
    )

    ratings = pd.read_json(
        "data/sample/ratings.jsonl",
        lines=True
    )

    return books, ratings


@pytest.fixture
def model(sample_data):
    books, ratings = sample_data

    recommender = ContentBasedRecommender()
    recommender.fit(books)

    return recommender


def test_model_fits_successfully(model):
    assert model.tfidf_matrix is not None
    assert len(model.books) > 0
    assert model.tfidf_matrix.shape[0] == len(model.books)


def test_recommendations_exclude_previously_rated_books(
    model, sample_data
):
    books, ratings = sample_data

    for user_id in ratings["user_id"].unique():
        recommendations = model.recommend(
            user_id, ratings, top_n=10
        )

        rated_books = set(
            ratings.loc[
                ratings["user_id"].astype(str) == str(user_id),
                "book_id"
            ].astype(str)
        )

        assert rated_books.isdisjoint(
            set(recommendations["book_id"])
        )


def test_recommendations_are_sorted(model, sample_data):
    books, ratings = sample_data

    for user_id in ratings["user_id"].unique():
        recommendations = model.recommend(
            user_id, ratings, top_n=10
        )

        scores = recommendations["content_score"].tolist()

        assert scores == sorted(scores, reverse=True)


def test_recommendation_limit(model, sample_data):
    books, ratings = sample_data

    recommendations = model.recommend(
        "u01", ratings, top_n=3
    )

    assert len(recommendations) <= 3


def test_unknown_user_returns_empty_results(model, sample_data):
    books, ratings = sample_data

    recommendations = model.recommend(
        "unknown_user", ratings, top_n=5
    )

    assert recommendations.empty



def test_unrated_books_remain_eligible(model, sample_data):
    books, ratings = sample_data

    user_id = "u01"

    user_rated_books = set(
        ratings.loc[
            ratings["user_id"].astype(str) == user_id,
            "book_id"
        ].astype(str)
    )

    scores = model.score_user(user_id, ratings)

    eligible_unrated = (
        set(scores["book_id"].astype(str))
        - user_rated_books
    )

    assert eligible_unrated

def test_invalid_top_n_raises_error(model, sample_data):
    books, ratings = sample_data

    with pytest.raises(ValueError):
        model.recommend("u01", ratings, top_n=0)
