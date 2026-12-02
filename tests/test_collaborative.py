import math

import pandas as pd
import pytest

from recommender.collaborative import ItemBasedCollaborativeRecommender


def make_ratings(rows):
    return pd.DataFrame(rows, columns=["user_id", "book_id", "rating"])


@pytest.fixture
def ratings():
    # Likes: A by u1, u2, u3; B by u1, u2; C by u3; D by u4.
    # u4's 2-star rating of A is not a like.
    return make_ratings([
        ("u1", "A", 5), ("u1", "B", 4),
        ("u2", "A", 4), ("u2", "B", 5),
        ("u3", "A", 5), ("u3", "C", 4),
        ("u4", "D", 5), ("u4", "A", 2),
    ])


def fit(ratings, **kwargs):
    kwargs.setdefault("min_user_ratings", 1)
    kwargs.setdefault("min_book_ratings", 1)
    return ItemBasedCollaborativeRecommender(**kwargs).fit(ratings)


def similarity(model, book_id):
    similar = model.similar_books(book_id)
    return dict(zip(similar["book_id"], similar["similarity"]))


def test_cosine_similarity_of_likes(ratings):
    model = fit(ratings)

    assert similarity(model, "A") == pytest.approx({
        "B": 2 / math.sqrt(3 * 2),
        "C": 1 / math.sqrt(3 * 1),
    })
    assert similarity(model, "B") == pytest.approx({"A": 2 / math.sqrt(6)})
    assert similarity(model, "D") == {}


def test_keeps_only_nearest_neighbors(ratings):
    model = fit(ratings, n_neighbors=1)

    assert list(similarity(model, "A")) == ["B"]
    assert model.neighbors.getnnz(axis=1).max() == 1


def test_score_sums_neighbors_of_favorites(ratings):
    model = fit(ratings)

    scores = model.score(["B", "C"])

    assert list(scores["book_id"]) == ["A"]
    assert scores.loc[0, "collaborative_score"] == pytest.approx(
        2 / math.sqrt(6) + 1 / math.sqrt(3)
    )


def test_score_excludes_favorites_and_respects_candidates(ratings):
    model = fit(ratings)

    scores = model.score(["A"])
    assert list(scores["book_id"]) == ["B", "C"]

    scores = model.score(["A"], candidate_book_ids=["C", "D", "unknown"])
    assert list(scores["book_id"]) == ["C"]


def test_unknown_favorites_return_empty_scores(ratings):
    model = fit(ratings)

    scores = model.score(["unknown"])

    assert scores.empty
    assert list(scores.columns) == ["book_id", "collaborative_score"]


def test_score_user_uses_likes_and_skips_every_rated_book(ratings):
    model = fit(ratings)

    history = make_ratings([
        ("reader", "B", 5),   # favorite
        ("reader", "C", 2),   # rated but not liked: excluded, not a favorite
        ("other", "C", 5),    # another reader's like is ignored
    ])

    scores = model.score_user("reader", history)

    assert list(scores["book_id"]) == ["A"]
    assert scores.loc[0, "collaborative_score"] == pytest.approx(
        2 / math.sqrt(6)
    )

    assert model.score_user("nobody", history).empty


def test_latest_rating_decides_a_like():
    ratings = pd.DataFrame({
        "user_id": ["u1", "u1", "u2", "u2"],
        "book_id": ["A", "A", "A", "B"],
        "rating": [5, 2, 5, 5],
        "timestamp": [
            "2020-01-01", "2020-02-01", "2020-01-01", "2020-01-01"
        ],
    })

    model = fit(ratings)

    # u1's later 2-star rating replaces the 5, so only u2 likes A.
    assert model.likes_matrix[:, model.book_to_index["A"]].sum() == 1


def test_minimum_rating_counts_filter_sparse_users_and_books(ratings):
    model = fit(ratings, min_user_ratings=2, min_book_ratings=2)

    # C and D have one rating each, so they are dropped.
    assert set(model.book_to_index) == {"A", "B"}

    with pytest.raises(ValueError):
        fit(ratings, min_user_ratings=5, min_book_ratings=5)


def test_block_size_does_not_change_results(ratings):
    small = fit(ratings, block_size=1)
    large = fit(ratings, block_size=1000)

    assert (small.neighbors != large.neighbors).nnz == 0


def test_sample_data():
    ratings = pd.read_json(
        "data/sample/ratings.jsonl",
        lines=True,
        dtype={"user_id": str, "book_id": str}
    )

    model = fit(ratings)
    scores = model.score(["b01"])

    assert not scores.empty
    assert "b01" not in set(scores["book_id"])
    assert scores["collaborative_score"].is_monotonic_decreasing
