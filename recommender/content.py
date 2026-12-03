
"""
Content-Based Filtering for the Goodreads Book Recommender.

Uses TF-IDF features from book titles, descriptions, and genre shelves.

Builds user profiles from positively rated books (4 or 5 stars)
and recommends similar books using cosine similarity.
"""

import numpy as np
import pandas as pd

from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer


class ContentBasedRecommender:

    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            min_df=5,
            max_df=0.8,
            sublinear_tf=False,
            max_features=50000
        )

        self.books = None
        self.tfidf_matrix = None
        self.book_to_index = {}
        self.fitted = False

    def _prepare_text(self, books):
        """Clean and combine book metadata into text features."""

        if not isinstance(books, pd.DataFrame):
            raise TypeError("Books must be a pandas DataFrame.")

        if "book_id" not in books.columns:
            raise ValueError("Books must contain book_id.")

        prepared = books.copy()

        for column in ["title", "description", "genre_shelves"]:
            if column not in prepared.columns:
                prepared[column] = ""

        if prepared["book_id"].isna().any():
            raise ValueError("Book IDs cannot be missing.")

        prepared["book_id"] = prepared["book_id"].astype(str)

        if prepared["book_id"].duplicated().any():
            raise ValueError("Duplicate book IDs found.")

        prepared["title"] = (
            prepared["title"].fillna("").astype(str)
        )

        prepared["description"] = (
            prepared["description"].fillna("").astype(str)
        )

        def clean_genres(genres):
            if isinstance(genres, (list, tuple, set, np.ndarray)):
                return " ".join(
                    f"genre_{str(genre).strip().lower().replace('-', '_').replace(' ', '_')}"
                    for genre in genres
                    if genre is not None and not pd.isna(genre) and str(genre).strip()
                )

            if isinstance(genres, str) and genres.strip():
                return f"genre_{genres.strip().lower().replace('-', '_').replace(' ', '_')}"

            return ""

        prepared["genres_text"] = (
            prepared["genre_shelves"].apply(clean_genres)
        )

        prepared["content_text"] = (
            prepared["title"] + " " +
            prepared["description"] + " " +
            prepared["genres_text"]
        ).str.strip()

        # Remove books without usable text metadata.
        prepared = prepared[
            prepared["content_text"] != ""
        ].reset_index(drop=True)

        return prepared

    def fit(self, books):
        """
        Fit TF-IDF using the supplied book catalog.

        The caller is responsible for supplying the appropriate
        catalog for the evaluation period.
        """

        self.fitted = False
        self.books = self._prepare_text(books)

        if self.books.empty:
            raise ValueError(
                "No books contain usable text metadata."
            )

        self.tfidf_matrix = self.vectorizer.fit_transform(
            self.books["content_text"]
        )

        self.book_to_index = {
            book_id: index
            for index, book_id in enumerate(self.books["book_id"])
        }

        self.fitted = True

        return self

    def _validate_ratings(self, ratings):
        """Validate the ratings DataFrame."""

        if not isinstance(ratings, pd.DataFrame):
            raise TypeError("Ratings must be a pandas DataFrame.")

        required = {"user_id", "book_id", "rating"}

        if not required.issubset(ratings.columns):
            raise ValueError(
                f"Ratings must contain: {required}"
            )

        if ratings[["user_id", "book_id"]].isna().any().any():
            raise ValueError(
                "User IDs and book IDs cannot be missing."
            )

        numeric_ratings = pd.to_numeric(
            ratings["rating"],
            errors="coerce"
        )

        if numeric_ratings.isna().any():
            raise ValueError("Ratings must be numeric.")

        # Invalid ratings are filtered out before scoring.
        return numeric_ratings

    def _get_user_profile(self, user_history):
        """Create a weighted profile from a user's liked books."""

        user_history = user_history.copy()

        user_history["book_id"] = (
            user_history["book_id"].astype(str)
        )

        # Keep the most recent rating for each book.
        if "timestamp" in user_history.columns:
            user_history["timestamp"] = pd.to_datetime(
                user_history["timestamp"],
                errors="coerce",
                utc=True
            )

            user_history = user_history.sort_values(
                "timestamp",
                na_position="first"
            )

        user_history = user_history.drop_duplicates(
            subset="book_id",
            keep="last"
        )

        liked = user_history[
            user_history["rating"] >= 4
        ]

        liked_indices = []
        weights = []

        for _, row in liked.iterrows():
            book_id = row["book_id"]

            if book_id in self.book_to_index:
                liked_indices.append(
                    self.book_to_index[book_id]
                )

                # 4-star weight = 1; 5-star weight = 2.
                weights.append(float(row["rating"]) - 3.0)

        if not liked_indices:
            return None

        liked_matrix = self.tfidf_matrix[liked_indices]

        weights = np.asarray(weights, dtype=float)

        # Weighted average of liked-book vectors.
        user_profile = (
            sparse.csr_matrix(weights.reshape(1, -1))
            @ liked_matrix
        ) / weights.sum()

        profile_norm = sparse.linalg.norm(user_profile)

        if profile_norm == 0:
            return None

        # Normalize for cosine similarity.
        return user_profile / profile_norm

    def score_user(self, user_id, ratings):
        """
        Calculate content similarity scores for eligible books.

        Returns a DataFrame containing book_id and content_score.
        Previously rated books are excluded.
        """

        if not self.fitted:
            raise RuntimeError("Fit the model before scoring.")

        numeric_ratings = self._validate_ratings(ratings)

        ratings = ratings.copy()
        ratings["rating"] = numeric_ratings

        ratings = ratings[
            ratings["rating"].between(1, 5)
        ].copy()

        # Filter the ratings once for this user.
        user_history = ratings.loc[
            ratings["user_id"].astype(str) == str(user_id)
        ].copy()

        if user_history.empty:
            return pd.DataFrame(
                columns=["book_id", "content_score"]
            )

        user_history["book_id"] = (
            user_history["book_id"].astype(str)
        )

        previously_rated = set(user_history["book_id"])

        user_profile = self._get_user_profile(user_history)

        if user_profile is None:
            return pd.DataFrame(
                columns=["book_id", "content_score"]
            )

        # Sparse matrix multiplication calculates cosine similarities.
        scores = (
            self.tfidf_matrix @ user_profile.T
        ).toarray().ravel()

        results = pd.DataFrame({
            "book_id": self.books["book_id"],
            "content_score": scores
        })

        # Exclude all previously rated books, regardless of rating.
        results = results.loc[
            ~results["book_id"].isin(previously_rated)
        ].copy()

        return results.sort_values(
            by=["content_score", "book_id"],
            ascending=[False, True]
        ).reset_index(drop=True)

    def recommend(self, user_id, ratings, top_n=10):
        """Return the top-N unique-title book recommendations."""

        if not isinstance(top_n, (int, np.integer)) or isinstance(
            top_n, (bool, np.bool_)
        ):
            raise ValueError("top_n must be a positive integer.")

        if top_n < 1:
            raise ValueError("top_n must be at least 1.")

        scores = self.score_user(user_id, ratings)

        if scores.empty:
            return pd.DataFrame(
                columns=["book_id", "title", "content_score"]
            )

        recommendations = scores.merge(
            self.books[["book_id", "title"]],
            on="book_id",
            how="left",
            validate="one_to_one"
        )

        # Normalize titles to identify formatting variations.
        recommendations["normalized_title"] = (
            recommendations["title"]
            .fillna("")
            .str.casefold()
            .str.replace(r"[^a-z0-9]", "", regex=True)
        )

        # Keep the highest-scoring edition of each title.
        recommendations = recommendations.drop_duplicates(
            subset="normalized_title",
            keep="first"
        )

        return recommendations[
            ["book_id", "title", "content_score"]
        ].head(top_n).reset_index(drop=True)


if __name__ == "__main__":
    print("Content-based recommender module.")
    print("Import ContentBasedRecommender to train and recommend.")
