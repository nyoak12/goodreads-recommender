"""
Item-Based Collaborative Filtering for the Goodreads Book Recommender.

Finds books liked by the same readers, keeping each book's closest matches.

Books are compared with each other through
the readers who liked them, instead of comparing readers directly.

1. Drop users and books with too few training ratings (collaborative
   filtering only; the other methods keep the full training data).
2. Build a sparse user x book matrix of training likes (4-5 stars).
3. Compute cosine similarity between book columns and keep each book's
   `n_neighbors` most similar books.
4. Score a candidate book by adding up its similarity to each of the
   reader's favorites that lists it as a neighbor.
"""

import numpy as np
import pandas as pd

from scipy import sparse

from recommender.data import filter_cf

# Minimum training ratings per user and per book. Matches the cutoff used
# to build data/processed/train_cf.parquet (see README, Preprocessing).
MIN_USER_RATINGS = 5
MIN_BOOK_RATINGS = 5

LIKE_THRESHOLD = 4


class ItemBasedCollaborativeRecommender:

    def __init__(
        self,
        n_neighbors=50,
        min_user_ratings=MIN_USER_RATINGS,
        min_book_ratings=MIN_BOOK_RATINGS,
        block_size=1000
    ):
        if n_neighbors < 1:
            raise ValueError("n_neighbors must be at least 1.")

        self.n_neighbors = n_neighbors
        self.min_user_ratings = min_user_ratings
        self.min_book_ratings = min_book_ratings

        # Books whose similarities are computed at once. Bounds memory to
        # roughly block_size x number_of_books floats.
        self.block_size = block_size

        self.book_ids = None
        self.book_to_index = {}
        self.likes_matrix = None
        self.neighbors = None
        self.fitted = False

    @staticmethod
    def _check_columns(ratings):
        if not isinstance(ratings, pd.DataFrame):
            raise TypeError("Ratings must be a pandas DataFrame.")

        required = {"user_id", "book_id", "rating"}

        if not required.issubset(ratings.columns):
            raise ValueError(f"Ratings must contain: {required}")

    def _prepare_ratings(self, ratings):
        """Validate ratings and keep each reader's latest rating per book."""

        self._check_columns(ratings)

        if ratings[["user_id", "book_id"]].isna().any().any():
            raise ValueError("User IDs and book IDs cannot be missing.")

        columns = ["user_id", "book_id", "rating"]

        if "timestamp" in ratings.columns:
            columns.append("timestamp")

        prepared = ratings[columns].copy()
        prepared["user_id"] = prepared["user_id"].astype(str)
        prepared["book_id"] = prepared["book_id"].astype(str)
        prepared["rating"] = pd.to_numeric(
            prepared["rating"], errors="coerce"
        )

        # 0-star shelvings and invalid values are not ratings.
        prepared = prepared[prepared["rating"].between(1, 5)]

        if "timestamp" in prepared.columns:
            prepared["timestamp"] = pd.to_datetime(
                prepared["timestamp"], errors="coerce", utc=True
            )
            prepared = prepared.sort_values(
                "timestamp", na_position="first", kind="stable"
            )

        return prepared.drop_duplicates(
            subset=["user_id", "book_id"], keep="last"
        )

    def fit(self, ratings):
        """
        Learn book-to-book similarities from training ratings.

        Pass ratings from the training window only (or training plus
        validation for the final test run). The minimum rating counts are
        applied here, so the unfiltered training ratings can be supplied.
        """

        self.fitted = False

        prepared = self._prepare_ratings(ratings)

        filtered = filter_cf(
            prepared,
            min_user_ratings=self.min_user_ratings,
            min_book_ratings=self.min_book_ratings
        )

        likes = filtered[filtered["rating"] >= LIKE_THRESHOLD]

        if likes.empty:
            raise ValueError(
                "No likes remain after applying the minimum rating counts."
            )

        user_codes, _ = pd.factorize(likes["user_id"])
        book_codes, book_ids = pd.factorize(likes["book_id"], sort=True)

        self.book_ids = np.asarray(book_ids, dtype=object)
        self.book_to_index = {
            book_id: index for index, book_id in enumerate(self.book_ids)
        }

        # Rows are readers, columns are books, 1 = the reader liked the book.
        self.likes_matrix = sparse.csr_matrix(
            (
                np.ones(len(likes), dtype=np.float32),
                (user_codes, book_codes)
            ),
            shape=(user_codes.max() + 1, len(self.book_ids))
        )

        self.neighbors = self._nearest_neighbors(self.likes_matrix)
        self.fitted = True

        return self

    def _nearest_neighbors(self, likes_matrix):
        """
        Cosine similarity between books, keeping the top neighbors per book.

        For 0/1 likes, cosine(i, j) is the number of readers who liked both
        books divided by sqrt(likes of i * likes of j). Row i of the result
        holds book i's neighbors; the matrix is not symmetric.
        """

        n_books = likes_matrix.shape[1]
        k = min(self.n_neighbors, n_books - 1)

        if k < 1:
            return sparse.csr_matrix((n_books, n_books), dtype=np.float32)

        likes_per_book = np.asarray(likes_matrix.sum(axis=0)).ravel()
        scale = sparse.diags(1.0 / np.sqrt(likes_per_book))

        normalized = (likes_matrix @ scale).astype(np.float32).tocsc()
        normalized_t = normalized.T.tocsr()

        rows, cols, values = [], [], []

        for start in range(0, n_books, self.block_size):
            end = min(start + self.block_size, n_books)
            block = np.arange(start, end)

            similarity = (normalized_t[start:end] @ normalized).toarray()

            # A book is not its own neighbor.
            similarity[block - start, block] = 0.0

            top = np.argpartition(-similarity, k - 1, axis=1)[:, :k]
            top_values = np.take_along_axis(similarity, top, axis=1)

            keep = top_values > 0
            rows.append(np.repeat(block, k)[keep.ravel()])
            cols.append(top[keep])
            values.append(top_values[keep])

        return sparse.csr_matrix(
            (
                np.concatenate(values),
                (np.concatenate(rows), np.concatenate(cols))
            ),
            shape=(n_books, n_books),
            dtype=np.float32
        )

    def score(self, favorite_book_ids, candidate_book_ids=None):
        """
        Score candidate books from the neighbors of the reader's favorites.

        A candidate's score is the sum of its similarity to every favorite
        that keeps it as a neighbor. Returns a DataFrame with book_id and
        collaborative_score, highest first. Only books with a positive
        score are returned: a missing book is one this model cannot score.
        Favorites are never returned. If candidate_book_ids is given, only
        those books are scored.
        """

        if not self.fitted:
            raise RuntimeError("Fit the model before scoring.")

        empty = pd.DataFrame(columns=["book_id", "collaborative_score"])

        favorites = [
            self.book_to_index[book_id]
            for book_id in dict.fromkeys(map(str, favorite_book_ids))
            if book_id in self.book_to_index
        ]

        if not favorites:
            return empty

        scores = np.asarray(
            self.neighbors[favorites].sum(axis=0)
        ).ravel()
        scores[favorites] = 0.0

        if candidate_book_ids is not None:
            allowed = np.zeros(len(scores), dtype=bool)
            candidates = [
                self.book_to_index[book_id]
                for book_id in map(str, candidate_book_ids)
                if book_id in self.book_to_index
            ]
            allowed[candidates] = True
            scores[~allowed] = 0.0

        scored = np.flatnonzero(scores > 0)

        if scored.size == 0:
            return empty

        results = pd.DataFrame({
            "book_id": self.book_ids[scored],
            "collaborative_score": scores[scored].astype(float)
        })

        return results.sort_values(
            by=["collaborative_score", "book_id"],
            ascending=[False, True]
        ).reset_index(drop=True)

    def score_user(self, user_id, ratings, candidate_book_ids=None):
        """
        Score books for one reader from their rating history.

        Same call as ContentBasedRecommender.score_user, so the hybrid can
        call both models the same way. The reader's favorites are the
        books whose latest rating is 4-5 stars. Every book the reader
        rated, at any rating, is excluded. As with score(), only books
        with a positive score are returned.
        """

        if not self.fitted:
            raise RuntimeError("Fit the model before scoring.")

        self._check_columns(ratings)

        # Select the reader's rows before cleaning, so each call costs one
        # comparison over the table instead of cleaning every rating.
        user_ids = ratings["user_id"]

        if not pd.api.types.is_string_dtype(user_ids):
            user_ids = user_ids.astype(str)

        history = self._prepare_ratings(ratings[user_ids == str(user_id)])

        favorites = history.loc[
            history["rating"] >= LIKE_THRESHOLD, "book_id"
        ]

        scores = self.score(favorites, candidate_book_ids)

        return scores[
            ~scores["book_id"].isin(set(history["book_id"]))
        ].reset_index(drop=True)

    def similar_books(self, book_id, top_n=10):
        """Return a book's closest neighbors with their cosine similarity."""

        if not self.fitted:
            raise RuntimeError("Fit the model before scoring.")

        index = self.book_to_index.get(str(book_id))

        if index is None:
            return pd.DataFrame(columns=["book_id", "similarity"])

        row = self.neighbors[index]

        results = pd.DataFrame({
            "book_id": self.book_ids[row.indices],
            "similarity": row.data.astype(float)
        })

        return results.sort_values(
            by=["similarity", "book_id"],
            ascending=[False, True]
        ).head(top_n).reset_index(drop=True)
