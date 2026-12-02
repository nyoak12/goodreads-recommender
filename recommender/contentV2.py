"""
Content-Based Filtering for the Goodreads Book Recommender.

Uses TF-IDF features from book titles, descriptions, genre shelves,
authors, and publishers.

Builds user profiles from positively rated books (4 or 5 stars)
and recommends similar books using cosine similarity.

When work IDs are available, the ranking excludes previously rated works
and keeps the highest-scoring edition of each remaining work.
"""

import re
import numpy as np
import pandas as pd

from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


class ContentBasedRecommender:

    def __init__(
        self, title_weight=1.5, desc_weight=1.0, genre_weight=2.5,
        author_weight=3.0, series_weight=0.0,
        neg_weight=0.25, min_df=3, max_df=0.85,
        desc_max_features=50000, title_max_features=30000,
        publisher_weight=2.0
    ):
        self.field_weights = {
            "title": float(title_weight), "description": float(desc_weight),
            "genres": float(genre_weight), "author": float(author_weight),
            "series": float(series_weight), "publisher": float(publisher_weight)
        }
        self.neg_weight = float(neg_weight)
        self.min_df, self.max_df = min_df, max_df
        self.desc_max_features, self.title_max_features = desc_max_features, title_max_features
        self.vectorizers = {}

        self.books = None
        self.tfidf_matrix = None
        self.book_to_index = {}
        self.book_to_norm_title = {}
        self.book_to_work_id = {}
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

        def to_atomic_tokens(values, prefix):
            if values is None or (isinstance(values, float) and np.isnan(values)):
                return ""
            items = values if isinstance(values, (list, tuple, set, np.ndarray)) else (
                re.split(r"[,;|]", values) if isinstance(values, str) else [str(values)]
            )
            tokens = [
                f"{prefix}_{re.sub(r'[^a-z0-9]+', '_', str(v).strip().lower()).strip('_')}"
                for v in items if v is not None and not (isinstance(v, float) and np.isnan(v))
            ]
            return " ".join(t for t in tokens if not t.endswith("_"))

        prepared["genres_text"] = prepared["genre_shelves"].apply(
            lambda g: to_atomic_tokens(g, "genre")
        )

        author_col = "author" if "author" in prepared.columns else ("authors" if "authors" in prepared.columns else None)
        prepared["author_text"] = prepared[author_col].apply(lambda a: to_atomic_tokens(a, "author")) if author_col else ""
        prepared["series_text"] = prepared["series"].apply(lambda s: to_atomic_tokens(s, "series")) if "series" in prepared.columns else ""
        prepared["publisher_text"] = prepared["publisher"].fillna("").apply(lambda p: to_atomic_tokens([p], "publisher")) if "publisher" in prepared.columns else ""
        prepared["work_id_clean"] = prepared["work_id"].fillna("").astype(str).str.strip() if "work_id" in prepared.columns else ""
        prepared["normalized_title"] = prepared["title"].str.casefold().str.replace(r"[^a-z0-9]", "", regex=True)

        prepared["content_text"] = (
            prepared["title"] + " " +
            prepared["description"] + " " +
            prepared["genres_text"] + " " +
            prepared["author_text"] + " " +
            prepared["series_text"] + " " +
            prepared["publisher_text"]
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

        n_books = len(self.books)
        min_df = min(self.min_df, max(1, n_books // 2)) if n_books > 1 else 1
        max_df = self.max_df if n_books >= 5 else 1.0

        specs = [
            ("title", "title", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=min(2, min_df), max_df=max_df, sublinear_tf=True, max_features=self.title_max_features)),
            ("description", "description", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=min_df, max_df=max_df, sublinear_tf=True, max_features=self.desc_max_features)),
            ("genres", "genres_text", TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", min_df=min(2, min_df), max_df=0.95 if n_books >= 5 else 1.0, sublinear_tf=True)),
            ("author", "author_text", TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", min_df=1, sublinear_tf=True)),
            ("series", "series_text", TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", min_df=1, sublinear_tf=True)),
            ("publisher", "publisher_text", TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", min_df=1, sublinear_tf=True)),
        ]

        weighted_blocks = []
        self.vectorizers = {}
        for name, col, vec in specs:
            w = self.field_weights.get(name, 0.0)
            if w <= 0 or not (self.books[col].str.len() > 0).any():
                continue
            try:
                mat = vec.fit_transform(self.books[col])
            except ValueError:
                continue
            if mat.shape[1] > 0:
                self.vectorizers[name] = vec
                weighted_blocks.append(mat * w)

        if not weighted_blocks:
            raise ValueError("No usable TF-IDF features remained after vectorization.")

        self.tfidf_matrix = normalize(sparse.hstack(weighted_blocks, format="csr"), norm="l2", axis=1, copy=False)

        self.book_to_index = {
            book_id: index
            for index, book_id in enumerate(self.books["book_id"])
        }
        self.book_to_norm_title = dict(zip(self.books["book_id"], self.books["normalized_title"]))
        self.book_to_work_id = dict(zip(self.books["book_id"], self.books["work_id_clean"]))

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

    def build_user_histories(self, ratings):
        """Pre-group and clean ratings once for faster multi-user evaluation."""
        numeric_ratings = self._validate_ratings(ratings)
        cleaned = ratings.copy()
        cleaned["rating"] = numeric_ratings
        cleaned = cleaned[cleaned["rating"].between(1, 5)].copy()
        cleaned["user_id"] = cleaned["user_id"].astype(str)
        cleaned["book_id"] = cleaned["book_id"].astype(str)
        if "timestamp" in cleaned.columns:
            cleaned["timestamp"] = pd.to_datetime(cleaned["timestamp"], errors="coerce", utc=True)
            cleaned = cleaned.sort_values("timestamp", na_position="first")
        cleaned = cleaned.drop_duplicates(subset=["user_id", "book_id"], keep="last")
        return {uid: g.reset_index(drop=True) for uid, g in cleaned.groupby("user_id", sort=False)}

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
        user_profile = user_profile / profile_norm

        # Optionally subtract a small fraction of disliked books (1 or 2 stars).
        if self.neg_weight > 0:
            disliked = user_history[user_history["rating"] <= 2]
            neg_idx = [self.book_to_index[b] for b in disliked["book_id"] if b in self.book_to_index]
            neg_w = [3.0 - float(r) for b, r in zip(disliked["book_id"], disliked["rating"]) if b in self.book_to_index]
            if neg_idx:
                neg_arr = np.asarray(neg_w, dtype=float)
                neg_prof = (sparse.csr_matrix(neg_arr.reshape(1, -1)) @ self.tfidf_matrix[neg_idx]) / neg_arr.sum()
                neg_norm = sparse.linalg.norm(neg_prof)
                if neg_norm > 0:
                    combined = user_profile - (self.neg_weight * (neg_prof / neg_norm))
                    comb_norm = sparse.linalg.norm(combined)
                    if comb_norm > 0:
                        user_profile = combined / comb_norm

        return user_profile

    def score_user(self, user_id, ratings=None, user_histories=None):
        """
        Calculate content similarity scores for eligible books.

        Returns a DataFrame containing book_id and content_score.
        With work IDs, exclude rated works and keep one edition per new work.
        Older catalogs use the normalized-title exclusion.
        """

        if not self.fitted:
            raise RuntimeError("Fit the model before scoring.")

        if user_histories is not None:
            user_history = user_histories.get(str(user_id))
            if user_history is None or user_history.empty:
                return pd.DataFrame(columns=["book_id", "content_score"])
        else:
            if ratings is None:
                raise ValueError("Provide either ratings or user_histories.")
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
        has_work_ids = "work_id" in self.books.columns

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

        eligible_mask = ~self.books["book_id"].isin(previously_rated)
        if has_work_ids:
            seen_works = {
                self.book_to_work_id[book_id]
                for book_id in previously_rated
                if self.book_to_work_id.get(book_id)
            }
            eligible_mask &= ~self.books["work_id_clean"].isin(seen_works)
        else:
            seen_titles = {
                self.book_to_norm_title[book_id]
                for book_id in previously_rated
                if self.book_to_norm_title.get(book_id)
            }
            eligible_mask &= ~self.books["normalized_title"].isin(seen_titles)

        ranked = results.loc[eligible_mask].sort_values(
            by=["content_score", "book_id"],
            ascending=[False, True],
        )
        if has_work_ids:
            work_ids = ranked["book_id"].map(self.book_to_work_id).fillna("")
            edition_keys = ("work:" + work_ids).where(
                work_ids.ne(""), "book:" + ranked["book_id"]
            )
            ranked = ranked.loc[~edition_keys.duplicated()]

        return ranked.reset_index(drop=True)

    def recommend(self, user_id, ratings=None, top_n=10, user_histories=None):
        """Return the top-N ranked books with their display titles."""

        if not isinstance(top_n, (int, np.integer)) or isinstance(
            top_n, (bool, np.bool_)
        ):
            raise ValueError("top_n must be a positive integer.")

        if top_n < 1:
            raise ValueError("top_n must be at least 1.")

        scores = self.score_user(user_id, ratings=ratings, user_histories=user_histories)

        if scores.empty:
            return pd.DataFrame(
                columns=["book_id", "title", "content_score"]
            )

        recommendations = scores.merge(
            self.books[["book_id", "title", "normalized_title"]],
            on="book_id",
            how="left",
            validate="one_to_one"
        )

        if "work_id" not in self.books.columns:
            title_key = recommendations["normalized_title"].where(
                recommendations["normalized_title"].ne(""), recommendations["book_id"]
            )
            recommendations = recommendations.loc[~title_key.duplicated()]

        return recommendations[
            ["book_id", "title", "content_score"]
        ].head(top_n).reset_index(drop=True)


if __name__ == "__main__":
    print("Content-based recommender module.")
    print("Import ContentBasedRecommender to train and recommend.")
