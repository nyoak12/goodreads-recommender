# TODO: Count prior 4–5 star ratings for each book using data before the cutoff.
# TODO: Rank books by that count and skip every book the reader already rated.
# TODO: Use this baseline in both validation and test comparisons.

class PopularityRecommender:
    def fit(self, books, ratings):
        likes = ratings.loc[ratings["rating"].between(4, 5), "book_id"].value_counts()
        scores = books[["book_id"]].drop_duplicates()
        scores["popularity_score"] = scores["book_id"].map(likes).fillna(0).astype(int)
        self.scores = scores.sort_values(
            ["popularity_score", "book_id"], ascending=[False, True]
        )
        return self

    def score_user(self, user_id, ratings):
        rated_books = ratings.loc[ratings["user_id"] == user_id, "book_id"]
        unseen = ~self.scores["book_id"].isin(rated_books)
        return self.scores.loc[unseen].reset_index(drop=True)