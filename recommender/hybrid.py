"""Hybrid recommendations for the Goodreads Book Recommender.

Combine scores from fitted content and collaborative models for one reader.
Keep books scored by either model and fill missing scores with zero.
Normalize each model's scores by its maximum for that reader when it is positive.

Alpha weights the collaborative score, and 1 - alpha weights the content
score. Return books ranked from highest to lowest combined score.
"""

class HybridRecommender:
    def __init__(self, content_model, collaborative_model, alpha=0.5):
        self.content_model = content_model
        self.collaborative_model = collaborative_model
        self.alpha = alpha

    def score_user(self, user_id, ratings):
        content_scores = self.content_model.score_user(user_id, ratings)
        collaborative_scores = self.collaborative_model.score_user(user_id, ratings)

        scores = content_scores.merge(collaborative_scores, on="book_id", how="outer")
        scores = scores.fillna({"content_score": 0, "collaborative_score": 0})

        # normalize scores for each model
        for column in ["content_score", "collaborative_score"]:
            max_score = scores[column].max()
            if max_score > 0:
                scores[column] = scores[column] / max_score

        # run hybrid algorithm
        scores["hybrid_score"] = (
            self.alpha * scores["collaborative_score"]
            + (1 - self.alpha) * scores["content_score"]
        )
        scores = scores.sort_values(
            ["hybrid_score", "book_id"], ascending=[False, True]
        )

        return scores
