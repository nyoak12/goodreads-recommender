# Graphic Novel Recommender

This project recommends graphic novels from a reader's favorites using the Goodreads Comics & Graphic dataset. It blends TF-IDF content similarity with item-based collaborative filtering, compares the methods against a popularity baseline on held-out ratings, and serves recommendations in Streamlit.

## Project Proposal

The [research proposal](docs/TeamAlphaProjectReportDraft.md) explains the recommendation methods, chronological split, and evaluation metrics.

## Setup

From the project root, create a virtual environment and install the dependencies.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, use `py -m venv .venv` and `.\.venv\Scripts\Activate.ps1` for the first two commands. Jupyter and VS Code are optional development tools.

## Team handoff

| File | Responsibility |
| --- | --- |
| `recommender/data.py` | Clean Goodreads data, split it chronologically, and prepare shared Parquet files. |
| `recommender/popularity.py` | Rank books by prior 4–5 star ratings for the baseline. |
| `recommender/collaborative.py` | Build item-based collaborative filtering from ratings. |
| `recommender/content.py` | Compare book descriptions and genre shelves with TF-IDF. |
| `recommender/hybrid.py` | Normalize and combine the collaborative and content scores. |
| `recommender/evaluate.py` | Sweep the hybrid weight on validation and calculate shared top-10 metrics. |
| `recommender/evaluate_test.py` | Compare all four methods on held-out test ratings with a fixed hybrid weight. |
| `app.py` | Show hybrid recommendations, similar books, and an interactive held-out comparison. |

### How the recommenders connect

- **Content-based filtering** builds a reader profile from liked books and scores catalog books using TF-IDF over descriptions and genre shelves. Multiword shelf labels stay together as single tokens.
- **Collaborative filtering** scores books from the neighbors of a reader's favorites and returns positive scores. It applies the minimum rating counts when fitting on the rating history. The app's **Similar by readers** panel uses its `similar_books()` method.
- **The hybrid recommender** keeps books scored by either model, fills missing scores with zero, and divides each score column by its maximum when that maximum is positive. Alpha weights the collaborative score, and `1 - alpha` weights the content score.
- **The popularity baseline** scores books by how many prior 4–5 star ratings they received.
- **Edition filtering** excludes works the reader has already rated and keeps the highest-ranked edition per recommended work. All four methods use this filter before their top 10 are evaluated. The app uses it before displaying the requested number of results.

## Shared Data Format

The bundled [sample books](data/sample/books.jsonl) and [sample ratings](data/sample/ratings.jsonl) support the Streamlit demo and automated tests. The evaluation commands use the processed Goodreads Parquet files.

| Data | Fields | Used for |
| --- | --- | --- |
| Books | `book_id`, `work_id`, `title`, `description`, `genre_shelves` | `work_id` groups editions of a work. The content model uses descriptions and shelf labels. |
| Ratings | `user_id`, `book_id`, `rating`, `timestamp`, `liked` | Timestamps define the training, validation, and test windows. The evaluator uses `liked` to identify held-out targets. |

- Keep `book_id` and `user_id` as strings. Join books and ratings on `book_id`.
- Keep ratings from 1 to 5 stars. Count 4–5 stars as likes and use all prior ratings to skip books the reader already rated. Drop 0-star entries during cleaning.
- The data pipeline builds `genre_shelves` from Goodreads' `popular_shelves` and takes `timestamp` from `date_updated`.

## Data Download and Preprocessing

Create `data/raw/` and download both Goodreads Comics & Graphic files into it.

- [Book Metadata (66 MB)](https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/byGenre/goodreads_books_comics_graphic.json.gz)
- [User Interactions (369 MB)](https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/byGenre/goodreads_interactions_comics_graphic.json.gz)

Run preprocessing from the project root. It reads the compressed files directly and creates `data/processed/`.

```bash
python recommender/data.py
```

The script generates the following files in `data/processed/`:

- books.parquet
- ratings.parquet
- train.parquet
- validation.parquet
- test.parquet
- train_cf.parquet

### Preprocessing Settings

- Timestamp: date_updated (used as a proxy for rating time)
- Valid ratings: 1–5 stars
- Liked books: 4–5 stars
- Validation cutoff: March 1, 2016 (UTC)
- Test cutoff: January 1, 2017 (UTC)
- CF filtering: minimum 5 ratings per user and book in the rating history used for the fit

### Dataset Summary

| Dataset | Ratings | Percentage |
| --- | ---: | ---: |
| Training | 3,166,504 | 70.15% |
| Validation | 652,439 | 14.45% |
| Test | 695,151 | 15.40% |

The cleaned dataset contains 89,411 books, 244,309 users, and 4,514,094 ratings. The filtered collaborative training split contains 2,902,283 ratings. Git ignores the raw and processed datasets.

## Chronological Split

Use two cutoff timestamps shared by all users. Apply them to the cleaned `timestamp` field.

| Window | Ratings included | Purpose |
| --- | --- | --- |
| Training | Before `validation_start` | Fit the recommenders for validation. |
| Validation | At or after `validation_start`, before `test_start` | Compare settings and select the hybrid weight. |
| Test | At or after `test_start` | Evaluate the final settings on held-out ratings. |

The validation sweep fits rating-based models on training ratings. After selecting alpha, the test evaluator fits those models on training plus validation ratings and uses the same history to build reader profiles. Test ratings supply the held-out targets.

Within each run, every model uses the same reader sample and held-out likes. A hit is an exact `book_id` match with a held-out 4–5 star rating for a work the reader did not rate before the window. Precision@10, Recall@10, and F1@10 are averaged over readers with at least one eligible target. The test evaluator also reports the mean number of pre-test 4–5 star ratings per recommended book.

## Run the project

After preprocessing, run the validation sweep and use the mean Precision@10 to select a hybrid weight. Pass that weight to the test evaluator. The example below uses `0.5`.

```bash
python -m recommender.evaluate
python -m recommender.evaluate_test --alpha 0.5
```

Both commands default to a fixed sample of 50 readers for a quick run. For a larger test sample, set the reader count on the **Compare Methods** page in Streamlit.

Launch Streamlit from the project root.

```bash
streamlit run app.py
```

Use **Get Recommendations** to pick books you liked, **Explore a Book** to browse content and reader-based matches, or **Compare Methods** to run a held-out comparison from the app. The app uses a hybrid weight of `0.5` with the processed Goodreads data. With only the bundled fictional sample, it shows content recommendations.

## Recorded test results

The recorded run sampled 3,000 test readers. Of those, 2,697 had at least one eligible held-out like and contributed to the averages.

| Method | Precision@10 | Recall@10 | F1@10 |
| --- | ---: | ---: | ---: |
| Content | 2.32% | 5.58% | 2.39% |
| Collaborative | 3.81% | 7.29% | 3.71% |
| Popularity | 2.19% | 5.71% | 2.37% |
| Hybrid (alpha = 0.5) | **4.14%** | **8.28%** | **4.04%** |
