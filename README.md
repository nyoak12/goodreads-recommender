# Graphic Novel Recommender

This research project recommends up to 10 graphic novels from a reader's favorites using the Goodreads Comics & Graphic dataset.

The starter repo contains the file layout, planned imports, and comments from the research proposal.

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
| `recommender/evaluate.py` | Tune the hybrid weight and compare methods on the same top-10 task. |
| `recommender/demo.py` | Connect the pieces for a quick run on the sample. |
| `app.py` | Build the Streamlit book picker and show recommendations and explanations. |

### How the recommenders connect

- **Collaborative filtering** and **content-based filtering** take the reader's favorite book IDs and the IDs of books eligible for recommendation. Both return scores keyed by `book_id`.
  - `ItemBasedCollaborativeRecommender` offers `score(favorite_book_ids, candidate_book_ids)` and, to match the content model, `score_user(user_id, ratings, candidate_book_ids)`. Fit it on unfiltered training ratings: it applies the minimum rating counts itself.
  - The collaborative model returns only books it can score (a positive `collaborative_score`). A book missing from its output has no readers in common with the reader's favorites, or was filtered out for too few ratings. It should not be read as a score of 0. The hybrid decides how to treat such books.
  - `similar_books(book_id, top_n)` returns a book's closest matches by readers, for the app's "Similar by readers" panel.
- **The hybrid recommender** combines those two scores for each book.
- **The popularity baseline** scores books by how many prior 4–5 star ratings they received.
- **Shared ranking code** skips books the reader already rated and returns up to 10 book IDs in score order. The app looks up their titles for display.

## Shared Data Format

Use the fictional [books](data/sample/books.jsonl) and [ratings](data/sample/ratings.jsonl) to build and test your part while the real Goodreads data is being cleaned. Each sample file contains one JSON record per line. The cleaned Parquet files will use the same field names.

For the full experiment, download `goodreads_books_comics_graphic.json.gz` and `goodreads_interactions_comics_graphic.json.gz` to `data/raw/`. Git ignores those downloads and local processed data. [UCSD Goodreads Book Graph Datasets](https://cseweb.ucsd.edu/~jmcauley/datasets/goodreads.html)

| Data | Fields | Used for |
| --- | --- | --- |
| Books | `book_id`, `title`, `description`, `genre_shelves` | The Streamlit app displays titles. The content-based recommender uses descriptions and shelf labels. |
| Ratings | `user_id`, `book_id`, `rating`, `timestamp` | The rating-based methods use reader history. Timestamps define the training, validation, and test windows. |

- Keep `book_id` and `user_id` as strings. Join books and ratings on `book_id`.
- Keep ratings from 1 to 5 stars. Count 4–5 stars as likes and use all prior ratings to skip books the reader already rated. Drop 0-star entries during cleaning.
- Build `genre_shelves` from Goodreads' `popular_shelves`. Confirm which shelf labels to keep and which Goodreads date to use for `timestamp` after inspecting the raw files.


## Data Download and Preprocessing

Download the Goodreads Comics & Graphic datasets:

- [Book Metadata (66 MB)](https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/byGenre/goodreads_books_comics_graphic.json.gz)
- [User Interactions (369 MB)](https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/byGenre/goodreads_interactions_comics_graphic.json.gz)

Create the required directories:

```bash
mkdir -p data/raw data/processed
```

Place both downloaded .json.gz files in `data/raw/`.
There is no need to extract them.

Run preprocessing from the project root:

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
- CF filtering: minimum 5 ratings per user and book, using training data only

### Dataset Summary

| Dataset | Ratings | Percentage |
| --- | ---: | ---: |
| Training | 3,166,504 | 70.15% |
| Validation | 652,439 | 14.45% |
| Test | 695,151 | 15.40% |

Total books: 89,411

Total users: 244,309

Total valid ratings: 4,514,094

Filtered CF training ratings: 2,902,283

All chronological split and minimum rating verification checks passed.

Raw and processed datasets are excluded from GitHub.
Each team member must generate them locally.

### Sample records

The two fictional records below connect through `book_id`.

```json
{"book_id":"b01","title":"Moonlight Courier","description":"A bicycle courier crosses a lunar city after curfew.","genre_shelves":["science-fiction","adventure"]}
```

```json
{"user_id":"u01","book_id":"b01","rating":5,"timestamp":"2020-01-03T00:00:00Z"}
```

## Chronological Split

Use two cutoff timestamps shared by all users. Apply them to the cleaned `timestamp` field.

| Window | Ratings included | Purpose |
| --- | --- | --- |
| Training | Before `validation_start` | Fit the recommenders for validation. |
| Validation | At or after `validation_start`, before `test_start` | Compare settings and select the hybrid weight. |
| Test | At or after `test_start` | Evaluate the final settings on held-out ratings. |

For validation, build each reader's profile from their 4–5 star ratings in training. For test, use their 4–5 star ratings from training and validation.

In both cases, exclude every book the reader rated before the window, including books they rated 1–3 stars. Evaluate the recommendations against new books the reader rated 4–5 stars during that window.

Once the settings are selected using the validation window, the recommenders can be refit on the combined training and validation data. The test window is reserved for final evaluation.

### Sample cutoffs

| Cutoff | Timestamp |
| --- | --- |
| `validation_start` | `2020-02-01T00:00:00Z` |
| `test_start` | `2020-03-01T00:00:00Z` |

After dropping the single 0-star entry, these cutoffs give **10 training, 5 validation, and 6 test ratings**. Choose the real experiment's cutoffs after inspecting the cleaned Goodreads timestamps. Use the same cutoffs for the popularity baseline and all three recommenders.

## open decisions / considerations

- **Data.** Choose which Goodreads date field (`date_added`, `date_updated`, `read_at`, or `started_at`) to use as the rating timestamp. Record the choice and the validation and test cutoffs.
- **Collaborative filtering.** Minimum user and book rating counts for the training data - done.
- **Hybrid.** How the scores are normalized, how missing scores are handled, and which validation metric selects the hybrid weight.
- **Final evaluation.** Whether the recommenders are refit on training and validation before testing.