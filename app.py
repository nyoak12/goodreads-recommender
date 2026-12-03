"""
Streamlit app for the Graphic Novel Recommender (Team Alpha).

Run from the project root:
    streamlit run app.py

The app uses the processed Goodreads files in data/processed/ when they
exist, and falls back to the small sample files in data/sample/ otherwise.
"""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from recommender.content import ContentBasedRecommender
from recommender.collaborative import ItemBasedCollaborativeRecommender
from recommender.evaluate import filter_editions
from recommender.hybrid import HybridRecommender
from recommender.evaluate_test import evaluate_test

SAMPLE_DIR = Path("data/sample")
PROCESSED_DIR = Path("data/processed")
MAX_PICKS = 10

PAGES = [
    "Get Recommendations",
    "Explore a Book",
    "Data Overview",
    "Compare Methods",
]

# ---------------------------------------------------------------------------
# Data loading
# @st.cache_data keeps the loaded tables in memory, so the files are read
# once instead of every time the user clicks something.
# ---------------------------------------------------------------------------

def using_full_data():
    """True when the processed Goodreads files are available."""
    return (PROCESSED_DIR / "books.parquet").exists()


@st.cache_data
def load_books():
    if using_full_data():
        books = pd.read_parquet(PROCESSED_DIR / "books.parquet")
    else:
        books = pd.read_json(
            SAMPLE_DIR / "books.jsonl", lines=True, dtype={"book_id": str}
        )
    books["book_id"] = books["book_id"].astype(str)
    return books


@st.cache_data
def load_ratings():
    if using_full_data():
        ratings = pd.read_parquet(PROCESSED_DIR / "ratings.parquet")
    else:
        ratings = pd.read_json(
            SAMPLE_DIR / "ratings.jsonl",
            lines=True,
            dtype={"user_id": str, "book_id": str},
        )
        # Same rule as data.py: keep 1-5 star ratings, drop 0-star entries.
        ratings = ratings[ratings["rating"].between(1, 5)]
    ratings["book_id"] = ratings["book_id"].astype(str)
    ratings["user_id"] = ratings["user_id"].astype(str)
    return ratings


def normalize_title(titles):
    """Lowercase and strip punctuation so different editions match."""
    return (
        titles.fillna("")
        .str.casefold()
        .str.replace(r"[^a-z0-9]", "", regex=True)
    )


@st.cache_data
def load_catalog():
    """Books plus how many ratings each one has, for search and display."""
    books = load_books().copy()
    ratings = load_ratings()
    counts = ratings["book_id"].value_counts()
    likes = ratings.loc[ratings["rating"] >= 4, "book_id"].value_counts()
    average = ratings.groupby("book_id")["rating"].mean()
    books["num_ratings"] = books["book_id"].map(counts).fillna(0).astype(int)
    books["num_likes"] = books["book_id"].map(likes).fillna(0).astype(int)
    books["avg_rating"] = books["book_id"].map(average)
    books["title_key"] = normalize_title(books["title"])
    return books


@st.cache_resource(show_spinner="Building the content model (first run only)...")
def load_content_model():
    """Fit TF-IDF once and keep the model in memory for every user."""
    return ContentBasedRecommender().fit(load_books())

@st.cache_resource(show_spinner="Building the collaborative model (first run only)...")
def load_collaborative_model():
    train_path = PROCESSED_DIR / "train.parquet"
    validation_path = PROCESSED_DIR / "validation.parquet"

    if not (using_full_data() and train_path.exists() and validation_path.exists()):
        return None

    history = pd.concat(
        [pd.read_parquet(train_path), pd.read_parquet(validation_path)],
        ignore_index=True,
    )
    return ItemBasedCollaborativeRecommender().fit(history)

# ---------------------------------------------------------------------------
# Small display helpers
# ---------------------------------------------------------------------------

def shelf_list(shelves, limit=3):
    """genre_shelves can be a list or a numpy array; return a short list."""
    if isinstance(shelves, (list, tuple, np.ndarray)):
        return [str(s) for s in list(shelves)[:limit]]
    return []


def chart_color():
    """One blue for every single-series chart, a lighter step in dark mode."""
    theme = getattr(getattr(st, "context", None), "theme", None)
    return "#338ced" if getattr(theme, "type", None) == "dark" else "#257de0"


def short_title(title, limit=40):
    title = str(title)
    return title if len(title) <= limit else title[: limit - 1] + "…"


def search_books(catalog, query, limit=25):
    """Matching titles, most-rated first, one edition per title."""
    matches = catalog
    if query:
        matches = catalog[
            catalog["title"].str.contains(query, case=False, regex=False, na=False)
        ]
    matches = matches.sort_values("num_ratings", ascending=False)
    matches = matches.drop_duplicates(subset="title_key")
    return matches["book_id"].head(limit).tolist()


def book_recommendations(picked_ids, catalog, k, alpha):
    app_ratings = pd.DataFrame({
        "user_id": "app_user",
        "book_id": picked_ids,
        "rating": 5,
    })

    content_model = load_content_model()
    collaborative_model = load_collaborative_model()

    if collaborative_model is None:
        model = content_model
    else:
        model = HybridRecommender(content_model, collaborative_model, alpha=alpha)

    scores = model.score_user("app_user", app_ratings)
    catalog_by_id = catalog.set_index("book_id")
    scores = scores.loc[scores["book_id"].isin(catalog_by_id.index)]

    edition_keys = "title:" + catalog_by_id["title_key"]
    if "work_id" in catalog_by_id.columns:
        work_ids = catalog_by_id["work_id"].fillna("").astype(str).str.strip()
        edition_keys = ("work:" + work_ids).where(
            work_ids.ne(""), "book:" + catalog_by_id.index.to_series()
        )

    scores = filter_editions(scores, app_ratings["book_id"], edition_keys)
    return scores.head(k).reset_index(drop=True)


def similar_by_content(book_id, catalog, k=10):
    """The k books whose description and genres are closest to one book."""
    model = load_content_model()
    if book_id not in model.book_to_index:
        return pd.DataFrame(columns=["book_id", "title", "similarity"])

    row = model.tfidf_matrix[model.book_to_index[book_id]]
    scores = (model.tfidf_matrix @ row.T).toarray().ravel()
    similar = pd.DataFrame({
        "book_id": model.books["book_id"],
        "title": model.books["title"],
        "similarity": scores,
    })

    # Drop the book itself and its other editions, keep one edition per title.
    own_key = catalog.loc[catalog["book_id"] == book_id, "title_key"].iloc[0]
    similar["title_key"] = normalize_title(similar["title"])
    similar = similar[similar["title_key"] != own_key]
    similar = similar.sort_values("similarity", ascending=False)
    similar = similar.drop_duplicates(subset="title_key")
    return similar[["book_id", "title", "similarity"]].head(k).reset_index(drop=True)


@st.cache_resource
def tfidf_vocabulary():
    """The list of words TF-IDF uses, in column order."""
    return load_content_model().vectorizer.get_feature_names_out()


def explain_recommendations(rec_ids, picked_ids, num_words=3):
    """For each recommended book, find the picked book it is most similar to,
    and the words they share that count the most.

    TF-IDF rows are already scaled to length 1, so multiplying two rows gives
    their cosine similarity directly.

    Returns {rec_id: (picked_book_id, [shared words])}.
    """
    model = load_content_model()
    index = model.book_to_index
    picked = [b for b in picked_ids if b in index]
    recs = [b for b in rec_ids if b in index]
    if not picked or not recs:
        return {}

    picked_rows = model.tfidf_matrix[[index[b] for b in picked]]
    rec_rows = model.tfidf_matrix[[index[b] for b in recs]]

    # One row per recommendation, one column per picked book.
    similarity = (rec_rows @ picked_rows.T).toarray()
    vocabulary = tfidf_vocabulary()

    explanations = {}
    for i, rec_id in enumerate(recs):
        best = int(similarity[i].argmax())
        # Words that carry weight in both books: multiply their word weights.
        overlap = rec_rows[i].multiply(picked_rows[best]).toarray().ravel()
        # TF-IDF also stores two-word phrases. Keep single words only, so the
        # list doesn't repeat itself ("science fiction, science, fiction").
        words = []
        for j in overlap.argsort()[::-1]:
            if overlap[j] <= 0 or len(words) == num_words:
                break
            if " " not in vocabulary[j]:
                words.append(vocabulary[j])
        explanations[rec_id] = (picked[best], words)
    return explanations


# ---------------------------------------------------------------------------
# Pages (each one is filled in during a later step)
# ---------------------------------------------------------------------------

def show_recommendations(k, alpha):
    st.header("Get Recommendations")
    st.write("Pick a few graphic novels you liked, and we'll suggest what to read next.")

    catalog = load_catalog()
    titles = dict(zip(catalog["book_id"], catalog["title"]))

    # Restore picks when returning from Explore or another page.
    if "liked_books" not in st.session_state:
        st.session_state.liked_books = st.session_state.get("picked", [])[:MAX_PICKS]

    left, right = st.columns([1, 2], gap="large")

    with left:
        st.subheader("Books you liked")
        query = st.text_input(
            "Search by title",
            placeholder="e.g. Watchmen",
            help="Leave empty to see the most-rated books.",
        )
        matches = search_books(catalog, query)
        if query and not matches:
            st.caption("No titles match that search.")

        # Options = what you've already picked + the current search results.
        options = list(dict.fromkeys(matches + st.session_state.liked_books))
        picked = st.multiselect(
            f"Pick 1 to {MAX_PICKS} books",
            options=options,
            key="liked_books",
            format_func=lambda book_id: titles.get(book_id, book_id),
            max_selections=MAX_PICKS,
            on_change="ignore",
        )
        st.session_state.picked = list(picked)
        run_recommendations = st.button("Get recommendations")

    with right:
        st.subheader(f"Top {k} recommendations")
        if not picked:
            st.info("Pick at least one book on the left to get recommendations.")
            return

        request = (tuple(picked), k, alpha)
        if run_recommendations:
            with st.spinner("Finding recommendations..."):
                recs = book_recommendations(picked, catalog, k, alpha)
                explanations = {}
                if not recs.empty:
                    explanations = explain_recommendations(recs["book_id"].tolist(), picked)
            st.session_state["recommendation_result"] = (request, recs, explanations)

        result = st.session_state.get("recommendation_result")
        if result is None or result[0] != request:
            st.info("Click Get recommendations when your picks are ready.")
            return

        _, recs, explanations = result
        if recs.empty:
            st.warning("Couldn't find recommendations for those books. Try picking others.")
            return

        details = catalog.set_index("book_id")
        for rank, row in recs.iterrows():
            book = details.loc[row["book_id"]]
            with st.container(border=True):
                st.markdown(f"**{rank + 1}. {book['title']}**")

                if row["book_id"] in explanations:
                    source_id, words = explanations[row["book_id"]]
                    reason = f"Because you liked *{titles.get(source_id, source_id)}*"
                    if words:
                        reason += f" — shared words: {', '.join(words)}"
                    st.markdown(reason)

                shelves = shelf_list(book["genre_shelves"])
                if shelves:
                    st.caption(" · ".join(shelves))

                if "hybrid_score" in recs.columns:
                    st.caption(f"Hybrid score: {row['hybrid_score']:.2f}")
                else:
                    st.caption(f"Content match: {row['content_score']:.2f}")

                description = str(book.get("description") or "").strip()
                if description:
                    with st.expander("Description"):
                        st.write(description)


def show_explore():
    st.header("Explore a Book")
    st.write("Pick any book to see its details and the books most similar to it.")

    catalog = load_catalog()
    titles = dict(zip(catalog["book_id"], catalog["title"]))

    query = st.text_input(
        "Search by title",
        placeholder="e.g. Saga",
        key="explore_query",
        help="Leave empty to see the most-rated books.",
    )
    matches = search_books(catalog, query)
    if not matches:
        st.caption("No titles match that search.")
        return

    book_id = st.selectbox(
        "Book",
        options=matches,
        format_func=lambda b: titles.get(b, b),
        key="explore_book",
    )
    book = catalog.set_index("book_id").loc[book_id]

    # --- The book itself ---------------------------------------------------
    with st.container(border=True):
        st.subheader(book["title"])
        shelves = shelf_list(book["genre_shelves"], limit=6)
        if shelves:
            st.caption(" · ".join(shelves))

        col1, col2, col3 = st.columns(3)
        col1.metric("Ratings", f"{book['num_ratings']:,}")
        col2.metric("Liked (4–5 stars)", f"{book['num_likes']:,}")
        average = book["avg_rating"]
        col3.metric("Average rating", "–" if pd.isna(average) else f"{average:.2f}")

        description = str(book.get("description") or "").strip()
        st.write(description if description else "_No description available._")

        saved_picks = st.session_state.get("picked", [])
        already_picked = book_id in saved_picks
        if st.button("Add to my picks", disabled=already_picked or len(saved_picks) >= MAX_PICKS):
            st.session_state.setdefault("picked", []).append(book_id)
            st.rerun()
        if already_picked:
            st.caption("This book is in your picks on the Get Recommendations page.")
        elif len(saved_picks) >= MAX_PICKS:
            st.caption(f"You can save up to {MAX_PICKS} books in your picks.")

    # --- Similar books, two ways --------------------------------------------
    by_readers, by_content = st.columns(2, gap="large")

    with by_readers:
        st.subheader("Similar by readers")
        st.caption("Books liked by the same readers.")

        model = load_collaborative_model()
        if model is None:
            st.info("Load the processed Goodreads ratings to see these matches.")
        else:
            similar = model.similar_books(book_id, top_n=50)
            similar = similar.merge(
                catalog[["book_id", "title", "title_key"]], on="book_id"
            )
            similar = similar.loc[similar["title_key"] != book["title_key"]]
            similar = similar.drop_duplicates("title_key").head(10).reset_index(drop=True)

            if similar.empty:
                st.write("_No reader-based matches for this book._")

            for rank, row in similar.iterrows():
                st.markdown(f"{rank + 1}. {row['title']} — {row['similarity']:.2f}")

    with by_content:
        st.subheader("Similar by content")
        st.caption("Books with the closest descriptions and genres (TF-IDF).")
        similar = similar_by_content(book_id, catalog)
        if similar.empty:
            st.write("_This book has no description or genres to compare._")
        for rank, row in similar.iterrows():
            st.markdown(f"{rank + 1}. {row['title']} — {row['similarity']:.2f}")


def most_liked_titles(catalog, n=15):
    """Titles with the most 4-5 star ratings, adding up all editions."""
    liked = catalog[catalog["num_likes"] > 0].sort_values("num_ratings", ascending=False)
    grouped = liked.groupby("title_key", sort=False).agg(
        title=("title", "first"),          # name of the most-rated edition
        likes=("num_likes", "sum"),
        ratings=("num_ratings", "sum"),
    )
    return grouped.sort_values("likes", ascending=False).head(n).reset_index(drop=True)


def show_overview(books, ratings):
    st.header("Data Overview")

    liked_share = (ratings["rating"] >= 4).mean() if len(ratings) else 0
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Books", f"{len(books):,}")
    col2.metric("Readers", f"{ratings['user_id'].nunique():,}")
    col3.metric("Ratings (1–5 stars)", f"{len(ratings):,}")
    col4.metric("Counted as liked (4–5)", f"{liked_share:.0%}")

    catalog = load_catalog()
    color = chart_color()
    top = most_liked_titles(catalog)

    star_counts = (
        ratings["rating"].value_counts().reindex(range(1, 6), fill_value=0)
    )
    star_share = star_counts / max(star_counts.sum(), 1)

    left, right = st.columns([2, 1], gap="large")

    # --- Most-liked books (horizontal bars) --------------------------------
    with left:
        st.subheader(f"{len(top)} most-liked books")
        st.caption("Number of 4–5 star ratings, all editions combined.")
        fig = go.Figure(go.Bar(
            x=top["likes"],
            y=[short_title(t) for t in top["title"]],
            orientation="h",
            marker=dict(color=color, cornerradius=4),
            customdata=top[["title", "ratings"]],
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Liked: %{x:,}<br>All ratings: %{customdata[1]:,}<extra></extra>"
            ),
        ))
        fig.update_yaxes(autorange="reversed")       # biggest at the top
        fig.update_xaxes(title_text="4–5 star ratings")
        fig.update_layout(
            height=60 + 28 * max(len(top), 1),
            bargap=0.3,
            margin=dict(l=8, r=10, t=10, b=10),
            showlegend=False,
        )
        st.plotly_chart(fig)

    # --- Spread of star ratings (columns) ----------------------------------
    with right:
        st.subheader("Star ratings")
        st.caption("How readers rated books, 1 to 5 stars.")
        fig = go.Figure(go.Bar(
            x=list(range(1, 6)),
            y=star_counts.values,
            marker=dict(color=color, cornerradius=4),
            customdata=star_share.values,
            hovertemplate=(
                "%{x} stars<br>Ratings: %{y:,}<br>Share: %{customdata:.1%}"
                "<extra></extra>"
            ),
        ))
        # Mark where "liked" starts instead of using a second color.
        fig.add_vline(x=3.5, line_dash="dash", line_width=1, opacity=0.6)
        fig.add_annotation(
            x=3.5, y=1, yref="paper", text="Counted as liked →",
            showarrow=False, xanchor="left", yanchor="top", xshift=6,
        )
        fig.update_xaxes(
            tickvals=list(range(1, 6)),
            ticktext=[f"{s} ★" for s in range(1, 6)],
        )
        fig.update_yaxes(title_text="Ratings")
        fig.update_layout(
            height=60 + 28 * 15,
            bargap=0.65,
            margin=dict(l=8, r=10, t=10, b=10),
            showlegend=False,
        )
        st.plotly_chart(fig)

    # --- Same numbers as tables ---------------------------------------------
    with st.expander("Show the numbers as tables"):
        table_left, table_right = st.columns([2, 1], gap="large")
        table_left.dataframe(
            top.rename(columns={
                "title": "Title", "likes": "4–5 star ratings", "ratings": "All ratings",
            }),
            hide_index=True,
        )
        table_right.dataframe(
            pd.DataFrame({
                "Stars": range(1, 6),
                "Ratings": star_counts.values,
                "Share": [f"{s:.1%}" for s in star_share.values],
            }),
            hide_index=True,
        )


def run_test_with_progress(alpha, reader_limit):
    progress_bar = st.progress(0, text="Starting held-out evaluation")
    started_at = perf_counter()
    scoring_started_at = None
    last_update = None

    def update_progress(fraction, stage, scoring_fraction):
        nonlocal scoring_started_at, last_update
        percent = int(fraction * 100)
        if (percent, stage) == last_update:
            return
        last_update = (percent, stage)

        now = perf_counter()
        elapsed = int(now - started_at)
        text = f"{stage} · {elapsed // 60}m {elapsed % 60:02d}s elapsed"
        if scoring_fraction is not None and scoring_started_at is None:
            scoring_started_at = now

        if percent < 100:
            if scoring_fraction:
                remaining = round((now - scoring_started_at) * (1 - scoring_fraction) / scoring_fraction)
                text += f" · About {remaining // 60}m {remaining % 60:02d}s left"
            else:
                text += " · Estimating time left"

        progress_bar.progress(percent, text=text)

    return evaluate_test(
        alpha=alpha, reader_limit=reader_limit, speedup=3,
        on_progress=update_progress,
        content_model_loader=load_content_model,
        collaborative_model_loader=load_collaborative_model,
    )


def show_compare(alpha=0.5):
    st.header("Compare Methods")

    required_files = ["books.parquet", "train.parquet", "validation.parquet", "test.parquet"]
    if not all((PROCESSED_DIR / name).exists() for name in required_files):
        st.info("Load the processed Goodreads data to run the held-out evaluation.")
        return

    reader_limit = st.number_input(
        "Readers to sample", min_value=1, value=50, step=50
    )

    if st.button("Run held-out evaluation"):
        st.session_state["test_summaries"] = run_test_with_progress(alpha, reader_limit)

    summaries = st.session_state.get("test_summaries")
    if summaries:
        st.dataframe(pd.DataFrame(summaries).round(4), hide_index=True)


# ---------------------------------------------------------------------------
# Sidebar and page routing
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(page_title="What Should I Read Next?", layout="wide")

    st.sidebar.title("What Should I Read Next?")
    page = st.sidebar.radio("Menu", PAGES)
    if page != "Get Recommendations" and "liked_books" in st.session_state:
        st.session_state.picked = list(st.session_state.liked_books)

    st.sidebar.divider()
    st.sidebar.subheader("Settings")
    k = st.sidebar.slider("Number of recommendations (K)", 5, 20, 10)
    alpha = 0.5

    st.sidebar.divider()
    if using_full_data():
        st.sidebar.caption("Data: Goodreads Comics & Graphic")
    else:
        st.sidebar.caption("Data: sample files (15 fictional books)")

    if page == "Get Recommendations":
        show_recommendations(k, alpha)
    elif page == "Explore a Book":
        show_explore()
    elif page == "Data Overview":
        show_overview(load_books(), load_ratings())
    else:
        show_compare(alpha)


if __name__ == "__main__":
    main()
