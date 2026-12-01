"""
Streamlit app for the Graphic Novel Recommender (Team Alpha).

Run from the project root:
    streamlit run app.py

The app uses the processed Goodreads files in data/processed/ when they
exist, and falls back to the small sample files in data/sample/ otherwise.
"""

from pathlib import Path

import pandas as pd
import streamlit as st

SAMPLE_DIR = Path("data/sample")
PROCESSED_DIR = Path("data/processed")

PAGES = [
    "Get Recommendations",
    "Explore a Book",
    "Data Overview",
    "Compare Methods",
]

st.set_page_config(page_title="What Should I Read Next?", layout="wide")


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


# ---------------------------------------------------------------------------
# Pages (each one is filled in during a later step)
# ---------------------------------------------------------------------------

def show_recommendations(books, k, alpha):
    st.header("Get Recommendations")
    st.write("Pick a few graphic novels you liked, and we'll suggest what to read next.")
    st.info("Coming next: book picker and top-K recommendations.")


def show_explore(books):
    st.header("Explore a Book")
    st.write("Pick any book to see its details and the books most similar to it.")
    st.info("Coming soon: similar books by readers and by content, side by side.")


def show_overview(books, ratings):
    st.header("Data Overview")
    col1, col2, col3 = st.columns(3)
    col1.metric("Books", f"{len(books):,}")
    col2.metric("Readers", f"{ratings['user_id'].nunique():,}")
    col3.metric("Ratings (1-5 stars)", f"{len(ratings):,}")
    st.info("Coming soon: most-liked books and the spread of star ratings.")


def show_compare():
    st.header("Compare Methods")
    st.write(
        "Precision, recall and F-measure at 10 for the popularity baseline, "
        "collaborative filtering, content-based and hybrid methods."
    )
    st.info("Coming soon: results appear here once the evaluation has been run.")


# ---------------------------------------------------------------------------
# Sidebar and page routing
# ---------------------------------------------------------------------------

def main():
    books = load_books()
    ratings = load_ratings()

    st.sidebar.title("What Should I Read Next?")
    page = st.sidebar.radio("Menu", PAGES)

    st.sidebar.divider()
    st.sidebar.subheader("Settings")
    k = st.sidebar.slider("Number of recommendations (K)", 5, 20, 10)
    alpha = st.sidebar.slider(
        "Blend (α)",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.25,
        help="0 = only book content, 1 = only similar readers.",
        disabled=True,  # Turned on once collaborative filtering is merged.
    )
    st.sidebar.caption("The blend slider unlocks when collaborative filtering is ready.")

    st.sidebar.divider()
    if using_full_data():
        st.sidebar.caption("Data: Goodreads Comics & Graphic")
    else:
        st.sidebar.caption("Data: sample files (15 fictional books)")

    if page == "Get Recommendations":
        show_recommendations(books, k, alpha)
    elif page == "Explore a Book":
        show_explore(books)
    elif page == "Data Overview":
        show_overview(books, ratings)
    else:
        show_compare()


main()