import re
import gzip
import json
from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

EXCLUDED_SHELVES = {
    "to-read", "currently-reading", "read", "favorites", "favourite",
    "favorite-books", "owned", "owned-books", "books-i-own", "next-to-read",
    "my-books", "my-library", "library", "library-books", "ebook", "e-book",
    "e-books", "kindle", "kindle-unlimited", "audiobook", "audiobooks",
    "default", "to-buy", "want", "want-to-read", "borrowed", "wishlist",
    "giveaway", "giveaways", "netgalley", "dnf", "unfinished", "series",
    "all", "on-my-bookshelf", "inmycollection", "read-online", "digital",
}

YEAR_SHELF_RE = re.compile(
    r"^(read-in-|books-?read-?in-|finished-in-|added-in-)?\d{4}(-reads|-reading-challenge)?$"
)

def find_raw_file(stem):
    for suffix in (".json.gz", ".json"):
        path = RAW_DIR / f"{stem}{suffix}"
        if path.is_file():
            return path

    raise FileNotFoundError(
        f"Expected {stem}.json.gz or {stem}.json in {RAW_DIR}"
    )

def read_json_lines(path):
    opener = gzip.open if str(path).endswith(".gz") else open

    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)

def _clean_shelves(popular_shelves, min_count=2, max_shelves=20):
    """Keep informative genre shelves and drop personal/boilerplate tags."""
    cleaned = []
    fallback = []

    for shelf in popular_shelves:
        name = str(shelf.get("name", "")).strip().lower()
        if not name or name in EXCLUDED_SHELVES or YEAR_SHELF_RE.match(name):
            continue

        try:
            count = int(shelf.get("count", 0))
        except (TypeError, ValueError):
            count = 0

        if count >= min_count:
            cleaned.append(name)
        elif count >= 1:
            fallback.append(name)

        if len(cleaned) >= max_shelves:
            break

    # If a niche book only has count==1 shelves, fall back to those instead of empty.
    return cleaned if cleaned else fallback[:max_shelves]

def load_books(path):
    books = []

    for record in read_json_lines(path):
        authors = [
            str(a["author_id"])
            for a in record.get("authors", [])
            if isinstance(a, dict) and a.get("author_id")
        ]

        series = [
            str(s)
            for s in record.get("series", [])
            if s
        ]

        books.append({
            "book_id": str(record["book_id"]),
            "work_id": str(record.get("work_id", "") or ""),
            "title": record.get("title", "") or "",
            "description": record.get("description", "") or "",
            "genre_shelves": _clean_shelves(record.get("popular_shelves", [])),
            "authors": authors,
            "series": series,
            "publisher": (record.get("publisher", "") or "").strip(),
            "language_code": (record.get("language_code", "") or "").strip().lower(),
        })

    return pd.DataFrame(books)


def load_ratings(path):
    chunks = []
    records = []

    def clean_chunk(records):
        df = pd.DataFrame(
            records,
            columns=["user_id", "book_id", "rating", "timestamp"]
        )

        df["timestamp"] = pd.to_datetime(
            df["timestamp"],
            format="%a %b %d %H:%M:%S %z %Y",
            errors="coerce",
            utc=True
        )

        df = df.dropna(subset=["timestamp"])
        df["user_id"] = df["user_id"].astype("string[pyarrow]")
        df["book_id"] = df["book_id"].astype("string[pyarrow]")
        df["rating"] = df["rating"].astype("int8")
        df["liked"] = df["rating"] >= 4

        return df

    for record in read_json_lines(path):
        rating = record.get("rating", 0)

        if not 1 <= rating <= 5:
            continue

        records.append((
            str(record["user_id"]),
            str(record["book_id"]),
            rating,
            record.get("date_updated")
        ))

        if len(records) >= 100000:
            chunks.append(clean_chunk(records))
            records = []

    if records:
        chunks.append(clean_chunk(records))

    return pd.concat(chunks, ignore_index=True)


def split_ratings(ratings):
    validation_start = pd.Timestamp("2016-03-01", tz="UTC")
    test_start = pd.Timestamp("2017-01-01", tz="UTC")

    train = ratings[ratings["timestamp"] < validation_start]

    validation = ratings[
        (ratings["timestamp"] >= validation_start) &
        (ratings["timestamp"] < test_start)
    ]

    test = ratings[ratings["timestamp"] >= test_start]

    return train, validation, test


def filter_cf(train, min_user_ratings=5, min_book_ratings=5):
    filtered = train.copy()

    while True:
        previous_size = len(filtered)

        user_counts = filtered["user_id"].value_counts()
        book_counts = filtered["book_id"].value_counts()

        valid_users = user_counts[
            user_counts >= min_user_ratings
        ].index

        valid_books = book_counts[
            book_counts >= min_book_ratings
        ].index

        filtered = filtered[
            filtered["user_id"].isin(valid_users) &
            filtered["book_id"].isin(valid_books)
        ]

        if len(filtered) == previous_size:
            break

    return filtered


if __name__ == "__main__":
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading books...")

    books = load_books(find_raw_file("goodreads_books_comics_graphic"))

    print("Loading ratings...")

    ratings = load_ratings(find_raw_file("goodreads_interactions_comics_graphic"))

    print("\nDataset Summary")
    print("Books:", len(books))
    print("Ratings:", len(ratings))
    print("Users:", ratings["user_id"].nunique())
    print("Liked ratings:", ratings["liked"].sum())
    print("Earliest date:", ratings["timestamp"].min())
    print("Latest date:", ratings["timestamp"].max())

    books.to_parquet(
        PROCESSED_DIR / "books.parquet", index=False
    )

    ratings.to_parquet(
        PROCESSED_DIR / "ratings.parquet", index=False
    )


    print("\nSplitting ratings...")

    train, validation, test = split_ratings(ratings)

    train_cf = filter_cf(train)

    datasets = {
        "train": train,
        "validation": validation,
        "test": test,
        "train_cf": train_cf
    }

    for name, df in datasets.items():
        df.to_parquet(
            PROCESSED_DIR / f"{name}.parquet",
            index=False
        )

        print(f"\n{name}:")
        print("Ratings:", len(df))
        print("Users:", df["user_id"].nunique())
        print("Books:", df["book_id"].nunique())
        print(f"Percentage: {len(df) / len(ratings):.2%}")

    assert len(train) + len(validation) + len(test) == len(ratings)
    assert train["timestamp"].max() < validation["timestamp"].min()
    assert validation["timestamp"].max() < test["timestamp"].min()

    print("\nData preprocessing completed!")

    print("\nData cleaning completed!")
