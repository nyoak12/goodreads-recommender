import pandas as pd

# TODO: Load the Comics & Graphic books and interactions as JSON Lines.
#       Accept both extracted .json files and compressed .json.gz files.
# TODO: Check the available dates and choose a timestamp field for the split.
# TODO: Drop 0-star shelf entries. Keep 1–5 stars and mark 4–5 as likes.
# TODO: Split ratings into chronological training, validation, and test windows.
# TODO: Share the cleaned data as Parquet using pandas and the PyArrow engine.