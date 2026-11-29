# What Should I Read Next? A Hybrid Book Recommender Using Goodreads Data

**CS 43105 Data Mining Techniques · Team Alpha**

Ravia Bhullar, Daman Singh, Mololuwa Foluso, Nathan Yoak, and Loy Ngo

## 1. Introduction

This project builds a system that recommends what to read next. A reader gives it a few books they liked and it returns a ranked list of books they are likely to enjoy, learned from real Goodreads ratings.

Readers today have far more books available than they could ever browse. The public UCSD Goodreads dataset alone lists over 2.3 million books. Bestseller lists and store displays show everyone the same handful of books. This makes it so that most books never reach their intended audience unless readers stumble upon them or hear about them through social media or a friend.

We focus on comics and graphic novels. The category is full of long running series, recurring creators and distinct art styles. Readers often find new titles through word of mouth, which makes it a good fit for a system that learns from what similar readers enjoyed.

### Real applications

- Online bookstores and reading apps: "readers who liked this also liked" shelves on each book page.
- Public and school libraries: suggesting the next graphic novel from the catalog, including new arrivals that nobody has checked out yet.
- Comic shops and publishers: seeing which titles are read together, which helps plan displays and bundles.
- Individual readers: finding books beyond the bestseller list that match their own taste.

## 2. Project Description

We will build a hybrid book recommender on the Comics & Graphic subset of the UCSD Goodreads dataset, which has 89,411 books and about 7.3 million user book interactions. It blends two methods, tests them against a simple baseline, and presents the results in an interactive web app.

### Pipeline

1. **Load and clean.** Keep rated interactions, treat 4–5 stars as "liked."
2. **Split data into 3 time windows.** Training window, validation window and test window. Then for collaborative filtering only, drop users and books with too few ratings in the training window.
3. **Collaborative filtering.** Recommend books that readers with similar taste liked.
4. **Content-based filtering.** Recommend books whose descriptions and genre shelves match the reader's favorites.
5. **Hybrid.** Blend the two scores with a tunable weight.
6. **Evaluate.** Compare all methods against a most popular baseline using precision, recall and F-measure.
7. **App.** A Streamlit interface where a user picks books they liked and gets explained recommendations.

### Challenges and technical contributions

- **Sparse data.** Each reader rates a tiny fraction of the catalog. We filter out very sparse users and books for the collaborative model, and keep only each book's closest neighbors to cut down on computation and unnecessary data.
- **New books.** A book with no ratings is invisible to collaborative filtering. The content model can still recommend it from its description.
- **Popularity bias.** A few famous series dominate the ratings. We report how popular our recommended books are, so we can see whether the system only repeats bestsellers.
- **Trustworthy evaluation.** We use a time-based split with a separate validation window for tuning, and compare every method against the same baseline.

The individual techniques are established ones. Our contribution is combining them into one hybrid system and making it usable through an interactive tool.

### Workload distribution

Roles will be claimed by team members. Each role builds one part of the system and writes the matching report section.

| Role | Responsibilities | Report sections | Member |
| --- | --- | --- | --- |
| 1. Data | Download, clean and filter the data. Build the time-based train/validation/test split. | Data encoding (Sec. 5), dataset description (Sec. 7) | Loy Ngo |
| 2. Collaborative filtering | Finds books liked by the same readers, keeping each book's closest matches | Collaborative filtering technique and pseudocode (Sec. 5) | Mololuwa Foluso |
| 3. Content-based | Matches books by the words in their descriptions and genres (TF-IDF) | Content-based technique (Sec. 5) | Ravia Bhullar |
| 4. Evaluation + hybrid | Metrics, baselines, tuning the hybrid weight α | Experimental Evaluation (Sec. 7) | Nathan Yoak |
| 5. App | Streamlit interface that connects all parts | Visual Applications (Sec. 6) | Daman Singh |

## 3. Background

Our design draws on the recommender-systems survey this team completed earlier in the semester. The papers below shaped specific choices in the project.

### Related papers

- **Recommendation approaches.** Ko et al. [1] group recommenders into content-based, collaborative and hybrid methods, and show hybrids are used to cover for each method's weaknesses. Sarwar et al. [2] introduced item-based collaborative filtering, which compares books with each other instead of comparing users. Our collaborative model is based on this approach.
- **Data challenges.** Roy and Dutta [3] point out two common problems: most users rate very few items, and new users or items have no history yet (the "cold start" problem), which our filtering and content model address. Wang et al. [4] show that indirect signals, like clicks or adding a book to a shelf, don't always mean someone liked it. That is why we only count actual 4–5 star ratings as "liked."
- **Bias and evaluation.** Chen et al. [5] describe the kinds of bias in recommender data, including popularity bias, where popular items get recommended far more than others. Wei et al. [6] show this can be reduced without hurting accuracy. Ji et al. [7] found that about 82% of the papers they checked tested their systems in a way that let "future" data leak into training, and Bellogín and Said [8] show that small, unreported testing choices can change the results. We follow both by using a time-based split and documenting every step.
- **Dataset.** Wan and McAuley [9] collected the Goodreads dataset from public user shelves, with ratings, dates, book descriptions and genre labels.

### Software tools

| Tool | Purpose |
| --- | --- |
| Python 3 | Main programming language |
| pandas, NumPy | Loading, cleaning and numeric work |
| SciPy (sparse matrices) | Storing the user-book rating matrix efficiently |
| scikit-learn | TF-IDF vectors, cosine similarity, nearest-neighbor search |
| Streamlit | Interactive web app |
| Plotly | Charts inside the app |
| Parquet (pyarrow) | Fast storage of the cleaned data shared across the team |
| Jupyter, VS Code | Development and experiments |
| Git, GitHub, GitHub Projects | Version control and task tracking |

**Required hardware.** A standard laptop with at least 8 GB of RAM (16 GB is more comfortable) and a few GB of free disk space. No GPU is needed.

### Programming skills

- Python with pandas for data processing
- Basic linear algebra: vectors and cosine similarity
- Working with sparse matrices
- Basic text processing (tokenizing, stop words, TF-IDF)
- Building a web interface with Streamlit
- Team collaboration with Git and GitHub

## 4. Problem Definition

Our goal: given a few books a reader liked, recommend 10 books they haven't read yet that they are likely to enjoy.

### Formal definition

The data is a list of ratings. Each rating says that user `u` gave book `b` a score `r` (1 to 5 stars) on date `t`.

- `U = {u₁, u₂, …}` (all users)
- `B = {b₁, b₂, …}` (all books)
- `D = {(u, b, r, t)}` (all ratings)

We count a rating of 4 or 5 stars as "liked." Goodreads stores a 0 when someone shelved a book without rating it, so we leave those out. For the collaborative model only, we also remove users and books with very few ratings in the training window. The exact cutoff `k` will be decided once we look at the data.

`Liked = {(u, b, t) : (u, b, r, t) ∈ D and r ≥ 4}`

To test the system fairly, we pick two cutoff dates, `τ_val` and `τ`. Ratings before `τ_val` are used to train the system, ratings between `τ_val` and `τ` are used to tune it, and ratings after `τ` are used to test it. This way the system never gets to see the "future." For each user `u`:

**Tuning α (validation)**

- `I_u^val` = the books `u` liked before `τ_val` (what the system is given)
- `G_u^val` = the new books `u` liked between `τ_val` and `τ` (what we hope it recommends)

**Final results (test)**

- `I_u^test` = the books `u` liked before `τ`
- `G_u^test` = the new books `u` liked after `τ`

**Task.** For each user, give every book they haven't rated a score `s(u, b)`, then return the 10 highest-scoring books as their recommendation list.

### How we measure success

We check the top 10 recommendations (`K = 10`) against `G_u^val` when tuning `α` and against `G_u^test` for the final results, and average the results over all users in that window.

- Precision at K = (recommended books the user liked) ÷ K
- Recall at K = (recommended books the user liked) ÷ (all new books the user liked)
- F-measure at K = 2 × precision × recall ÷ (precision + recall)

For example, if 3 of our 10 recommendations are books the user went on to like, and they liked 6 new books in total, precision is 3/10 = 0.3 and recall is 3/6 = 0.5.

### Challenges

- **Lots of gaps.** Most readers rate only a small number of books, so most user book pairs have no rating at all.
- **Size.** Comparing every one of the 89,411 books with every other book means about 4 billion pairs, which is too slow without shortcuts.
- **New books.** A book with no ratings yet can't be recommended based on other readers.
- **Popular books take over.** A few famous series get most of the ratings and could crowd out everything else.
- **Picking the cutoff dates and filter.** They need to leave enough users to test on.

### Our approach (summary)

We combine two scores into one:

`s(u, b) = α × (collaborative score) + (1 − α) × (content score)`

- **Collaborative score.** How often readers who liked `u`'s books also liked book `b`.
- **Content score.** How similar book `b`'s description and genres are to the books `u` liked.
- **α** is a number between 0 and 1 that sets how much we trust each score. We will try several values on the validation window, keep the one that works best, then report results on the test window once.
- **Baseline to beat.** Recommend to everyone the 10 books with the most 4–5 stars before the window being scored, skipping any the user has already rated.

## References

1. Hyeyoung Ko, Suyeon Lee, Yoonseo Park, and Anna Choi. A survey of recommendation systems: Recommendation models, techniques, and application fields. In Electronics, Vol. 11, No. 1, Article 141, 2022.
2. Badrul Sarwar, George Karypis, Joseph Konstan, and John Riedl. Item-based collaborative filtering recommendation algorithms. In Proceedings of the 10th International Conference on World Wide Web (WWW), pages 285-295, 2001.
3. Deepjyoti Roy and Mala Dutta. A systematic review and research perspective on recommender systems. In Journal of Big Data, Vol. 9, Article 59, 2022.
4. Wenjie Wang, Fuli Feng, Xiangnan He, Liqiang Nie, and Tat-Seng Chua. Denoising implicit feedback for recommendation. In Proceedings of the 14th ACM International Conference on Web Search and Data Mining (WSDM), pages 373-381, 2021.
5. Jiawei Chen, Hande Dong, Xiang Wang, Fuli Feng, Meng Wang, and Xiangnan He. Bias and debias in recommender system: A survey and future directions. In ACM Transactions on Information Systems, Vol. 41, No. 3, pages 1-39, 2023.
6. Tianxin Wei, Fuli Feng, Jiawei Chen, Ziwei Wu, Jinfeng Yi, and Xiangnan He. Model-agnostic counterfactual reasoning for eliminating popularity bias in recommender system. In Proceedings of the 27th ACM SIGKDD Conference on Knowledge Discovery and Data Mining, pages 1791-1800, 2021.
7. Yitong Ji, Aixin Sun, Jie Zhang, and Chenliang Li. A critical study on data leakage in recommender system offline evaluation. In ACM Transactions on Information Systems, Vol. 41, No. 3, Article 75, 2023.
8. Alejandro Bellogín and Alan Said. Improving accountability in recommender systems research through reproducibility. In User Modeling and User-Adapted Interaction, Vol. 31, pages 941-977, 2021.
9. Mengting Wan and Julian McAuley. Item recommendation on monotonic behavior chains. In Proceedings of the 12th ACM Conference on Recommender Systems (RecSys), pages 86-94, 2018.
