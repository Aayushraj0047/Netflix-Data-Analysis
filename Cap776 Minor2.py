import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# 1. Load dataset & check null values (Pandas)
# ---------------------------------------------------------
df = pd.read_csv("12621579.csv")

print("Shape:", df.shape)
print("\nNull values:\n", df.isnull().sum())
print("\nDuplicate rows:", df.duplicated().sum())


# ---------------------------------------------------------
# 2. Data preprocessing (Pandas)
# ---------------------------------------------------------
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
df["date_added"] = pd.to_datetime(df["date_added"], errors="coerce")
df["duration_num"] = df["duration"].str.extract(r"(\d+)").astype(float)

movies = df[df["type"] == "Movie"].copy()
shows = df[df["type"] == "TV Show"].copy()

print("\nCounts by type:\n", df["type"].value_counts())


# ---------------------------------------------------------
# 3. Creating & analyzing arrays (NumPy)
# ---------------------------------------------------------
years_arr = df["release_year"].to_numpy()
movie_mins_arr = movies["duration_num"].dropna().to_numpy()
seasons_arr = shows["duration_num"].dropna().to_numpy()

print("\nRelease year -> mean:", round(np.mean(years_arr), 2),
      "median:", np.median(years_arr),
      "min:", np.min(years_arr),
      "max:", np.max(years_arr))

print("Movie runtime (mins) -> mean:", round(np.mean(movie_mins_arr), 2),
      "median:", np.median(movie_mins_arr))

print("TV show seasons -> mean:", round(np.mean(seasons_arr), 2),
      "max:", int(np.max(seasons_arr)))


# ---------------------------------------------------------
# 4. Visualization using Matplotlib only
# ---------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(13, 9))

# Plot 1: Movies vs TV Shows
counts_type = df["type"].value_counts()
axes[0, 0].bar(counts_type.index, counts_type.values, color=["crimson", "slategray"])
axes[0, 0].set_title("Movies vs TV Shows")
axes[0, 0].set_xlabel("Type")
axes[0, 0].set_ylabel("Count")
axes[0, 0].grid(axis="y", linestyle="--", alpha=0.5)

# Plot 2: Releases per year (2005 - 2021)
per_year = df[df["release_year"] >= 2005]["release_year"].value_counts().sort_index()
axes[0, 1].plot(per_year.index, per_year.values, marker="o", color="darkred")
axes[0, 1].set_title("Releases Per Year (2005 - 2021)")
axes[0, 1].set_xlabel("Release Year")
axes[0, 1].set_ylabel("Titles")
axes[0, 1].tick_params(axis="x", rotation=45)
axes[0, 1].grid(True, linestyle="--", alpha=0.5)

# Plot 3: Movie duration histogram
axes[1, 0].hist(movie_mins_arr, bins=20, color="steelblue", edgecolor="white")
axes[1, 0].set_title("Movie Duration (Minutes)")
axes[1, 0].set_xlabel("Minutes")
axes[1, 0].set_ylabel("Movies")
axes[1, 0].grid(axis="y", linestyle="--", alpha=0.5)

# Plot 4: Top 8 ratings
top_8_ratings = df["rating"].value_counts().head(8)
axes[1, 1].barh(top_8_ratings.index[::-1], top_8_ratings.values[::-1], color="teal")
axes[1, 1].set_title("Top 8 Ratings")
axes[1, 1].set_xlabel("Titles")
axes[1, 1].set_ylabel("Rating")
axes[1, 1].grid(axis="x", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig("netflix_matplotlib_only.png", dpi=150)
plt.show()