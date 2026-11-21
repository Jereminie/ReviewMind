import pandas as pd

df = pd.read_csv("cine21_reviews.csv")

print(len(df))
print(df["rating"].value_counts().sort_index())
print(df["movie_id"].value_counts())

negative_reviews = df[df["rating"] <= 4]

print(
    negative_reviews[["rating", "review"]]
    .sample(min(15, len(negative_reviews)), random_state = 42)
    .to_string(index = False)
)