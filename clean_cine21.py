import pandas as pd

df = pd.read_csv("cine21_reviews.csv")

# print(len(df))
# print(df["rating"].value_counts().sort_index())
# print(df["movie_id"].value_counts())

negative_reviews = df[df["rating"] <= 4]

# 리뷰 결측치 제거
df = df.dropna(subset = ["review"])

# 동일 영화 내 중복된 리뷰 제거
df = df.drop_duplicates(subset=["movie_id", "review"])

empty_reviews = df[
    df["review"].str.strip() == ""
]

cine21_eval = df.copy()
cine21_eval = cine21_eval[~cine21_eval["rating"].between(5, 6)]

cine21_eval.loc[cine21_eval["rating"] >= 7, "label"] = 1
cine21_eval.loc[cine21_eval["rating"] <= 4, "label"] = 0

cine21_eval["label"] = cine21_eval["label"].astype(int)

cine21_eval.to_csv(
    "cine21_eval.csv",
    index = False,
    encoding = "utf-8-sig"
)

# print(cine21_eval["label"].value_counts())
# print(pd.crosstab(cine21_eval["rating"], cine21_eval["label"]))

# print("최종 데이터: ", len(cine21_eval))
# print(cine21_eval["rating"].value_counts().sort_index())
# print("5~6점 리뷰: ", cine21_eval["rating"].between(5, 6).sum())

# print("정제 후 데이터: ", len(df))
# print("중복된 리뷰: ", df["review"].duplicated().sum())
# print("동일 영화 내 중복 리뷰: ", df.duplicated(subset=["movie_id", "review"]).sum())

# print("최저 평점: ", df["rating"].min())
# print("최대 평점: ", df["rating"].max())

# print("평점 범위 밖 데이터: ", 
#       len(df[~df["rating"].between(1, 10)]))

# print("빈 문자열 리뷰: ", len(empty_reviews))

# print("전체 데이터: ", len(df))
# print("결측 리뷰: ", df["review"].isna().sum())
# print("결측 평점: ", df["rating"].isna().sum())
# print("결측 영화 ID: ", df["movie_id"].isna().sum())
# print(
#     negative_reviews[["rating", "review"]]
#     .sample(min(15, len(negative_reviews)), random_state = 42)
#     .to_string(index = False)
# )