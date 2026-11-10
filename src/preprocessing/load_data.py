from datasets import load_dataset

dataset = load_dataset(
    "leey4n/KR3",
    split = "train"
)

print("데이터 개수: ", len(dataset))
print("컬럼: ", dataset.column_names)

df = dataset.to_pandas()

df = df.drop(
    columns=["__index_level_0__"],
    errors="ignore"
    )

df = df[df["Rating"] != 2].copy()

df = df.rename(columns = {
    "Review": "text",
    "Rating": "label"
})

df = df.reset_index(drop=True)

print("정리 후 데이터 개수: ", len(df))
print(df.head())
print("\n라벨별 데이터 개수")
print(df["label"].value_counts().sort_index())