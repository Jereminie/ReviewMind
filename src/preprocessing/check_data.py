import pandas as pd

train_data = pd.read_csv(
    "data/raw/ratings_train.txt",
    sep = "\t"
)

test_data = pd.read_csv(
    "data/raw/ratings_test.txt",
    sep = "\t"
)

print("학습 데이터 크기: ", train_data.shape)
print("테스트 데이터 크기: ", test_data.shape)

print("\n학습 데이터 상위 5개")
print(train_data.head())

print("\n데이터 정보")
print(train_data.info())

print("\n[학습 데이터 결측치]")
print(train_data.isnull().sum())

print("\n[테스트 데이터 결측치]")
print(test_data.isnull().sum())

print("\n[학습 데이터 감정 분포]")
print(train_data["label"].value_counts())

print("\n[테스트 데이터 감정 분포]")
print(test_data["label"].value_counts())