import pandas as pd

train_data = pd.read_csv("data/raw/ratings_train.txt", sep = "\t")
test_data = pd.read_csv("data/raw/ratings_test.txt", sep = "\t")

def clean_data(data):
    # 리뷰 내용 앞 뒤 공백 제거
    data["document"] = data["document"].str.strip()

    # 리뷰 내용이 없는 행 제거
    data = data.dropna(subset = ["document"])
    data = data[data["document"] != ""]

    # 모델 학습에 필요한 컬럼만 유지
    data = data[["document", "label"]]

    return data

# 전처리 실행
train_data = clean_data(train_data)
test_data = clean_data(test_data)

# 전처리 저장
train_data.to_csv("data/processed/train.csv", index = False)
test_data.to_csv("data/processed/test.csv", index = False)

print("전처리 완료!")
print("학습 데이터:", train_data.shape)
print("테스트 데이터:", test_data.shape)