import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

# 전처리 데이터 불러오기
train_data = pd.read_csv("data/processed/train.csv")
test_data = pd.read_csv("data/processed/test.csv")

# 리뷰와 정답 라벨 확인
X_train = train_data["document"]
Y_train = train_data["label"]

X_test = test_data["document"]
Y_test = test_data["label"]

# TF-IDF 객체 생성
vectorizer = TfidfVectorizer(
    ngram_range = (1, 2),
    min_df = 2,
    max_features = 100000
)

# 학습 데이터로 TF-IDF 학습 및 변환
X_train_tfidf = vectorizer.fit_transform(X_train)

# 테스트 데이터변환 
X_test_tfidf = vectorizer.transform(X_test)

# 결과 확인
print("학습 데이터 벡터 크기:", X_train_tfidf.shape)
print("테스트 데이터 벡터 크기:", X_test_tfidf.shape)

print("사용된 단어 수:", len(vectorizer.vocabulary_))
print("학습 데이터 라벨 크기:", Y_train.shape)
print("테스트 데이터 라벨 크기:", Y_test.shape)