import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.svm import LinearSVC

# 데이터 불러오기
train_data = pd.read_csv("data/processed/train.csv")
test_data = pd.read_csv("data/processed/test.csv")

X_train = train_data["document"]
y_train = train_data["label"]

X_test = test_data["document"]
y_test = test_data["label"]

# 모델 파이프라인 생성
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1,2),
        min_df = 2,
        max_features=100000
    )),
    ("classifier", LogisticRegression(C = 10, max_iter=1000))
])

# 모델 학습
print("모델 학습 시작...")
model.fit(X_train, y_train)

# 예측
print("감정 예측 중...")
y_pred = model.predict(X_test)

# 성능 평가
print("\n정확도:", accuracy_score(y_test, y_pred))

print("\n분류 성능:")
print(classification_report(y_test, y_pred))

print("\n혼동 행렬:")
print(confusion_matrix(y_test, y_pred))

# 오분류 리뷰 확인
errors = test_data.copy()

errors["predicted"] = y_pred

# errors = errors[
#     errors["label"] != errors["predicted"]
# ]

# False Negetive
fn = errors[
    (errors["label"] == 1) &
    (errors["predicted"] == 0)
]

# False Positive
fp = errors[
    (errors["label"] == 0) &
    (errors["predicted"] == 1)
]

print("\n오분류 유형별 개수")
print("False Positive", len(fp))
print("False Negative", len(fn))

print("\nFalse Positive 예시")
print(fp.sample(10, random_state=42).to_string(index=False))

print("\nFalse Negative 예시")
print(fn.sample(10, random_state=42).to_string(index=False))

# print("\n오분류된 리뷰 10개")
# print(
#     errors.sample(10, random_state=42).to_string(index=False)
# )