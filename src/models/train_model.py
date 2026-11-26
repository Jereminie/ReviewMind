import pandas as pd
import joblib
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

y_proba = model.predict_proba(X_test)

# print("\n예측 확률 상위 10개")
# print(y_proba[:10])

result = test_data.copy()

result["actual"] = test_data["label"]
result["predicted"] = y_pred
result["positive_probability"] = y_proba[:,1]

# print(result[["actual", "predicted", "positive_probability"]].head(10))

# 예츨이 틀린 리뷰 추출
wrong = result[result["actual"] != result["predicted"]]

# print(wrong.head())
# print("\n오분류 개수: ", len(wrong))

high_confidence_wrong = wrong[
    (wrong["positive_probability"] >= 0.9) |
    (wrong["positive_probability"] <= 0.1)
]

high_confidence_wrong = high_confidence_wrong.copy()

high_confidence_wrong["confidence"] = (
    high_confidence_wrong["positive_probability"].where(
        high_confidence_wrong["predicted"] == 1,
        1 - high_confidence_wrong["positive_probability"]
    )
)

high_confidence_wrong = high_confidence_wrong.sort_values(
    by="confidence",
    ascending = False
)

joblib.dump(model, "src/models/logistic_regression_pipeline.pkl")
print("모델 저장 완료")

# print(high_confidence_wrong[
#     ["document", "actual", "predicted", "confidence"]
#     ].head(20))
# print("높은 확신으로 틀린 개수: ", len(high_confidence_wrong))



# # 성능 평가
# print("\n정확도:", accuracy_score(y_test, y_pred))

# print("\n분류 성능:")
# print(classification_report(y_test, y_pred))

# print("\n혼동 행렬:")
# print(confusion_matrix(y_test, y_pred))

# # 오분류 리뷰 확인
# errors = test_data.copy()

# errors["predicted"] = y_pred

# errors = errors[
#     errors["label"] != errors["predicted"]
# ]

# False Negetive
# fn = errors[
#     (errors["label"] == 1) &
#     (errors["predicted"] == 0)
# ]

# # False Positive
# fp = errors[
#     (errors["label"] == 0) &
#     (errors["predicted"] == 1)
# ]

# print("\n오분류 유형별 개수")
# print("False Positive", len(fp))
# print("False Negative", len(fn))

# print("\nFalse Positive 예시")
# print(fp.sample(10, random_state=42).to_string(index=False))

# print("\nFalse Negative 예시")
# print(fn.sample(10, random_state=42).to_string(index=False))

# # 리뷰 길이 분석
# errors["text_length"] = errors["document"].str.len()

# print("\n오분류 리뷰 길이 통계")
# print(errors.groupby("predicted")["text_length"].describe())

# print("\n정답 리뷰 길이 통계")
# correct = test_data[y_test == y_pred].copy()
# correct["text_length"] = correct["document"].str.len()

# print(correct["text_length"].describe())

# # 전체 테스트 데이터 리뷰 길이
# length_data = test_data.copy()
# length_data["text_length"] = length_data["document"].str.len()
# length_data["predicted"] = y_pred

# # 리뷰 길이 구간 분류
# bins = [0, 10, 20, 40, 80, float("inf")]
# labels = ["1~10자", "11~20자", "21~40자", "41자~80자", "81자 이상"]

# length_data["length_group"] = pd.cut(
#     length_data["text_length"],
#     bins = bins,
#     labels = labels
# )

# # 구간별 오분류율 계산
# length_data["is_error"] = (
#     length_data["label"] != length_data["predicted"]
# )

# result = length_data.groupby(
#     "length_group",
#     observed = False
# )["is_error"].agg(
#     ["count", "sum", "mean"]
# )

# result["error_rate"] = result["mean"] * 100

# print("\n리뷰 길이별 오분류율")
# print(result[["count", "sum", "error_rate"]])

# # 단어별 가중치 분석
# tfidf = model.named_steps["tfidf"]
# classifier = model.named_steps["classifier"]

# feature_names = tfidf.get_feature_names_out()
# coefficients = classifier.coef_[0]

# word_weight = pd.DataFrame({
#     "word" : feature_names,
#     "weight" : coefficients
# })

# # 긍정적인 영향을 주는 단어
# positive_words = word_weight.sort_values(
#     by = "weight",
#     ascending=False
# ).head(20)

# # 부정적인 영향을 주는 단어
# negative_words = word_weight.sort_values(
#     by = "weight",
#     ascending=True
# ).head(20)

# print("\n긍정적인 영향을 주는 단어")
# print(positive_words.to_string(index=False))

# print("\n부정적인 영향을 주는 단어")
# print(negative_words.to_string(index=False))

# # print("\n오분류된 리뷰 10개")
# # print(
# #     errors.sample(10, random_state=42).to_string(index=False)
# # )