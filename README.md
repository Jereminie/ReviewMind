# ReviewMind

한국어 영화 리뷰의 감정을 분석하는 머신러닝 프로젝트

영화 리뷰 데이터를 활용해 리뷰의 긍정/부정 감정을 분류하고, 다양한 실험을 통해 모델의 성능과 한계를 분석하는 것을 목표로 합니다.

## 1. 프로젝트 소개

ReviewMind는 한국어 영화 리뷰를 입력받아 긍정 또는 부정 감정을 예측하는 프로젝트입니다.

단순히 감정을 분류하는 모델을 만드는 것에서 그치지 않고 , 데이터 전처리부터 모델 학습, 성능 평가, 오분류 분석까지 머신러닝 개발 과정을 직접 경험하는 것을 목표로 합니다.

## 2. 개발 환경 및 기술 스택

- Language: Python 3.14
- Data Processing: Pandas, Numpy
- Machine Learning: Scikit-learn
- Text Vectorization: TF-IDF
- Development Environment: WSL2, Ubuntu, VS Code
- Version Control: Git, Github

## 3. 데이터셋

### NSMC(Naver Sentiment Movie Corpus)

- 출처: https://github.com/e9t/nsmc
- 학습 데이터: 150,000개
- 테스트 데이터: 50,000개
- 감정 분류:
  - 0: 부정
  - 1: 긍정
데이터 전처리 과정에서 리뷰 내용이 비어있는 행을 제거하고, 모델 학습에 필요한 리뷰와 감정 라벨만 유지했습니다.

전처리 후 학습 데이터

- 학습 데이터: 149,995개
- 테스트 데이터: 49,997개
