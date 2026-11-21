import requests
from bs4 import BeautifulSoup
import pandas as pd
import math

url = "https://cine21.com/movie/nzreview/list"


    
# html 불러오기
def get_review_html(movie_id, page):
    data = {
    "table" : "movie",
    "movie_id" : movie_id,
    "selector" : "#netizen_review_area",
    "page" : page
    }

    response = requests.post(url, data = data)

    return response.text

# 리뷰와 평점 
def parse_reviews(html):
    soup = BeautifulSoup(html, "html.parser")

    reviews = soup.find_all("div", class_ = "comment")
    ratings = soup.find_all("p", class_ = "num")

    data = []

    for rating, review in zip(ratings, reviews):
        data.append({
            "rating": int(rating.text.strip()),
            "review": review.text.strip()
            })

    for item in data:
        if "\n" in item["review"]:
            item["review"] = review.text.strip().replace("\n", " ").replace("\r", " ")

    return data

# html = get_review_html("41064", 1)
# data = parse_reviews(html)

# print(data[:2])

# 데이터프레임 저장
def save_reviews(data, filename):
    df = pd.DataFrame(data)

    df.to_csv(
        filename,
        index = False,
        encoding = "utf-8-sig"
    )

# count = soup.find("span", class_ = "count")
# total_reviews = int(count.text.strip().replace("(", "").replace(")", ""))

# 페이지, 영화 별 리뷰 모으기
def collect_reviews(movie_id):
    page = 1
    all_reviews = []

    while True:
        html = get_review_html(movie_id, page)
        data = parse_reviews(html)

        if not data:
            break

        for review in data:
            review["movie_id"] = movie_id

        all_reviews.extend(data)
        page += 1

    return all_reviews

movie_ids = ["41064", "28439", "61806", "48621", "63019", "8724", "63329", "18729", "62794", "14535", "41610", "2232", "8822", "44965", "38084", 
"63054"]
all_reviews = []

for movie_id in movie_ids:
    reviews = collect_reviews(movie_id)
    all_reviews.extend(reviews)

save_reviews(all_reviews, "cine21_reviews.csv")

# reviews = collect_reviews("41064")
# print(len(reviews))

# html = get_review_html("41064", 1)
# data = parse_reviews(html)

# print(len(all_reviews))
# print(all_reviews[:3])

# html = get_review_html("41064", 1)

# print(html[:1000])

# print(len(ratings))
# print(len(reviews))

# print(data[:2])

# print(df.head())


# for rating, review in zip(ratings, reviews):
#     print(rating.text.strip(), review.text.strip())

# print(rating.text.strip())

# for review in reviews:
#     print(review.text.strip())


# print(response.status_code)
# print(response.text[:1000])