import re
import pickle
import pandas as pd
from bs4 import BeautifulSoup

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

nltk.download("punkt")
nltk.download("stopwords")
nltk.download("wordnet")

STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()


def clean_text(text):
    text = BeautifulSoup(text, "html.parser").get_text()   # remove HTML tags
    text = re.sub(r"[^a-zA-Z\s]", "", text)                # keep letters only
    text = text.lower()

    tokens = word_tokenize(text)                           # tokenization
    tokens = [t for t in tokens if t not in STOP_WORDS]
    tokens = [LEMMATIZER.lemmatize(t) for t in tokens]

    return " ".join(tokens)


def main():
    # 1. Load data
    df = pd.read_csv("IMDB Dataset.csv")
    df["label"] = df["sentiment"].map({"positive": 1, "negative": 0})

    # 2. Preprocessing + tokenization
    print("Cleaning text...")
    df["clean_review"] = df["review"].apply(clean_text)

    # 3. Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_review"], df["label"], test_size=0.2, random_state=42
    )

    # 4. Text vectorization (TF-IDF)
    vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # 5. Train logistic regression model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_vec, y_train)

    # 6. Evaluate
    preds = model.predict(X_test_vec)
    print("Accuracy:", accuracy_score(y_test, preds))
    print(classification_report(y_test, preds))

    # 7. Save model + vectorizer
    with open("sentiment_model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open("tfidf_vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)

    print("Saved sentiment_model.pkl and tfidf_vectorizer.pkl")


if __name__ == "__main__":
    main()
