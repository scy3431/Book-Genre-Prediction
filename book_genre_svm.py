import os
import string

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


def download_nltk_resources():
    import nltk

    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords")

    try:
        nltk.data.find("corpora/wordnet")
    except LookupError:
        nltk.download("wordnet")

    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt")

    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab")


class TextPreprocessor:
    def __init__(self, language: str = "english"):
        download_nltk_resources()
        self.stop_words = set(stopwords.words(language))
        self.lemmatizer = WordNetLemmatizer()
        self.punct_table = str.maketrans("", "", string.punctuation)

    def __call__(self, text: str):
        if not isinstance(text, str):
            text = "" if text is None else str(text)

        text = text.lower()
        text = text.translate(self.punct_table)

        tokens = nltk.word_tokenize(text)
        cleaned_tokens = []

        for tok in tokens:
            if tok in self.stop_words:
                continue
            if tok.isdigit():
                continue
            lemma = self.lemmatizer.lemmatize(tok)
            if lemma.strip():
                cleaned_tokens.append(lemma)

        return cleaned_tokens


class BookGenreClassifier:
    def __init__(self, max_features: int = 5000, test_size: float = 0.2, random_state: int = 42):
        self.max_features = max_features
        self.test_size = test_size
        self.random_state = random_state

        self.preprocessor = TextPreprocessor()
        self.vectorizer = TfidfVectorizer(
            tokenizer=self.preprocessor,
            max_features=self.max_features,
            ngram_range=(1, 2),
        )
        self.model = OneVsRestClassifier(LinearSVC())
        self.is_fitted = False

    def load_data(self, csv_path: str):
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"CSV file not found at: {csv_path}")

        df = pd.read_csv(csv_path)

        if "description" not in df.columns or "genre" not in df.columns:
            raise ValueError("CSV must contain 'description' and 'genre' columns.")

        df = df.dropna(subset=["description", "genre"])
        X = df["description"].astype(str).values
        y = df["genre"].astype(str).values

        return X, y

    def train(self, X, y):
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y,
        )

        X_train_vec = self.vectorizer.fit_transform(X_train)
        X_test_vec = self.vectorizer.transform(X_test)

        self.model.fit(X_train_vec, y_train)
        self.is_fitted = True

        return X_train_vec, X_test_vec, y_train, y_test

    def evaluate(self, X_test_vec, y_test, show_plot: bool = True, save_path: str = None):
        if not self.is_fitted:
            raise RuntimeError("Model is not trained. Call train() first.")

        y_pred = self.model.predict(X_test_vec)

        print("\nClassification Report:\n")
        print(classification_report(y_test, y_pred))

        labels = np.unique(np.concatenate((y_test, y_pred)))
        cm = confusion_matrix(y_test, y_pred, labels=labels)

        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels,
        )
        plt.xlabel("Predicted Genre")
        plt.ylabel("True Genre")
        plt.title("Genre Classification Confusion Matrix")

        if save_path:
            plt.tight_layout()
            plt.savefig(save_path, dpi=300)
            print(f"\nConfusion matrix saved to: {save_path}")

        if show_plot:
            plt.tight_layout()
            plt.show()
        else:
            plt.close()

    def predict_genre(self, summary: str) -> str:
        if not self.is_fitted:
            raise RuntimeError("Model is not trained. Train it before predicting.")

        if not isinstance(summary, str):
            summary = "" if summary is None else str(summary)

        X_vec = self.vectorizer.transform([summary])
        pred = self.model.predict(X_vec)[0]
        return pred


def main():
    csv_path = "/Users/seanyoo/Desktop/books_dataset.csv"

    classifier = BookGenreClassifier()

    print(f"Loading data from {csv_path}")
    X, y = classifier.load_data(csv_path)

    print("Training model (80/20 train-test split)")
    _, X_test_vec, _, y_test = classifier.train(X, y)

    print("Evaluating model")
    classifier.evaluate(
        X_test_vec,
        y_test,
        show_plot=True,
        save_path="confusion.png",  # or None if you don't want to save
    )
    
    print("Enter a book summary to predict its genre. Type 'quit' to exit.\n")

    while True:
        summary = input("Enter book summary: ").strip()

        if summary.lower() == "quit":
            print("Exiting.")
            break

        if not summary:
            print("Please enter a non-empty summary.\n")
            continue

        predicted_genre = classifier.predict_genre(summary)
        print(f"Predicted Genre: {predicted_genre}\n")
    


if __name__ == "__main__":
    main()