"""Multi-class sentiment classification with TF-IDF and logistic regression.

The module is intentionally self-contained so it can be used with a CSV file or
with the small built-in demo corpus.  The expected CSV columns are ``text`` and
``label``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


@dataclass
class EvaluationResult:
    """Metrics and diagnostics returned by :meth:`SentimentClassifier.evaluate`."""

    labels: list[str]
    confusion: np.ndarray
    report: dict

    @property
    def macro_f1(self) -> float:
        """Return the unweighted mean F1-score across classes."""

        return float(self.report["macro avg"]["f1-score"])

    @property
    def weighted_f1(self) -> float:
        """Return the support-weighted F1-score."""

        return float(self.report["weighted avg"]["f1-score"])


class SentimentClassifier:
    """A reproducible, interpretable multi-class text classifier.

    The default pipeline converts text into normalized TF-IDF unigram/bigram
    features and learns a balanced multinomial logistic regression model.
    """

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.pipeline = Pipeline(
            steps=[
                (
                    "tfidf",
                    TfidfVectorizer(
                        lowercase=True,
                        strip_accents="unicode",
                        sublinear_tf=True,
                        ngram_range=(1, 2),
                        min_df=1,
                    ),
                ),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        )
        self.labels_: list[str] = []

    def fit(self, texts: Iterable[str], labels: Iterable[str]) -> "SentimentClassifier":
        """Fit the vectorizer and classifier on aligned text/label sequences."""

        text_values = [str(text).strip() for text in texts]
        label_values = [str(label).strip() for label in labels]
        if len(text_values) != len(label_values):
            raise ValueError("texts and labels must contain the same number of rows")
        if not text_values or any(not text for text in text_values):
            raise ValueError("training data must contain at least one non-empty text")
        if len(set(label_values)) < 2:
            raise ValueError("at least two distinct labels are required")
        self.pipeline.fit(text_values, label_values)
        self.labels_ = [str(label) for label in self.pipeline.named_steps["classifier"].classes_]
        return self

    def predict(self, texts: Sequence[str]) -> np.ndarray:
        """Predict one label per input text."""

        if not self.labels_:
            raise RuntimeError("fit the classifier before calling predict")
        if not texts:
            return np.array([], dtype=object)
        return self.pipeline.predict([str(text) for text in texts])

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """Return class probabilities in ``labels_`` order."""

        if not self.labels_:
            raise RuntimeError("fit the classifier before calling predict_proba")
        return self.pipeline.predict_proba([str(text) for text in texts])

    def evaluate(self, texts: Sequence[str], labels: Sequence[str]) -> EvaluationResult:
        """Compute a confusion matrix and per-class precision/recall/F1 metrics."""

        if len(texts) != len(labels):
            raise ValueError("texts and labels must contain the same number of rows")
        predictions = self.predict(texts)
        report = classification_report(
            labels,
            predictions,
            labels=self.labels_,
            target_names=self.labels_,
            output_dict=True,
            zero_division=0,
        )
        matrix = confusion_matrix(labels, predictions, labels=self.labels_)
        return EvaluationResult(labels=self.labels_.copy(), confusion=matrix, report=report)

    def save_confusion_matrix(self, result: EvaluationResult, output_path: str | Path) -> Path:
        """Render the evaluation matrix as a PNG image and return its path."""

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(6.5, 5.2))
        image = ax.imshow(result.confusion, cmap="Blues")
        ax.set_title("Sentiment confusion matrix")
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.set_xticks(range(len(result.labels)), result.labels, rotation=30, ha="right")
        ax.set_yticks(range(len(result.labels)), result.labels)
        threshold = result.confusion.max() / 2 if result.confusion.size else 0
        for row in range(result.confusion.shape[0]):
            for column in range(result.confusion.shape[1]):
                value = int(result.confusion[row, column])
                ax.text(
                    column,
                    row,
                    value,
                    ha="center",
                    va="center",
                    color="white" if value > threshold else "black",
                )
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(path, dpi=160)
        plt.close(fig)
        return path


def demo_dataset() -> pd.DataFrame:
    """Return a compact balanced corpus for a deterministic demonstration."""

    rows = [
        ("The support team solved my problem quickly", "positive"),
        ("I love the clean design and fast response", "positive"),
        ("This product works exactly as promised", "positive"),
        ("The update made the application much better", "positive"),
        ("Excellent service and a friendly experience", "positive"),
        ("The results are accurate and pleasantly clear", "positive"),
        ("I am impressed by the smooth installation", "positive"),
        ("The feature is useful, reliable, and easy to learn", "positive"),
        ("The order arrived late and the box was damaged", "negative"),
        ("The application crashes whenever I try to save", "negative"),
        ("Customer service ignored my messages", "negative"),
        ("This is confusing, slow, and frustrating", "negative"),
        ("The new version removed a feature I needed", "negative"),
        ("The instructions are incomplete and difficult", "negative"),
        ("The results are inaccurate and disappointing", "negative"),
        ("I regret buying this unreliable product", "negative"),
        ("The package arrived this morning", "neutral"),
        ("The meeting is scheduled for Friday afternoon", "neutral"),
        ("The report contains three sections", "neutral"),
        ("The device is available in two colors", "neutral"),
        ("The account has been updated successfully", "neutral"),
        ("The train leaves at eight o'clock", "neutral"),
        ("The dashboard displays the monthly total", "neutral"),
        ("The document was sent to the project group", "neutral"),
    ]
    return pd.DataFrame(rows, columns=["text", "label"])


def load_dataset(csv_path: str | Path | None = None) -> pd.DataFrame:
    """Load a labeled CSV or use the built-in sample corpus."""

    if csv_path is None:
        return demo_dataset()
    frame = pd.read_csv(csv_path)
    required = {"text", "label"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
    frame = frame[["text", "label"]].dropna()
    if frame.empty:
        raise ValueError("CSV does not contain any usable rows")
    return frame


def train_and_evaluate(
    frame: pd.DataFrame, test_size: float = 0.25, random_state: int = 42
) -> tuple[SentimentClassifier, EvaluationResult]:
    """Split a labeled frame, train a model, and return evaluation metrics."""

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    train_text, test_text, train_label, test_label = train_test_split(
        frame["text"].astype(str),
        frame["label"].astype(str),
        test_size=test_size,
        random_state=random_state,
        stratify=frame["label"],
    )
    model = SentimentClassifier(random_state=random_state).fit(train_text, train_label)
    return model, model.evaluate(test_text.tolist(), test_label.tolist())


if __name__ == "__main__":
    data = demo_dataset()
    model, metrics = train_and_evaluate(data)
    print(f"Labels: {metrics.labels}")
    print(f"Macro F1: {metrics.macro_f1:.3f}")
    print(f"Weighted F1: {metrics.weighted_f1:.3f}")
