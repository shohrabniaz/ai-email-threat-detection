"""Build, train, evaluate, persist and load the classification model.

The model is a scikit-learn :class:`~sklearn.pipeline.Pipeline`:

    FeatureUnion(
        TF-IDF over subject+body (word + char n-grams),
        DictVectorizer over named heuristic features,
    ) -> LogisticRegression (multinomial)

Evaluation is honest: metrics come from a held-out test split and
stratified cross-validation on the training data, and are always reported as
results on the **synthetic sample dataset**.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import joblib
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline

from .email_parser import ParsedEmail, parse_email_dict
from .features import HeuristicFeatures, TextSelector

CATEGORIES = ["legitimate", "phishing", "bec", "spam", "scam", "malicious"]


class ModelError(RuntimeError):
    """Raised for model build / load / predict problems."""


@dataclass
class EvaluationResult:
    """Metrics produced while training - all on the synthetic dataset."""

    n_samples: int
    n_classes: int
    test_accuracy: float
    cv_mean_accuracy: float
    cv_std_accuracy: float
    cv_folds: int
    report: dict = field(default_factory=dict)
    confusion: list = field(default_factory=list)
    labels: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "dataset": "synthetic sample data (not real-world)",
            "n_samples": self.n_samples,
            "n_classes": self.n_classes,
            "test_accuracy": round(self.test_accuracy, 4),
            "cv_mean_accuracy": round(self.cv_mean_accuracy, 4),
            "cv_std_accuracy": round(self.cv_std_accuracy, 4),
            "cv_folds": self.cv_folds,
            "labels": self.labels,
            "per_class": self.report,
            "confusion_matrix": self.confusion,
        }


def build_pipeline() -> Pipeline:
    """Construct the (untrained) classification pipeline."""
    text_word = TfidfVectorizer(
        sublinear_tf=True,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.9,
        stop_words="english",
        max_features=5000,
    )
    # Character n-grams catch look-alike obfuscation (e.g. "micr0soft",
    # "paypa1") that word tokenisation misses. Capped for speed.
    text_char = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 4), min_df=3, max_features=5000
    )

    features = FeatureUnion(
        [
            ("tfidf_word", Pipeline([("sel", TextSelector()), ("vec", text_word)])),
            ("tfidf_char", Pipeline([("sel", TextSelector()), ("vec", text_char)])),
            ("heuristics", Pipeline([("ext", HeuristicFeatures()), ("dv", DictVectorizer())])),
        ]
    )

    # One-vs-rest with liblinear is fast and converges reliably on small,
    # high-dimensional sparse text; it also exposes per-class coefficients
    # used to explain predictions. predict_proba is normalised across classes.
    base = LogisticRegression(max_iter=2000, C=4.0, class_weight="balanced", solver="liblinear")
    clf = OneVsRestClassifier(base)
    return Pipeline([("features", features), ("clf", clf)])


def load_dataset(path: Path) -> tuple[list[ParsedEmail], list[str]]:
    """Load the labelled CSV dataset into parsed emails + labels."""
    if not path.exists():
        raise ModelError(
            f"dataset not found at {path}. Generate it with "
            "`python -m data.generate_sample_dataset`."
        )
    emails: list[ParsedEmail] = []
    labels: list[str] = []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            label = (row.get("category") or "").strip().lower()
            if not label:
                continue
            emails.append(parse_email_dict(row))
            labels.append(label)
    if not emails:
        raise ModelError(f"dataset at {path} contained no usable rows")
    return emails, labels


def train(
    dataset_path: Path, test_size: float = 0.25, cv_folds: int = 3, seed: int = 42
) -> tuple[Pipeline, EvaluationResult]:
    """Train the pipeline and return it with honest evaluation metrics."""
    emails, labels = load_dataset(dataset_path)
    n_classes = len(set(labels))

    X_train, X_test, y_train, y_test = train_test_split(
        emails, labels, test_size=test_size, random_state=seed, stratify=labels
    )

    pipeline = build_pipeline()

    # Cross-validation on the training split for a stability estimate.
    folds = min(cv_folds, _min_class_count(y_train))
    folds = max(folds, 2)
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    cv_scores = cross_val_score(build_pipeline(), X_train, y_train, cv=skf, scoring="accuracy")

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    labels_sorted = sorted(set(labels))
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    confusion = confusion_matrix(y_test, y_pred, labels=labels_sorted).tolist()
    test_acc = float(report["accuracy"])

    per_class = {
        lbl: {
            "precision": round(report[lbl]["precision"], 4),
            "recall": round(report[lbl]["recall"], 4),
            "f1": round(report[lbl]["f1-score"], 4),
            "support": int(report[lbl]["support"]),
        }
        for lbl in labels_sorted
        if lbl in report
    }

    result = EvaluationResult(
        n_samples=len(emails),
        n_classes=n_classes,
        test_accuracy=test_acc,
        cv_mean_accuracy=float(cv_scores.mean()),
        cv_std_accuracy=float(cv_scores.std()),
        cv_folds=folds,
        report=per_class,
        confusion=confusion,
        labels=labels_sorted,
    )
    return pipeline, result


def _min_class_count(labels: list[str]) -> int:
    counts: dict[str, int] = {}
    for lbl in labels:
        counts[lbl] = counts.get(lbl, 0) + 1
    return min(counts.values()) if counts else 0


def save_model(pipeline: Pipeline, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)


def load_model(path: Path) -> Pipeline:
    if not path.exists():
        raise ModelError(
            f"model not found at {path}. Train it first with `python -m src.cli train`."
        )
    try:
        return joblib.load(path)
    except Exception as exc:  # pragma: no cover - corrupt artifact
        raise ModelError(f"failed to load model at {path}: {exc}") from exc
