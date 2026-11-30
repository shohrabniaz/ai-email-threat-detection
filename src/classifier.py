"""High-level classifier: wraps the trained pipeline and adds explanations.

:class:`EmailThreatClassifier` is the main entry point used by the CLI, the
API and the tests. Given a parsed email it returns the predicted category, a
confidence score, the full probability distribution, the heuristic features,
and plain-language reasoning.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .email_parser import ParsedEmail, parse_eml
from .features import extract_features
from .model import load_model, train
from .reasoning import build_reasons, describe_top_terms

# Token prefixes added by the FeatureUnion; stripped for display.
_WORD_PREFIX = "tfidf_word__"
_CHAR_PREFIX = "tfidf_char__"
_HEUR_PREFIX = "heuristics__"


@dataclass
class Classification:
    """Result of classifying a single email."""

    category: str
    confidence: float
    probabilities: dict[str, float]
    reasons: list[str]
    top_terms: list[str] = field(default_factory=list)
    features: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "category": self.category,
            "confidence": round(self.confidence, 4),
            "probabilities": {k: round(v, 4) for k, v in self.probabilities.items()},
            "reasons": self.reasons,
            "top_terms": self.top_terms,
            "features": self.features,
        }


class EmailThreatClassifier:
    """Load (or train) the model and classify emails with explanations."""

    def __init__(self, pipeline):
        self._pipeline = pipeline
        self._classes = [str(c) for c in pipeline.named_steps["clf"].classes_]
        self._feature_union = pipeline.named_steps["features"]
        self._clf = pipeline.named_steps["clf"]
        self._coef = self._build_coef(self._clf)
        try:
            self._feature_names = list(self._feature_union.get_feature_names_out())
        except Exception:  # pragma: no cover - older sklearn fallback
            self._feature_names = []

    @staticmethod
    def _build_coef(clf):
        """Return a (n_classes, n_features) coefficient matrix.

        Works for a plain LogisticRegression (``coef_``) and for a
        OneVsRestClassifier (stack the per-class binary estimators).
        """
        if hasattr(clf, "coef_"):
            return np.asarray(clf.coef_)
        estimators = getattr(clf, "estimators_", None)
        if estimators:
            return np.vstack([np.asarray(est.coef_).ravel() for est in estimators])
        return None

    @classmethod
    def load(cls, model_path: Path) -> EmailThreatClassifier:
        return cls(load_model(model_path))

    @classmethod
    def train_and_load(cls, dataset_path: Path):
        pipeline, evaluation = train(dataset_path)
        return cls(pipeline), evaluation

    @property
    def categories(self) -> list[str]:
        return list(self._classes)

    def classify(self, email: ParsedEmail, top_n_terms: int = 6) -> Classification:
        """Classify a single parsed email."""
        proba = self._pipeline.predict_proba([email])[0]
        idx = int(np.argmax(proba))
        category = self._classes[idx]
        confidence = float(proba[idx])
        probabilities = {cls: float(p) for cls, p in zip(self._classes, proba, strict=False)}

        features = extract_features(email)
        reasons = build_reasons(email, features, category)
        top_terms = describe_top_terms(self._top_terms(email, idx, top_n_terms))

        return Classification(
            category=category,
            confidence=confidence,
            probabilities=probabilities,
            reasons=reasons,
            top_terms=top_terms,
            features=features,
        )

    def classify_eml(self, raw: str, top_n_terms: int = 6) -> Classification:
        return self.classify(parse_eml(raw), top_n_terms=top_n_terms)

    def _top_terms(self, email: ParsedEmail, class_idx: int, top_n: int) -> list[tuple[str, float]]:
        """Return the text terms that most pushed the model to ``class_idx``."""
        if not self._feature_names or self._coef is None:
            return []
        try:
            x = self._feature_union.transform([email])
            coef = self._coef[class_idx] if self._coef.shape[0] > 1 else self._coef[0]
            row = x.toarray()[0] if hasattr(x, "toarray") else np.asarray(x)[0]
            contributions = coef * row
        except Exception:  # pragma: no cover - defensive
            return []

        ranked = np.argsort(contributions)[::-1]
        out: list[tuple[str, float]] = []
        seen: set[str] = set()
        for j in ranked:
            if contributions[j] <= 0:
                break
            name = self._feature_names[j]
            # Only surface readable word n-grams, not char-grams or raw heuristics.
            if not name.startswith(_WORD_PREFIX):
                continue
            term = name[len(_WORD_PREFIX):]
            if term in seen:
                continue
            seen.add(term)
            out.append((term, float(contributions[j])))
            if len(out) >= top_n:
                break
        return out
