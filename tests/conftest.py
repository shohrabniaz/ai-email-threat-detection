from __future__ import annotations

from pathlib import Path

import pytest

from src.classifier import EmailThreatClassifier
from src.model import save_model, train

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def dataset_path() -> Path:
    return ROOT / "data" / "sample_emails.csv"


@pytest.fixture(scope="session")
def samples_dir() -> Path:
    return ROOT / "samples"


@pytest.fixture(scope="session")
def model_path(tmp_path_factory, dataset_path) -> Path:
    """Train a model once per test session into a temp path."""
    path = tmp_path_factory.mktemp("models") / "classifier.joblib"
    pipeline, _ = train(dataset_path)
    save_model(pipeline, path)
    return path


@pytest.fixture(scope="session")
def classifier(model_path) -> EmailThreatClassifier:
    return EmailThreatClassifier.load(model_path)
