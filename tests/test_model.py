from __future__ import annotations

import pytest

from src.model import ModelError, build_pipeline, load_dataset, load_model, save_model, train


def test_load_dataset(dataset_path):
    emails, labels = load_dataset(dataset_path)
    assert len(emails) == len(labels) > 0
    assert set(labels) <= {"legitimate", "phishing", "bec", "spam", "scam", "malicious"}


def test_load_dataset_missing(tmp_path):
    with pytest.raises(ModelError):
        load_dataset(tmp_path / "nope.csv")


def test_build_pipeline_has_expected_steps():
    pipe = build_pipeline()
    assert "features" in pipe.named_steps
    assert "clf" in pipe.named_steps


def test_train_produces_reasonable_metrics(dataset_path):
    _, evaluation = train(dataset_path)
    d = evaluation.to_dict()
    # Synthetic data is highly separable; demand a strong-but-not-asserted-perfect bar.
    assert d["test_accuracy"] >= 0.8
    assert d["cv_mean_accuracy"] >= 0.8
    assert d["n_classes"] == 6
    assert "synthetic" in d["dataset"].lower()


def test_save_and_load_roundtrip(dataset_path, tmp_path):
    pipeline, _ = train(dataset_path)
    path = tmp_path / "m.joblib"
    save_model(pipeline, path)
    assert path.exists()
    loaded = load_model(path)
    assert list(loaded.named_steps["clf"].classes_)


def test_load_model_missing(tmp_path):
    with pytest.raises(ModelError):
        load_model(tmp_path / "missing.joblib")
