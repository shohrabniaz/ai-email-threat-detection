from __future__ import annotations

import json

from src.cli import main


def test_version(capsys):
    assert main(["version"]) == 0
    assert "ai-email-threat-detection" in capsys.readouterr().out


def test_train_then_classify(tmp_path, dataset_path, capsys):
    model = tmp_path / "m.joblib"
    rc = main(["train", "--data", str(dataset_path), "--model", str(model)])
    assert rc == 0
    out = capsys.readouterr().out
    metrics = json.loads(out)
    assert metrics["n_classes"] == 6
    assert model.exists()

    rc = main(
        [
            "classify",
            "--model",
            str(model),
            "--subject",
            "Verify your account now",
            "--body",
            "Confirm your password: http://micr0soft-account.com/verify",
        ]
    )
    assert rc == 0
    result = json.loads(capsys.readouterr().out)
    assert result["category"] in {"phishing", "malicious", "scam"}


def test_classify_without_model_errors(tmp_path, capsys):
    rc = main(["classify", "--model", str(tmp_path / "none.joblib"), "--subject", "hi", "--body", "x"])
    assert rc == 2


def test_ingest_cli(tmp_path, dataset_path, samples_dir, capsys):
    model = tmp_path / "m.joblib"
    main(["train", "--data", str(dataset_path), "--model", str(model)])
    capsys.readouterr()
    rc = main(["ingest", str(samples_dir), "--model", str(model), "--out", str(tmp_path / "out")])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["total"] >= 4
