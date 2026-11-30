from __future__ import annotations

import csv
import json

import pytest

from src.ingest import IngestError, ingest, summarise, write_report


def test_ingest_eml_dir(classifier, samples_dir):
    report = ingest(classifier, samples_dir)
    assert report["summary"]["total"] >= 4
    assert report["summary"]["errors"] == 0
    cats = {r["category"] for r in report["results"] if "category" in r}
    assert cats


def test_ingest_csv(classifier, tmp_path):
    path = tmp_path / "emails.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "sender", "subject", "body"])
        w.writeheader()
        w.writerow({"id": "1", "sender": "a@b.com", "subject": "Hi", "body": "Normal update, thanks."})
        w.writerow({"id": "2", "sender": "x@y.com", "subject": "", "body": ""})  # invalid
    report = ingest(classifier, path)
    assert report["summary"]["total"] == 2
    assert report["summary"]["errors"] == 1


def test_ingest_unsupported_source(classifier, tmp_path):
    bad = tmp_path / "file.txt"
    bad.write_text("x", encoding="utf-8")
    with pytest.raises(IngestError):
        ingest(classifier, bad)


def test_summarise_counts():
    results = [
        {"category": "legitimate"},
        {"category": "phishing"},
        {"error": "bad"},
    ]
    s = summarise(results)
    assert s["total"] == 3
    assert s["errors"] == 1
    assert s["threats"] == 1


def test_write_report(tmp_path):
    report = {"summary": {"total": 0}, "results": []}
    path = write_report(report, tmp_path)
    assert path.exists()
    assert json.loads(path.read_text(encoding="utf-8"))["summary"]["total"] == 0
