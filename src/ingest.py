"""Automated ingestion: classify a mailbox folder or CSV of emails in bulk.

Supports a directory of ``.eml`` files or a CSV with ``subject``/``body``/
``sender`` columns. Produces a list of per-email results plus a category
summary, and can write the result to JSON for the dashboard / downstream use.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from .classifier import EmailThreatClassifier
from .email_parser import EmailParseError, parse_email_dict, parse_eml


class IngestError(ValueError):
    """Raised when an ingestion source cannot be read."""


def _classify_source(classifier: EmailThreatClassifier, name: str, email) -> dict:
    result = classifier.classify(email)
    payload = result.to_dict()
    payload["id"] = name
    payload["email"] = email.to_dict()
    return payload


def ingest_eml_dir(classifier: EmailThreatClassifier, directory: Path) -> list[dict]:
    if not directory.exists() or not directory.is_dir():
        raise IngestError(f"not a directory: {directory}")
    results = []
    for path in sorted(directory.glob("*.eml")):
        try:
            email = parse_eml(path.read_text(encoding="utf-8", errors="replace"))
        except EmailParseError as exc:
            results.append({"id": path.name, "error": str(exc)})
            continue
        results.append(_classify_source(classifier, path.name, email))
    return results


def ingest_csv(classifier: EmailThreatClassifier, path: Path) -> list[dict]:
    if not path.exists():
        raise IngestError(f"file not found: {path}")
    results = []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader, start=1):
            name = row.get("id") or f"row-{i}"
            try:
                email = parse_email_dict(row)
            except EmailParseError as exc:
                results.append({"id": name, "error": str(exc)})
                continue
            results.append(_classify_source(classifier, str(name), email))
    return results


def summarise(results: list[dict]) -> dict:
    counts = Counter(r["category"] for r in results if "category" in r)
    errors = [r for r in results if "error" in r]
    threats = sum(v for k, v in counts.items() if k != "legitimate")
    return {
        "total": len(results),
        "classified": len(results) - len(errors),
        "errors": len(errors),
        "threats": threats,
        "category_counts": dict(counts),
    }


def ingest(classifier: EmailThreatClassifier, source: Path) -> dict:
    """Classify a source (``.eml`` dir or CSV) and return results + summary."""
    source = Path(source)
    if source.is_dir():
        results = ingest_eml_dir(classifier, source)
    elif source.suffix.lower() == ".csv":
        results = ingest_csv(classifier, source)
    else:
        raise IngestError(
            f"unsupported source {source}; expected a directory of .eml files or a .csv"
        )
    return {"summary": summarise(results), "results": results}


def write_report(report: dict, out_dir: Path, name: str = "ingest_report.json") -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path
