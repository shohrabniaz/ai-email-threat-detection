"""Backwards-compatible entry point.

The original scaffold exposed ``src.engine.run(data_dir, out_dir)``. The real
implementation now lives in :mod:`src.model`, :mod:`src.classifier` and
:mod:`src.ingest`. This shim is kept so older references keep working: it
trains the model if needed, classifies the sample dataset, and writes a report.
"""

from __future__ import annotations

from pathlib import Path

from .classifier import EmailThreatClassifier
from .config import get_config
from .ingest import ingest, write_report
from .model import save_model, train


def _resolve_dataset(data_dir: Path) -> Path:
    data_dir = Path(data_dir)
    if data_dir.is_file():
        return data_dir
    for name in ("sample_emails.csv", "dataset.csv"):
        candidate = data_dir / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"no dataset found under {data_dir}")


def run(data_dir: Path, out_dir: Path) -> dict:
    """Train (if needed) and classify the dataset, returning a summary."""
    cfg = get_config()
    dataset = _resolve_dataset(data_dir)
    model_path = cfg.model_path
    if not model_path.exists():
        pipeline, _ = train(dataset)
        save_model(pipeline, model_path)
    classifier = EmailThreatClassifier.load(model_path)
    report = ingest(classifier, dataset)
    write_report(report, Path(out_dir))
    return report["summary"]
