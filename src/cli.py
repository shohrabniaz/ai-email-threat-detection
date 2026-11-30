"""Command-line interface for the email threat detection system.

Subcommands:
    train       Train the model on the labelled dataset and save it.
    classify    Classify a single email (from --eml file, --subject/--body, or stdin).
    ingest      Bulk-classify a directory of .eml files or a CSV.
    serve       Run the API + dashboard with uvicorn.
    run         Convenience: train if needed, then ingest the sample dataset.
    version     Print version information.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .classifier import EmailThreatClassifier
from .config import get_config
from .email_parser import EmailParseError
from .ingest import IngestError, ingest, write_report
from .model import ModelError, save_model, train


def _cmd_train(args: argparse.Namespace) -> int:
    cfg = get_config()
    dataset = args.data or cfg.data_path
    model_path = args.model or cfg.model_path
    print(f"Training on {dataset} ...", file=sys.stderr)
    try:
        pipeline, evaluation = train(dataset)
    except ModelError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    save_model(pipeline, model_path)
    print(f"Saved model to {model_path}", file=sys.stderr)
    print(json.dumps(evaluation.to_dict(), indent=2))
    return 0


def _load_classifier(args: argparse.Namespace) -> EmailThreatClassifier:
    cfg = get_config()
    model_path = args.model or cfg.model_path
    return EmailThreatClassifier.load(model_path)


def _cmd_classify(args: argparse.Namespace) -> int:
    try:
        classifier = _load_classifier(args)
    except ModelError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        if args.eml:
            result = classifier.classify_eml(Path(args.eml).read_text(encoding="utf-8", errors="replace"))
        elif args.subject or args.body:
            from .email_parser import parse_email_dict

            email = parse_email_dict(
                {"subject": args.subject or "", "body": args.body or "", "sender": args.sender or ""}
            )
            result = classifier.classify(email)
        else:
            raw = sys.stdin.read()
            if not raw.strip():
                print("error: no email provided (use --eml, --subject/--body, or stdin)", file=sys.stderr)
                return 2
            result = classifier.classify_eml(raw)
    except EmailParseError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(result.to_dict(), indent=2))
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    cfg = get_config()
    try:
        classifier = _load_classifier(args)
    except ModelError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    try:
        report = ingest(classifier, Path(args.source))
    except IngestError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    out_dir = args.out or (cfg.model_path.parent.parent / "output")
    path = write_report(report, out_dir)
    print(f"Wrote report to {path}", file=sys.stderr)
    print(json.dumps(report["summary"], indent=2))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    cfg = get_config()
    uvicorn.run(
        "src.api:app",
        host=args.host or cfg.host,
        port=args.port or cfg.port,
        log_level=cfg.log_level,
    )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    """Train the model if missing, then classify the sample dataset."""
    cfg = get_config()
    model_path = args.model or cfg.model_path
    dataset = args.data or cfg.data_path
    if not model_path.exists():
        print("No model found; training on sample data ...", file=sys.stderr)
        pipeline, evaluation = train(dataset)
        save_model(pipeline, model_path)
        print(json.dumps(evaluation.to_dict(), indent=2), file=sys.stderr)
    classifier = EmailThreatClassifier.load(model_path)
    report = ingest(classifier, dataset)
    out_dir = args.out or (model_path.parent.parent / "output")
    write_report(report, out_dir)
    print(json.dumps(report["summary"], indent=2))
    return 0


def _cmd_version(_args: argparse.Namespace) -> int:
    print(f"ai-email-threat-detection {__version__}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="email-threat", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="Train and save the model")
    t.add_argument("--data", type=Path, help="Path to labelled CSV dataset")
    t.add_argument("--model", type=Path, help="Where to save the model")
    t.set_defaults(func=_cmd_train)

    c = sub.add_parser("classify", help="Classify a single email")
    c.add_argument("--eml", help="Path to an .eml file")
    c.add_argument("--subject", help="Email subject")
    c.add_argument("--body", help="Email body")
    c.add_argument("--sender", help="Sender address")
    c.add_argument("--model", type=Path, help="Path to the trained model")
    c.set_defaults(func=_cmd_classify)

    i = sub.add_parser("ingest", help="Bulk-classify a directory of .eml or a CSV")
    i.add_argument("source", help="Directory of .eml files or a .csv path")
    i.add_argument("--model", type=Path, help="Path to the trained model")
    i.add_argument("--out", type=Path, help="Output directory for the report")
    i.set_defaults(func=_cmd_ingest)

    s = sub.add_parser("serve", help="Run the API + dashboard")
    s.add_argument("--host", help="Bind host")
    s.add_argument("--port", type=int, help="Bind port")
    s.set_defaults(func=_cmd_serve)

    r = sub.add_parser("run", help="Train if needed, then classify the sample dataset")
    r.add_argument("--data", type=Path, help="Path to labelled CSV dataset")
    r.add_argument("--model", type=Path, help="Path to the trained model")
    r.add_argument("--out", type=Path, help="Output directory for the report")
    r.set_defaults(func=_cmd_run)

    v = sub.add_parser("version", help="Show version")
    v.set_defaults(func=_cmd_version)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
