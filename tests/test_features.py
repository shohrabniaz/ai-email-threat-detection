from __future__ import annotations

from src.email_parser import parse_email_dict
from src.features import HeuristicFeatures, TextSelector, extract_features


def test_features_flag_urls_and_urgency():
    email = parse_email_dict(
        {
            "subject": "Urgent: verify your account now",
            "body": "Confirm your password immediately at http://bad.test/login",
        }
    )
    feats = extract_features(email)
    assert feats["num_urls"] == 1.0
    assert feats["has_url"] == 1.0
    assert feats["urgency_words"] >= 2
    assert feats["credential_words"] >= 1


def test_features_detect_display_mismatch_freemail():
    email = parse_email_dict(
        {"sender": "ceo@gmail.com", "display_name": "Robert King (CEO)", "subject": "x", "body": "y"}
    )
    feats = extract_features(email)
    assert feats["sender_is_freemail"] == 1.0
    assert feats["sender_display_mismatch"] == 1.0


def test_features_suspicious_attachment():
    email = parse_email_dict({"subject": "x", "body": "y", "attachments": ["invoice.exe"]})
    feats = extract_features(email)
    assert feats["has_suspicious_attachment"] == 1.0
    assert feats["num_suspicious_attachments"] == 1.0


def test_features_lottery_and_money():
    email = parse_email_dict(
        {"subject": "You won the lottery", "body": "You won USD 2,500,000 prize inheritance"}
    )
    feats = extract_features(email)
    assert feats["lottery_words"] >= 2
    assert feats["money_mentions"] >= 1


def test_transformers_return_expected_shapes():
    emails = [
        parse_email_dict({"subject": "a", "body": "b"}),
        parse_email_dict({"subject": "c", "body": "d"}),
    ]
    texts = TextSelector().fit_transform(emails)
    assert len(texts) == 2 and all(isinstance(t, str) for t in texts)
    feats = HeuristicFeatures().fit_transform(emails)
    assert len(feats) == 2 and all(isinstance(f, dict) for f in feats)
