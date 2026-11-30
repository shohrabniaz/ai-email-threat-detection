from __future__ import annotations

import pytest

from src.email_parser import parse_email_dict

CASES = [
    (
        "bec",
        {
            "sender": "ceo@gmail.com",
            "display_name": "Robert King (CEO)",
            "subject": "Quick task",
            "body": "I'm in a meeting, please process an urgent wire transfer and keep it confidential.",
        },
    ),
    (
        "phishing",
        {
            "sender": "security@micr0soft-account.com",
            "subject": "Verify your account now",
            "body": "Unusual sign-in detected. Confirm your password within 24 hours: http://micr0soft-account.com/verify",
        },
    ),
    (
        "malicious",
        {
            "sender": "billing@invoices-secure-doc.com",
            "subject": "Invoice overdue",
            "body": "Open the attached statement and enable macros.",
            "attachment": "invoice_4821.exe",
        },
    ),
    (
        "legitimate",
        {
            "sender": "jane.doe@acme-corp.com",
            "display_name": "Jane Doe",
            "subject": "Q3 planning notes",
            "body": "Attaching the notes from our planning session. Let me know if I missed anything. Thanks.",
        },
    ),
]


def test_categories(classifier):
    assert set(classifier.categories) == {
        "legitimate", "phishing", "bec", "spam", "scam", "malicious"
    }


def test_probabilities_sum_to_one(classifier):
    result = classifier.classify(parse_email_dict(CASES[0][1]))
    assert abs(sum(result.probabilities.values()) - 1.0) < 1e-6
    assert 0.0 <= result.confidence <= 1.0
    assert result.category == max(result.probabilities, key=result.probabilities.get)


def test_reasons_present(classifier):
    result = classifier.classify(parse_email_dict(CASES[1][1]))
    assert result.reasons
    assert all(isinstance(r, str) for r in result.reasons)


@pytest.mark.parametrize("expected,payload", CASES, ids=[c[0] for c in CASES])
def test_expected_classifications(classifier, expected, payload):
    result = classifier.classify(parse_email_dict(payload))
    assert result.category == expected


def test_classify_eml(classifier, samples_dir):
    raw = (samples_dir / "phishing_example.eml").read_text(encoding="utf-8")
    result = classifier.classify_eml(raw)
    assert result.category in {"phishing", "malicious", "scam"}


def test_to_dict_shape(classifier):
    result = classifier.classify(parse_email_dict(CASES[0][1]))
    d = result.to_dict()
    assert set(d) >= {"category", "confidence", "probabilities", "reasons", "top_terms", "features"}
