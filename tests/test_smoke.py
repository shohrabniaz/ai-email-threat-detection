from __future__ import annotations

from src.email_parser import parse_email_dict


def test_end_to_end_smoke(classifier):
    """Minimal end-to-end check: a phishing-style email is flagged as a threat."""
    email = parse_email_dict(
        {
            "sender": "security@micr0soft-account.com",
            "subject": "Verify your account now",
            "body": "Confirm your password within 24 hours: http://micr0soft-account.com/verify",
        }
    )
    result = classifier.classify(email)
    assert result.category != "legitimate"
    assert result.reasons
