from __future__ import annotations

import pytest

from src.email_parser import EmailParseError, parse_email_dict, parse_eml


def test_parse_dict_basic():
    email = parse_email_dict(
        {"sender": "a@b.com", "subject": "Hello", "body": "World", "attachment": "file.pdf"}
    )
    assert email.sender == "a@b.com"
    assert email.subject == "Hello"
    assert email.body == "World"
    assert email.attachments == ["file.pdf"]
    assert email.sender_domain == "b.com"
    assert "Hello" in email.text and "World" in email.text


def test_parse_dict_extracts_address_from_angle_brackets():
    email = parse_email_dict({"sender": "Robert King <ceo@firm.com>", "subject": "Hi", "body": "x"})
    assert email.sender == "ceo@firm.com"
    assert email.display_name == "Robert King"


def test_parse_dict_urls_detected():
    email = parse_email_dict(
        {"subject": "x", "body": "click http://evil.test/a and https://ok.test/b"}
    )
    assert len(email.urls) == 2


def test_parse_dict_requires_content():
    with pytest.raises(EmailParseError):
        parse_email_dict({"sender": "a@b.com"})


def test_parse_dict_rejects_non_dict():
    with pytest.raises(EmailParseError):
        parse_email_dict("not a dict")  # type: ignore[arg-type]


def test_parse_dict_rejects_bad_attachments():
    with pytest.raises(EmailParseError):
        parse_email_dict({"subject": "x", "attachments": 123})


def test_suspicious_attachment_detection():
    email = parse_email_dict({"subject": "x", "body": "y", "attachments": ["a.pdf", "b.exe"]})
    assert email.suspicious_attachments() == ["b.exe"]


def test_parse_eml_multipart_with_attachment():
    raw = (
        "From: Billing <billing@x.test>\n"
        "Subject: Invoice\n"
        'Content-Type: multipart/mixed; boundary="s"\n\n'
        "--s\nContent-Type: text/plain\n\nPlease open the file.\n"
        "--s\nContent-Type: application/octet-stream; name=\"inv.exe\"\n"
        'Content-Disposition: attachment; filename="inv.exe"\n\nXX\n--s--\n'
    )
    email = parse_eml(raw)
    assert email.sender == "billing@x.test"
    assert "open the file" in email.body.lower()
    assert "inv.exe" in email.attachments


def test_parse_eml_empty_raises():
    with pytest.raises(EmailParseError):
        parse_eml("   ")
