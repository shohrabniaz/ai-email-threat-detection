"""Parse raw emails into a normalised structure the model can consume.

Supports two inputs:
* RFC 822 ``.eml`` text (via the stdlib ``email`` package), and
* already-structured dictionaries (sender/subject/body/...), used by the CSV
  dataset and the JSON API.

The parser is defensive: malformed input raises :class:`EmailParseError`
rather than propagating arbitrary exceptions to callers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from email import message_from_string
from email.utils import parseaddr

URL_RE = re.compile(r"https?://[^\s\"'>)]+", re.IGNORECASE)
_SUSPICIOUS_EXT = {
    ".exe", ".scr", ".js", ".jar", ".vbs", ".bat", ".cmd", ".com", ".pif",
    ".docm", ".xlsm", ".pptm", ".zip", ".rar", ".7z", ".iso", ".img", ".htm",
    ".html", ".lnk",
}


class EmailParseError(ValueError):
    """Raised when an email cannot be parsed into a usable structure."""


@dataclass
class ParsedEmail:
    """A normalised email ready for feature extraction."""

    sender: str = ""
    display_name: str = ""
    subject: str = ""
    body: str = ""
    attachments: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        """Subject + body, the text the model is trained on."""
        return f"{self.subject}\n{self.body}".strip()

    @property
    def urls(self) -> list[str]:
        return URL_RE.findall(f"{self.subject} {self.body}")

    @property
    def sender_domain(self) -> str:
        if "@" in self.sender:
            return self.sender.rsplit("@", 1)[-1].lower().strip()
        return ""

    def suspicious_attachments(self) -> list[str]:
        out = []
        for name in self.attachments:
            lower = name.lower().strip()
            for ext in _SUSPICIOUS_EXT:
                if lower.endswith(ext):
                    out.append(name)
                    break
        return out

    def to_dict(self) -> dict:
        return {
            "sender": self.sender,
            "display_name": self.display_name,
            "subject": self.subject,
            "body": self.body,
            "attachments": list(self.attachments),
        }


def _coerce_str(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()


def parse_email_dict(data: dict) -> ParsedEmail:
    """Build a :class:`ParsedEmail` from a structured dictionary."""
    if not isinstance(data, dict):
        raise EmailParseError("email payload must be an object")

    subject = _coerce_str(data.get("subject"))
    body = _coerce_str(data.get("body") or data.get("message") or data.get("text"))
    sender = _coerce_str(data.get("sender") or data.get("from"))
    display = _coerce_str(data.get("display_name"))

    if sender and ("<" in sender or not display):
        parsed_display, parsed_addr = parseaddr(sender)
        if parsed_addr:
            sender = parsed_addr
            display = display or parsed_display

    attachments = data.get("attachments")
    if attachments is None:
        single = _coerce_str(data.get("attachment"))
        attachments = [single] if single else []
    elif isinstance(attachments, str):
        attachments = [attachments] if attachments.strip() else []
    elif isinstance(attachments, (list, tuple)):
        attachments = [_coerce_str(a) for a in attachments if _coerce_str(a)]
    else:
        raise EmailParseError("attachments must be a string or list")

    if not subject and not body:
        raise EmailParseError("email must contain a subject or body")

    return ParsedEmail(
        sender=sender,
        display_name=display,
        subject=subject,
        body=body,
        attachments=list(attachments),
    )


def parse_eml(raw: str) -> ParsedEmail:
    """Parse an RFC 822 ``.eml`` string into a :class:`ParsedEmail`."""
    if not isinstance(raw, str) or not raw.strip():
        raise EmailParseError("empty email content")

    try:
        msg = message_from_string(raw)
    except Exception as exc:  # pragma: no cover - stdlib rarely raises here
        raise EmailParseError(f"could not parse email: {exc}") from exc

    display, addr = parseaddr(msg.get("From", ""))
    subject = _coerce_str(msg.get("Subject"))

    body_parts: list[str] = []
    attachments: list[str] = []
    if msg.is_multipart():
        for part in msg.walk():
            disposition = str(part.get("Content-Disposition", ""))
            filename = part.get_filename()
            if filename:
                attachments.append(filename)
                continue
            if part.get_content_type() == "text/plain" and "attachment" not in disposition:
                body_parts.append(_decode_part(part))
    else:
        body_parts.append(_decode_part(msg))

    body = "\n".join(p for p in body_parts if p).strip()

    if not subject and not body:
        raise EmailParseError("email must contain a subject or body")

    return ParsedEmail(
        sender=_coerce_str(addr),
        display_name=_coerce_str(display),
        subject=subject,
        body=body,
        attachments=attachments,
    )


def _decode_part(part) -> str:
    try:
        payload = part.get_payload(decode=True)
        if payload is None:
            return _coerce_str(part.get_payload())
        charset = part.get_content_charset() or "utf-8"
        return payload.decode(charset, errors="replace")
    except Exception:
        return _coerce_str(part.get_payload())
