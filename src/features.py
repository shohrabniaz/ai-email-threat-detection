"""Heuristic feature extraction and scikit-learn transformers.

Two signals feed the classifier:

1. Free text (subject + body) handled by a TF-IDF vectoriser.
2. Named heuristic features (URL counts, urgency/financial lexicons, sender
   anomalies, suspicious attachments) handled by a DictVectorizer.

The heuristic features are deliberately human-readable so the same values can
drive the plain-language reasoning shown to analysts.
"""

from __future__ import annotations

import re

from sklearn.base import BaseEstimator, TransformerMixin

from .email_parser import ParsedEmail, parse_email_dict

FREEMAIL_DOMAINS = {
    "gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "aol.com",
    "proton.me", "protonmail.com", "icloud.com", "gmx.com", "mail.com",
}

URGENCY_WORDS = {
    "urgent", "immediately", "now", "asap", "today", "expires", "suspended",
    "action", "required", "verify", "confirm", "warning", "alert", "final",
    "deadline", "last", "act",
}
FINANCIAL_WORDS = {
    "wire", "transfer", "payment", "invoice", "bank", "account", "funds",
    "fee", "deposit", "iban", "swift", "remittance", "payroll", "bitcoin",
    "usd", "refund",
}
CREDENTIAL_WORDS = {
    "password", "login", "credentials", "sign-in", "signin", "username",
    "verify", "validate", "reactivate", "reset", "authenticate", "mailbox",
}
GIFT_CARD_WORDS = {"gift", "card", "voucher", "itunes", "steam", "google play"}
LOTTERY_WORDS = {
    "lottery", "winner", "won", "prize", "inheritance", "beneficiary",
    "million", "compensation", "claim", "jackpot", "estate", "unclaimed",
}
MONEY_RE = re.compile(r"(\$|usd|eur|gbp|aud)\s?[\d,]+", re.IGNORECASE)
IP_URL_RE = re.compile(r"https?://\d{1,3}(?:\.\d{1,3}){3}", re.IGNORECASE)


def _ratio(count: int, total: int) -> float:
    return round(count / total, 4) if total else 0.0


def _count_words(tokens: list[str], lexicon: set[str]) -> int:
    return sum(1 for t in tokens if t in lexicon)


def extract_features(email: ParsedEmail) -> dict[str, float]:
    """Return a dict of named, human-readable numeric features."""
    text = email.text
    lower = text.lower()
    tokens = re.findall(r"[a-z0-9\-]+", lower)
    words = text.split()

    urls = email.urls
    suspicious_atts = email.suspicious_attachments()
    letters = [c for c in text if c.isalpha()]
    caps = [c for c in letters if c.isupper()]

    display_lower = email.display_name.lower()
    domain = email.sender_domain
    is_freemail = 1.0 if domain in FREEMAIL_DOMAINS else 0.0
    # Display name claims a role/brand but is sent from a free or off-domain
    # address - a classic BEC / phishing impersonation tell.
    impersonation_terms = ("ceo", "cfo", "director", "payroll", "support", "bank", "it ", "helpdesk")
    claims_authority = any(term in display_lower for term in impersonation_terms)
    display_mismatch = 1.0 if claims_authority and (is_freemail or not domain) else 0.0

    return {
        "num_urls": float(len(urls)),
        "has_url": 1.0 if urls else 0.0,
        "num_ip_urls": float(len(IP_URL_RE.findall(text))),
        "num_suspicious_attachments": float(len(suspicious_atts)),
        "has_suspicious_attachment": 1.0 if suspicious_atts else 0.0,
        "subject_len": float(len(email.subject)),
        "body_len": float(len(email.body)),
        "num_exclaim": float(text.count("!")),
        "caps_ratio": _ratio(len(caps), len(letters)),
        "urgency_words": float(_count_words(tokens, URGENCY_WORDS)),
        "financial_words": float(_count_words(tokens, FINANCIAL_WORDS)),
        "credential_words": float(_count_words(tokens, CREDENTIAL_WORDS)),
        "gift_card_mention": 1.0 if any(w in lower for w in GIFT_CARD_WORDS) and "gift" in lower else 0.0,
        "lottery_words": float(_count_words(tokens, LOTTERY_WORDS)),
        "money_mentions": float(len(MONEY_RE.findall(text))),
        "sender_is_freemail": is_freemail,
        "sender_display_mismatch": display_mismatch,
        "word_count": float(len(words)),
    }


def _as_parsed(item) -> ParsedEmail:
    if isinstance(item, ParsedEmail):
        return item
    if isinstance(item, dict):
        return parse_email_dict(item)
    raise TypeError(f"expected ParsedEmail or dict, got {type(item)!r}")


class TextSelector(BaseEstimator, TransformerMixin):
    """Pull the ``subject + body`` text out of parsed emails for TF-IDF."""

    def fit(self, X, y=None):  # noqa: N803 - sklearn API
        return self

    def transform(self, X):  # noqa: N803 - sklearn API
        return [_as_parsed(item).text for item in X]

    def get_feature_names_out(self, input_features=None):
        # The downstream vectoriser supplies the real feature names; this just
        # lets Pipeline.get_feature_names_out() chain without error.
        return ["text"]


class HeuristicFeatures(BaseEstimator, TransformerMixin):
    """Produce the named heuristic feature dicts for a DictVectorizer."""

    def fit(self, X, y=None):  # noqa: N803 - sklearn API
        return self

    def transform(self, X):  # noqa: N803 - sklearn API
        return [extract_features(_as_parsed(item)) for item in X]

    def get_feature_names_out(self, input_features=None):
        return ["heuristics"]
