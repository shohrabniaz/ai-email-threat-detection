"""Turn model signals and heuristic features into plain-language reasoning.

The brief requires that every classification is explained to a SOC analyst in
plain language. Reasoning combines two sources:

* The heuristic features that fired (links, suspicious attachments, urgency,
  sender impersonation, etc.).
* The text terms that most pushed the model toward the predicted category.
"""

from __future__ import annotations

from .email_parser import ParsedEmail

# Human-readable descriptions for notable heuristic features.
_CATEGORY_HINTS = {
    "legitimate": "No strong threat indicators were detected; the message resembles routine correspondence.",
    "phishing": "The message pressures the reader to verify credentials or follow a link, a hallmark of phishing.",
    "bec": "The message requests a payment, bank-detail change or confidential action while impersonating authority - typical of business email compromise.",
    "spam": "The message is unsolicited bulk marketing.",
    "scam": "The message promises unexpected money (lottery, inheritance, compensation) to lure the reader - an advance-fee scam pattern.",
    "malicious": "The message pushes the reader to open an attachment or link that is likely to deliver malware.",
}


def build_reasons(email: ParsedEmail, features: dict[str, float], category: str) -> list[str]:
    """Return ordered plain-language reasons for a classification."""
    reasons: list[str] = []

    hint = _CATEGORY_HINTS.get(category)
    if hint:
        reasons.append(hint)

    urls = email.urls
    if urls:
        shown = ", ".join(urls[:3])
        more = f" (+{len(urls) - 3} more)" if len(urls) > 3 else ""
        reasons.append(f"Contains {len(urls)} link(s): {shown}{more}.")

    if features.get("num_ip_urls", 0) > 0:
        reasons.append("A link uses a raw IP address instead of a domain name.")

    sus = email.suspicious_attachments()
    if sus:
        reasons.append(f"Carries risky attachment(s): {', '.join(sus)}.")

    if features.get("sender_display_mismatch", 0) > 0:
        reasons.append(
            f"The display name '{email.display_name}' claims authority but the sender "
            f"address ({email.sender or 'unknown'}) is a free or off-domain account."
        )
    elif features.get("sender_is_freemail", 0) > 0:
        reasons.append(f"Sender uses a free webmail domain ({email.sender_domain}).")

    if features.get("urgency_words", 0) >= 2:
        reasons.append("Uses urgency/pressure language (e.g. 'urgent', 'immediately', 'verify now').")

    if features.get("credential_words", 0) >= 2:
        reasons.append("Asks the reader to confirm login or password details.")

    if features.get("financial_words", 0) >= 2:
        reasons.append("References payments, wire transfers or bank account changes.")

    if features.get("gift_card_mention", 0) > 0:
        reasons.append("Requests gift cards or vouchers - a common fraud payload.")

    if features.get("lottery_words", 0) >= 2:
        reasons.append("Mentions lottery winnings, inheritance or large unexpected sums.")

    if features.get("money_mentions", 0) > 0:
        reasons.append("Cites specific monetary amounts.")

    if features.get("caps_ratio", 0) > 0.3 and features.get("body_len", 0) > 20:
        reasons.append("Heavy use of ALL-CAPS text.")

    return reasons


def describe_top_terms(terms: list[tuple[str, float]]) -> list[str]:
    """Render model term contributions as a readable list."""
    out = []
    for term, weight in terms:
        out.append(f"'{term}' (+{weight:.2f})")
    return out
