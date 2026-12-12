"""Deterministic PII detection & masking — the layer that must NEVER be down.

Regex-based (emails, phones incl. Indian mobiles, SSNs, Aadhaar, PAN, IBANs,
credit cards with Luhn check, API keys, IPs) so it costs zero tokens and zero latency budget. LLM-based rails (NeMo)
sit ON TOP of this, never instead of it.
"""
import re
from dataclasses import dataclass

# Order matters: most-specific first so e.g. the phone regex can't consume
# the digit tail of an API key before the key pattern runs.
_PATTERNS: dict[str, re.Pattern] = {
    # OpenAI / Anthropic / Hugging Face / AWS / GitHub / Google / Slack credentials
    "API_KEY": re.compile(
        r"\b(sk-(?:ant-|proj-)?[A-Za-z0-9_-]{16,}|hf_[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16}"
        r"|gh[pousr]_[A-Za-z0-9]{30,}|AIza[0-9A-Za-z_-]{35}|xox[abprs]-[A-Za-z0-9-]{10,})"),
    "EMAIL": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    # International bank account number, e.g. DE89 3704 0044 0532 0130 00
    "IBAN": re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}(?:[ ]?[A-Z0-9]{1,3})?\b"),
    "PAN": re.compile(r"\b[A-Z]{3}[ABCFGHLJPT][A-Z]\d{4}[A-Z]\b"),   # India: ABCPE1234F
    "SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "CREDIT_CARD": re.compile(r"\b(?:\d[ -]?){13,16}\b"),
    # India: Aadhaar, 12 digits grouped 4-4-4 (after cards, so a card's digits never match)
    "AADHAAR": re.compile(r"(?<![\d-])(?<!\d )[2-9]\d{3}[ -]\d{4}[ -]\d{4}(?![ -]?\d)"),
    "PHONE": re.compile(
        # North-American style; a country code needs "+" or a separator, so plain
        # 11-13 digit IDs (order numbers) are not mistaken for phones ...
        r"(?<![A-Za-z0-9._-])(?:\+\d{1,3}[\s.-]?|\d{1,3}[\s.-])?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?![A-Za-z0-9])"
        # ... and Indian mobiles: +91 98765 43210 / 098765-43210 / 9876543210
        r"|(?<![A-Za-z0-9])(?:\+91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}(?![A-Za-z0-9])"),
    "IP_ADDRESS": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
}


def _luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


@dataclass
class PIIResult:
    clean_text: str
    found: dict[str, int]        # kind -> count

    @property
    def has_pii(self) -> bool:
        return bool(self.found)


def scrub(text: str) -> PIIResult:
    found: dict[str, int] = {}

    def _mask(kind: str):
        def repl(m: re.Match) -> str:
            if kind == "CREDIT_CARD":
                digits = re.sub(r"\D", "", m.group())
                if not (13 <= len(digits) <= 16 and _luhn_ok(digits)):
                    return m.group()          # not a real card → leave alone
            found[kind] = found.get(kind, 0) + 1
            return f"[{kind}_REDACTED]"
        return repl

    for kind, pattern in _PATTERNS.items():
        text = pattern.sub(_mask(kind), text)
    return PIIResult(clean_text=text, found=found)
