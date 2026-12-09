"""Pure-Python secret scrubbing, rule detection, and example-reply loaders."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"),
        "[REDACTED_PRIVATE_KEY]",
    ),
    (re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"), "[REDACTED_HF_TOKEN]"),
    (re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b"), "[REDACTED_SLACK_TOKEN]"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"), "[REDACTED_GOOGLE_KEY]"),
    (re.compile(r"\bsk-ant-[A-Za-z0-9_-]{12,}\b"), "[REDACTED_ANTHROPIC_KEY]"),
    (re.compile(r"\bsk-proj-[A-Za-z0-9_-]{12,}\b"), "[REDACTED_OPENAI_KEY]"),
    (re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    (re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"), "[REDACTED_JWT]"),
    (
        re.compile(
            r"(?im)^([A-Z0-9_]*(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL)[A-Z0-9_]*\s*=\s*)(.+)$"
        ),
        r"\1[REDACTED_ENV_VALUE]",
    ),
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
)

_RULE_LINE_RE = re.compile(
    r"^\s*(?:[-*•]\s*)?(?:always\b|never\b|do not\b|don't\b|must\b|you are\b|you should\b|rule\s*\d*\s*:)",
    re.IGNORECASE,
)


def scrub_secrets(text: str) -> tuple[str, int]:
    """Redact API tokens, JWTs, `.env` secrets, and emails from raw text.

    Returns `(cleaned_text, total_redactions)`.
    """
    cleaned = text
    total = 0
    for pattern, repl in _SECRET_PATTERNS:
        cleaned, n = pattern.subn(repl, cleaned)
        total += n
    return cleaned, total


def looks_like_rules_not_replies(lines: Sequence[str]) -> bool:
    """Return True when input reads like imperative rules (`CLAUDE.md`) rather than voice replies."""
    non_empty = [ln.strip() for ln in lines if ln.strip()]
    if not non_empty:
        return False
    hits = sum(1 for ln in non_empty if _RULE_LINE_RE.match(ln))
    return hits >= max(2, int(0.45 * len(non_empty)))


def load_example_replies(path: Path) -> tuple[list[tuple[str, str]], int]:
    """Load `(prompt, reply)` pairs from `.jsonl`, `.txt`, or `.md` with secret scrubbing.

    Returns `(pairs, total_redactions)`.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Source file not found: {path}")
    raw = path.read_text(encoding="utf-8")
    redactions = 0
    pairs: list[tuple[str, str]] = []

    if path.suffix.lower() == ".jsonl":
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                continue
            reply = str(obj.get("response") or obj.get("reply") or obj.get("text") or "").strip()
            prompt = str(obj.get("prompt") or obj.get("question") or "Reply to the user.").strip()
            if not reply:
                continue
            clean_p, n1 = scrub_secrets(prompt)
            clean_r, n2 = scrub_secrets(reply)
            redactions += n1 + n2
            pairs.append((clean_p, clean_r))
        return pairs, redactions

    # Plain text or markdown: split on blank lines if paragraphs exist, else non-empty lines
    cleaned_raw, redactions = scrub_secrets(raw)
    blocks = [b.strip() for b in re.split(r"\n\s*\n+", cleaned_raw) if b.strip()]
    if len(blocks) <= 1:
        blocks = [ln.strip() for ln in cleaned_raw.splitlines() if ln.strip()]
    for blk in blocks:
        # Strip leading markdown heading / bullet markers for cleaner voice lines
        if blk.startswith("#"):
            continue
        pairs.append(("Reply to the user.", blk))
    return pairs, redactions
