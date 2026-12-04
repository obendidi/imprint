"""The 4-point style checklist used by the voice benchmark. Pure Python, so any runtime can score replies the same way."""

from __future__ import annotations

import re

FLUFF_RE = re.compile(
    r"\b(certainly|sure!|great question|happy to help|wonderful|thrilled|delighted|simply|seamlessly|significantly)\b",
    re.IGNORECASE,
)


def score_style_rubric(text: str) -> float:
    """Deterministic 4-point rubric measuring learned voice habits (0.0 to 1.0)."""
    clean = text.strip()
    if not clean:
        return 0.0
    lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    score = 0.0
    # 1. No pleasantry / AI fluff
    if not FLUFF_RE.search(clean):
        score += 0.25
    # 2. Explicit "Next step:" line
    if re.search(r"next step\s*:", clean, re.IGNORECASE):
        score += 0.25
    # 3. Concise bullet structure
    if any(ln.startswith(("-", "•", "*")) for ln in lines):
        score += 0.25
    # 4. Tight length (<= 115 words) and conclusion on line 1 (<= 28 words)
    words = clean.split()
    first_words = lines[0].split() if lines else []
    if 12 <= len(words) <= 115 and len(first_words) <= 28:
        score += 0.25
    return score
