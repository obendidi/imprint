"""Outside checks for generated replies that don't depend on Imprint's own style checklist.

`loop_check` flags replies that repeat themselves or fall apart: the same line three or more
times, three or more empty bullets in a row, or a large share of repeated word triples.
Pure Python, so saved replies from any runtime can be re-scored the same way.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import asdict, dataclass

MAX_LINE_REPEATS = 3
MAX_EMPTY_BULLET_RUN = 3
MAX_REPEATED_TRIGRAM_SHARE = 0.25
MIN_TOKENS_FOR_TRIGRAMS = 20

_TOKEN_RE = re.compile(r"\w+|[^\w\s]")
_EMPTY_BULLET_RE = re.compile(r"\s*[-*•]\s*")
_HAS_WORD_RE = re.compile(r"\w")


@dataclass(frozen=True)
class LoopCheck:
    max_line_repeats: int
    empty_bullet_run: int
    repeated_trigram_share: float
    flagged: bool
    reasons: tuple[str, ...]

    def to_dict(self) -> dict:
        return asdict(self)


def loop_check(text: str) -> LoopCheck:
    """Flag a reply that loops or breaks into empty structure."""
    raw_lines = text.splitlines()
    worded = [ln.strip() for ln in raw_lines if _HAS_WORD_RE.search(ln)]
    max_repeats = max(Counter(worded).values(), default=0)

    bullet_run = longest = 0
    for ln in raw_lines:
        if _EMPTY_BULLET_RE.fullmatch(ln):
            bullet_run += 1
            longest = max(longest, bullet_run)
        elif ln.strip():
            bullet_run = 0

    tokens = _TOKEN_RE.findall(text.lower())
    trigrams = list(zip(tokens, tokens[1:], tokens[2:]))
    share = 0.0
    if len(tokens) >= MIN_TOKENS_FOR_TRIGRAMS:
        share = 1.0 - len(set(trigrams)) / len(trigrams)

    reasons = []
    if max_repeats >= MAX_LINE_REPEATS:
        reasons.append(f"a line repeats {max_repeats} times")
    if longest >= MAX_EMPTY_BULLET_RUN:
        reasons.append(f"{longest} empty bullets in a row")
    if share > MAX_REPEATED_TRIGRAM_SHARE:
        reasons.append(f"{share:.0%} of word triples repeat")
    return LoopCheck(
        max_line_repeats=max_repeats,
        empty_bullet_run=longest,
        repeated_trigram_share=round(share, 3),
        flagged=bool(reasons),
        reasons=tuple(reasons),
    )
