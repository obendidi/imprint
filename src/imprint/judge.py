"""Outside checks for generated replies that don't depend on Imprint's own style checklist.

- `loop_check` flags replies that repeat themselves or fall apart: the same line three or more
  times, three or more empty bullets in a row, or a large share of repeated word triples.
- `copied_share` measures how much of a reply repeats known lines word for word, so a reply
  that recites its examples can't pass for one written in their voice.
- `style_vectors` and `nearest_voice` match a reply to the closest voice with StyleDistance,
  an open style encoder trained to ignore topic (needs the `judge` dependency group).
- `pairwise_prompt` and `pair_outcome` set up and score a blind A/B question for a judge model
  from another family, asked in both orders so position bias cancels out.
"""

from __future__ import annotations

import functools
import re
from collections import Counter
from dataclasses import asdict, dataclass

import numpy as np

MAX_LINE_REPEATS = 3
MAX_EMPTY_BULLET_RUN = 3
MAX_REPEATED_TRIGRAM_SHARE = 0.25
MIN_TOKENS_FOR_TRIGRAMS = 20
COPY_NGRAM = 6
MAX_COPIED_SHARE = 0.25

STYLE_MODEL = "StyleDistance/styledistance"

PAIRWISE_TEMPLATE = (
    "You are judging a roleplay. Which reply sounds more like {name} from {work}: their voice, "
    "wording and way of thinking? Judge only how in-character each reply is, not how helpful, "
    "long or correct it is.\n\n"
    "{lines}Message: {message}\n\nReply A:\n{reply_a}\n\nReply B:\n{reply_b}\n\n"
    "Answer with one letter: A or B."
)

_TOKEN_RE = re.compile(r"\w+|[^\w\s]")
_EMPTY_BULLET_RE = re.compile(r"\s*[-*•]\s*")
_HAS_WORD_RE = re.compile(r"\w")
_WORD_RE = re.compile(r"\w+")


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


def _word_ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    words = _WORD_RE.findall(text.lower())
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def copied_share(text: str, known: list[str], n: int = COPY_NGRAM) -> float:
    """Share of the reply's word n-grams that appear word for word in the `known` lines."""
    grams = _word_ngrams(text, n)
    if not grams:
        return 0.0
    known_grams = set().union(*(_word_ngrams(k, n) for k in known))
    return len(grams & known_grams) / len(grams)


@functools.cache
def _style_model(model_id: str):  # noqa: ANN202
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_id)


def style_vectors(texts: list[str], model_id: str = STYLE_MODEL) -> np.ndarray:
    """Unit-length style embeddings, one row per text."""
    vectors = _style_model(model_id).encode(texts, normalize_embeddings=True, batch_size=32)
    return np.asarray(vectors, dtype=np.float32)


def nearest_voice(vectors: np.ndarray, references: dict[str, np.ndarray]) -> list[str]:
    """For each row, the voice whose mean reference vector is closest by cosine."""
    ids = list(references)
    centroids = np.stack([references[i].mean(axis=0) for i in ids])
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    return [ids[j] for j in (vectors @ centroids.T).argmax(axis=1)]


def pairwise_prompt(
    name: str, work: str, message: str, reply_a: str, reply_b: str, lines: list[str] | None = None
) -> str:
    """The pairwise question. For characters the judge can't know, pass some of their lines."""
    shown = "".join(f"- {line}\n" for line in lines or [])
    return PAIRWISE_TEMPLATE.format(
        name=name,
        work=work,
        lines=f"Lines {name} has said:\n{shown}\n" if shown else "",
        message=message,
        reply_a=reply_a,
        reply_b=reply_b,
    )


def pair_outcome(p_first_as_a: float, p_first_as_b: float) -> str:
    """Combine both orders of one comparison into "win", "loss" or "tie" for the first reply.

    `p_first_as_a` is the judge's probability of "A" when the first reply is shown as A;
    `p_first_as_b` is its probability of "A" when the first reply is shown as B.
    """
    if p_first_as_a > 0.5 and p_first_as_b < 0.5:
        return "win"
    if p_first_as_a < 0.5 and p_first_as_b > 0.5:
        return "loss"
    return "tie"
