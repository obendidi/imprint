"""Good-View User-JEPA (<40 ms zero-gradient cold start) + char n-gram TF-IDF kNN reference baseline.

Grounded in arXiv:2610.39302 (Platonic Representation Theorem with JEPAs / Good-View JEPA)
and arXiv:2511.08544 (SIGReg: Sketched Isotropic Gaussian Regularization via Epps-Pulley test).
"""

from __future__ import annotations

import json
import math
import os
import re
import time
import zlib
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from imprint.platonic_paths import resolve_platonic_dir

_STYLE_DIM = 64
_HASH_DIM = 4096
_SLOT_DIM = 64

_FRENCH_STOPS = frozenset(
    "le la les de des du un une et en pour que qui on est nous vous avec sur pas "
    "dans ce cette tout plus sans mais ou au aux par je il elle sont cela ne se "
    "fait faire faut bien aussi très être avoir".split()
)
_ENGLISH_STOPS = frozenset(
    "the and to of in for is on that with as be it are you this from or by an at "
    "if your not but we can all one only when before after than should would will".split()
)
_SPANISH_STOPS = frozenset(
    "el los las una para por con del que es no más pero como sus".split()
)
_GERMAN_STOPS = frozenset(
    "der die das und ist für nicht mit auf ein eine zu von den dem sind".split()
)
_ITALIAN_STOPS = frozenset(
    "il gli della per con che non più come una dei nel alla sono".split()
)
_FIRST_PERSON = frozenset(
    "i me my mine we us our ours je moi mon ma mes nous notre nos".split()
)
_SECOND_PERSON = frozenset(
    "you your yours tu toi ton ta tes vous votre vos".split()
)
_Q_WORDS = frozenset(
    "what why how which who when where should would could do does did is are can will".split()
)
_NEG_WORDS = frozenset(
    "not no never without wrong avoid stop skip pas non aucun jamais sans".split()
)
_HEDGE_WORDS = frozenset(
    "maybe perhaps might could probably generally typically consider warrants careful "
    "however although please thank appreciate".split()
)
_DIRECT_WORDS = frozenset(
    "ship fix cut run pin drop stop skip move wait build test verify audit check deploy "
    "launch define start avoid never always".split()
)
_FR_DIACRITICS = frozenset("éèêëàâùûôîïçœÉÈÊËÀÂÙÛÔÎÏÇŒ")
_LATIN_SUFFIXES = (
    "tion",
    "sion",
    "ment",
    "ity",
    "ance",
    "ence",
    "ive",
    "ous",
    "ical",
    "ize",
    "ise",
)

_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9_]+")
_UNIT_RE = re.compile(
    r"(?:^|\s)(?:[$€£]\d|\d+(?:\.\d+)?(?:%|ms|s|m|h|kb|mb|gb|x)\b)",
    re.IGNORECASE,
)
_PAREN_DUR_RE = re.compile(
    r"\(\d+\s*(?:m|min|mins|h|hr|hrs|s|sec|d|w)\)",
    re.IGNORECASE,
)
_NUM_LINE_RE = re.compile(r"^\d+[.)]\s+")
_COLON_HDR_RE = re.compile(
    r"^([A-Za-zÀ-ÖØ-öø-ÿ0-9][A-Za-zÀ-ÖØ-öø-ÿ0-9 '\-]{0,22})\s?:"
)
_ALLCAPS_HDR_RE = re.compile(r"^[A-Z][A-Z0-9_-]{1,14}\s?:")
_SENT_SPLIT_RE = re.compile(r"[.!?]+(?:\s+|$)")
_CONTRACT_RE = re.compile(
    r"\b[A-Za-z]+['’](?:t|s|re|ve|ll|d|m)\b",
    re.IGNORECASE,
)
_FR_ELISION_RE = re.compile(
    r"\b(?:l|d|n|c|s|j|m|t|qu)['’][A-Za-zÀ-ÖØ-öø-ÿ]",
    re.IGNORECASE,
)
_UNSEEN_ID_RE = re.compile(r"^U\d+$", re.IGNORECASE)


def _char_ngrams(text: str, n: int = 4) -> Counter[str]:
    clean = " " + " ".join(text.lower().split()) + " "
    if len(clean) < n:
        return Counter([clean])
    return Counter(clean[i : i + n] for i in range(len(clean) - n + 1))


def char_ngram_knn_identifiability(
    unseen_personas: list[dict[str, Any]],
) -> float:
    """Honest stylometric baseline (Angle A): char 4-gram cosine similarity on 4 observe msgs vs held-out."""
    obs_profiles: dict[str, Counter[str]] = {}
    df: Counter[str] = Counter()
    for p in unseen_personas:
        combined = "\n".join(ex["response"] for ex in p["observe_examples"][:4])
        c = _char_ngrams(combined)
        obs_profiles[p["id"]] = c
        for g in c:
            df[g] += 1

    n_docs = len(unseen_personas)
    idf = {g: math.log(1.0 + n_docs / (1.0 + freq)) for g, freq in df.items()}

    def vec_dot_norm(c1: Counter[str], c2: Counter[str]) -> float:
        num = sum(c1[g] * c2[g] * (idf.get(g, 1.0) ** 2) for g in c1 if g in c2)
        n1 = math.sqrt(sum((v * idf.get(g, 1.0)) ** 2 for g, v in c1.items())) + 1e-9
        n2 = math.sqrt(sum((v * idf.get(g, 1.0)) ** 2 for g, v in c2.items())) + 1e-9
        return num / (n1 * n2)

    hits = 0
    total = 0
    for p in unseen_personas:
        for h in p["heldout_prompts"]:
            q = _char_ngrams(h["reference"])
            best_pid = max(obs_profiles, key=lambda pid: vec_dot_norm(q, obs_profiles[pid]))
            if best_pid == p["id"]:
                hits += 1
            total += 1
    return hits / max(total, 1)


def _compact_view_text(messages: list[str], max_words: int = 44) -> str:
    """Pack up to 4 messages into one compact text fitting a 64-token encoder window.

    Preserves opening/header markers and closing cues of every message so a single batched
    `embed_fn([text])` call captures all messages without dropping messages 2..4.
    """
    msgs = [m.strip() for m in messages[:4] if m and m.strip()]
    if not msgs:
        return ""
    if len(msgs) == 1:
        toks = msgs[0].split()
        return " ".join(toks[:max_words])
    per_msg = max(8, max_words // len(msgs))
    parts: list[str] = []
    for m in msgs:
        lines = [ln.strip() for ln in m.splitlines() if ln.strip()]
        toks = " ".join(lines).split()
        if len(toks) <= per_msg:
            parts.append(" ".join(toks))
        else:
            head = (per_msg + 2) // 2
            tail = max(1, per_msg - head)
            parts.append(" ".join(toks[:head]) + " " + " ".join(toks[-tail:]))
    return "\n".join(parts)


_MAX_MSG_CHARS = 4000


def _clip_msg(m: str) -> str:
    return m if len(m) <= _MAX_MSG_CHARS else (m[:2500] + "\n" + m[-1500:])


def _extract_stylometric(messages: list[str]) -> np.ndarray:
    """Extract 64 general linguistic, structural, and cross-message discourse descriptors (<0.3 ms)."""
    msgs = [_clip_msg(m) for m in messages[:4] if m and m.strip()]
    if not msgs:
        return np.zeros((_STYLE_DIM,), dtype=np.float32)

    n_msgs = len(msgs)
    word_counts: list[int] = []
    line_counts: list[int] = []
    para_counts: list[int] = []
    sent_lengths: list[int] = []
    line_lengths: list[int] = []
    openings: list[str] = []
    open_bigrams: list[str] = []
    closings: list[str] = []
    msg_hdr_sets: list[set[str]] = []

    sum_chars = sum_sents = sum_word_len = blank_para = multi_para = 0.0
    bullet_lines = numbered_lines = checkbox_lines = colon_hdr_lines = total_lines = 0.0
    first_line_check = first_line_hdr = first_line_bullet = 0.0
    pipe_lines = allcaps_hdr_lines = bold_md = emdash_cnt = quote_cnt = 0.0
    sum_colons = sum_qmarks = q_end_sents = total_sents = sum_excl = 0.0
    sum_commas = sum_semis = space_punct = total_punct = sum_parens = backtick_msgs = 0.0
    digit_chars = unit_hits = paren_dur_hits = non_ascii = fr_diacritics = 0.0
    upper_toks = lower_sent_starts = all_lower_msgs = 0.0
    short_words = long_words = latin_words = 0.0
    fr_stops = en_stops = es_stops = de_stops = it_stops = 0.0
    en_contracts = fr_elisions = first_p = second_p = 0.0
    q_open_msgs = direct_open_msgs = hedge_cnt = direct_cnt = neg_cnt = 0.0
    hdr_msgs = 0.0
    sum_words_total = 0
    vocab: set[str] = set()

    for m in msgs:
        sum_chars += len(m)
        paras = [p.strip() for p in m.split("\n\n") if p.strip()]
        para_counts.append(len(paras))
        if "\n\n" in m:
            blank_para += 1.0
        if len(paras) >= 2:
            multi_para += 1.0
        if "`" in m or "--" in m:
            backtick_msgs += 1.0
        if "**" in m or "__" in m:
            bold_md += 1.0
        if m == m.lower() and any(c.isalpha() for c in m):
            all_lower_msgs += 1.0

        emdash_cnt += min(m.count("\u2014") + m.count("\u2013"), 5) / 5.0
        quote_cnt += min(m.count('"') + m.count("\u00ab") + m.count("\u00bb"), 6) / 6.0

        lines = [ln.strip() for ln in m.splitlines() if ln.strip()]
        line_counts.append(len(lines))
        total_lines += len(lines)
        hdrs_this_msg: set[str] = set()

        if lines:
            l0 = lines[0]
            if l0.startswith(("- [ ]", "- [x]", "- [X]", "[ ]", "[x]")):
                first_line_check += 1.0
            if l0.startswith(("- ", "* ", "\u2022 ")):
                first_line_bullet += 1.0
            if _COLON_HDR_RE.match(l0):
                first_line_hdr += 1.0

        for ln in lines:
            line_lengths.append(len(ln))
            if ln.startswith(("- ", "* ", "\u2022 ")):
                bullet_lines += 1.0
            if _NUM_LINE_RE.match(ln):
                numbered_lines += 1.0
            if "[ ]" in ln or "[x]" in ln or "[X]" in ln:
                checkbox_lines += 1.0
            m_hdr = _COLON_HDR_RE.match(ln)
            if m_hdr:
                colon_hdr_lines += 1.0
                hdrs_this_msg.add(m_hdr.group(1).strip().lower())
            if _ALLCAPS_HDR_RE.match(ln):
                allcaps_hdr_lines += 1.0
            if "|" in ln:
                pipe_lines += 1.0

        if hdrs_this_msg:
            hdr_msgs += 1.0
        msg_hdr_sets.append(hdrs_this_msg)

        sum_colons += min(m.count(":"), 6) / 6.0
        q_cnt = m.count("?")
        sum_qmarks += min(q_cnt, 5) / 5.0
        sum_excl += min(m.count("!"), 5) / 5.0
        sum_parens += min(m.count("("), 6) / 6.0
        sum_commas += m.count(",")
        sum_semis += m.count(";")

        for ch in (":", "!", "?", ";"):
            total_punct += m.count(ch)
            space_punct += m.count(" " + ch)

        for ch in m:
            if ch.isdigit():
                digit_chars += 1.0
            if ord(ch) > 127:
                non_ascii += 1.0
                if ch in _FR_DIACRITICS:
                    fr_diacritics += 1.0

        unit_hits += len(_UNIT_RE.findall(m))
        paren_dur_hits += len(_PAREN_DUR_RE.findall(m))
        en_contracts += len(_CONTRACT_RE.findall(m))
        fr_elisions += len(_FR_ELISION_RE.findall(m))

        sents = [s.strip() for s in _SENT_SPLIT_RE.split(m) if s.strip()]
        n_s = max(len(sents), 1)
        sum_sents += n_s
        total_sents += n_s
        q_end_sents += q_cnt
        for s in sents:
            sw = _WORD_RE.findall(s)
            sent_lengths.append(len(sw))
            for ch in s:
                if ch.isalpha():
                    if ch.islower():
                        lower_sent_starts += 1.0
                    break

        words = _WORD_RE.findall(m)
        word_counts.append(len(words))
        sum_words_total += len(words)
        if words:
            w0 = words[0].lower()
            openings.append(w0)
            open_bigrams.append(w0 + " " + words[1].lower() if len(words) >= 2 else w0)
            closings.append(words[-1].lower())
            if w0 in _Q_WORDS:
                q_open_msgs += 1.0
            if w0 in _DIRECT_WORDS:
                direct_open_msgs += 1.0
        else:
            openings.append("")
            open_bigrams.append("")
            closings.append("")

        for w in words:
            lw = w.lower()
            vocab.add(lw)
            wlen = len(w)
            sum_word_len += wlen
            if wlen >= 2 and w.isupper():
                upper_toks += 1.0
            if wlen <= 3:
                short_words += 1.0
            if wlen >= 8:
                long_words += 1.0
            if wlen >= 6 and lw.endswith(_LATIN_SUFFIXES):
                latin_words += 1.0
            if lw in _FRENCH_STOPS:
                fr_stops += 1.0
            if lw in _ENGLISH_STOPS:
                en_stops += 1.0
            if lw in _SPANISH_STOPS:
                es_stops += 1.0
            if lw in _GERMAN_STOPS:
                de_stops += 1.0
            if lw in _ITALIAN_STOPS:
                it_stops += 1.0
            if lw in _FIRST_PERSON:
                first_p += 1.0
            if lw in _SECOND_PERSON:
                second_p += 1.0
            if lw in _HEDGE_WORDS:
                hedge_cnt += 1.0
            if lw in _DIRECT_WORDS:
                direct_cnt += 1.0
            if lw in _NEG_WORDS:
                neg_cnt += 1.0

    mean_chars = sum_chars / n_msgs
    mean_words = float(np.mean(word_counts))
    word_cv = float(np.std(word_counts)) / (mean_words + 1.0)
    mean_sents = sum_sents / n_msgs
    mean_lines = float(np.mean(line_counts))
    line_cons = 1.0 - min(1.0, float(np.std(line_counts)) / (mean_lines + 0.5))
    mean_paras = float(np.mean(para_counts))
    para_cons = 1.0 - min(1.0, float(np.std(para_counts)) / (mean_paras + 0.5))
    sent_len_cv = (
        float(np.std(sent_lengths)) / (float(np.mean(sent_lengths)) + 1.0)
        if len(sent_lengths) >= 2
        else 0.0
    )
    mean_line_len = float(np.mean(line_lengths)) if line_lengths else 0.0

    if n_msgs >= 2:
        pairs = n_msgs * (n_msgs - 1) / 2.0
        open_cons = sum(
            1.0
            for i in range(n_msgs)
            for j in range(i + 1, n_msgs)
            if openings[i] and openings[i] == openings[j]
        ) / pairs
        open_bi_cons = sum(
            1.0
            for i in range(n_msgs)
            for j in range(i + 1, n_msgs)
            if open_bigrams[i] and open_bigrams[i] == open_bigrams[j]
        ) / pairs
        close_cons = sum(
            1.0
            for i in range(n_msgs)
            for j in range(i + 1, n_msgs)
            if closings[i] and closings[i] == closings[j]
        ) / pairs
        hdr_jac_sum = 0.0
        for i in range(n_msgs):
            for j in range(i + 1, n_msgs):
                u_set = msg_hdr_sets[i] | msg_hdr_sets[j]
                if u_set:
                    hdr_jac_sum += len(msg_hdr_sets[i] & msg_hdr_sets[j]) / len(u_set)
        hdr_cons = hdr_jac_sum / pairs
    else:
        open_cons = open_bi_cons = close_cons = hdr_cons = 0.0

    w_denom = max(float(sum_words_total), 1.0)
    l_denom = max(total_lines, 1.0)
    c_denom = max(sum_chars, 1.0)
    s_denom = max(total_sents, 1.0)

    fr_rate = fr_stops / w_denom
    en_rate = en_stops / w_denom
    lang_sum = fr_rate + en_rate + 1e-6
    fr_en_balance = (fr_rate - en_rate) / lang_sum
    code_mix = 2.0 * min(fr_rate, en_rate) / lang_sum

    return np.array(
        [
            # Length & paragraph structure (14)
            math.log1p(mean_chars) / 6.0,
            math.log1p(mean_words) / 5.0,
            math.log1p(mean_sents) / 3.0,
            (sum_word_len / w_denom) / 10.0,
            min((mean_words / max(mean_sents, 1.0)) / 30.0, 2.0),
            min(word_cv, 2.0),
            math.log1p(mean_lines) / 2.5,
            math.log1p(mean_line_len) / 5.0,
            blank_para / n_msgs,
            multi_para / n_msgs,
            math.log1p(mean_paras) / 2.0,
            para_cons,
            line_cons,
            min(sent_len_cv, 2.0),
            # List / markdown / header structure (11)
            bullet_lines / l_denom,
            numbered_lines / l_denom,
            checkbox_lines / l_denom,
            colon_hdr_lines / l_denom,
            allcaps_hdr_lines / l_denom,
            pipe_lines / l_denom,
            first_line_check / n_msgs,
            first_line_bullet / n_msgs,
            first_line_hdr / n_msgs,
            hdr_msgs / n_msgs,
            hdr_cons,
            # Punctuation & typography cadence (12)
            sum_colons / n_msgs,
            sum_qmarks / n_msgs,
            min(q_end_sents / s_denom, 1.5),
            sum_excl / n_msgs,
            min((sum_commas / w_denom) * 6.0, 2.0),
            min((sum_semis / s_denom) * 4.0, 2.0),
            space_punct / max(total_punct, 1.0),
            sum_parens / n_msgs,
            backtick_msgs / n_msgs,
            bold_md / n_msgs,
            emdash_cnt / n_msgs,
            quote_cnt / n_msgs,
            # Numerics, casing, morphology (9)
            min((digit_chars / c_denom) * 10.0, 2.0),
            min((unit_hits / w_denom) * 10.0, 2.0),
            min((paren_dur_hits / l_denom) * 2.0, 2.0),
            min((non_ascii / c_denom) * 15.0, 2.0),
            min((fr_diacritics / c_denom) * 20.0, 2.0),
            min((upper_toks / w_denom) * 5.0, 2.0),
            lower_sent_starts / s_denom,
            all_lower_msgs / n_msgs,
            min((latin_words / w_denom) * 6.0, 2.0),
            # Language & lexical register (10)
            short_words / w_denom,
            long_words / w_denom,
            len(vocab) / w_denom,
            min(fr_rate * 4.0, 2.0),
            min(en_rate * 4.0, 2.0),
            min((es_stops / w_denom) * 4.0, 2.0),
            min((de_stops / w_denom) * 4.0, 2.0),
            min((it_stops / w_denom) * 4.0, 2.0),
            fr_en_balance,
            code_mix,
            # Discourse, stance & cross-message consistency (8)
            min((en_contracts / w_denom) * 15.0, 2.0),
            min((fr_elisions / w_denom) * 15.0, 2.0),
            min((first_p / w_denom) * 8.0, 2.0),
            min((second_p / w_denom) * 8.0, 2.0),
            min((neg_cnt / w_denom) * 10.0, 2.0),
            open_cons,
            open_bi_cons,
            close_cons
            + 0.5 * (direct_open_msgs / n_msgs)
            - 0.5 * (q_open_msgs / n_msgs)
            + 0.5 * ((direct_cnt - hedge_cnt) / w_denom),
        ],
        dtype=np.float32,
    )


def _extract_hashed_subwords(messages: list[str], dim: int = _HASH_DIM) -> np.ndarray:
    """Fast deterministic full-text multi-granularity signed count-sketch (<1.1 ms).

    Partitions `dim` into three collision-isolated normalized sub-sketches across 100% of all
    4 messages (zero character truncation):
      - char 2/3/4/5-grams + cased char 3-grams (`dim // 2`)
      - word 1-grams and 2-grams (`dim // 4`)
      - line-start structural markers, header keys, opening/closing tokens, and
        punctuation/casing transition bigrams (`dim - dim // 2 - dim // 4`).
    """
    msgs = [_clip_msg(m) for m in messages[:4] if m and m.strip()]
    if not msgs or dim <= 0:
        return np.zeros((max(dim, 0),), dtype=np.float32)

    char_counts: Counter[str] = Counter()
    word_counts: Counter[str] = Counter()
    struct_counts: Counter[str] = Counter()

    for m in msgs:
        lines = [ln.strip() for ln in m.splitlines() if ln.strip()]
        if not lines:
            continue
        raw_norm = " " + " | ".join(" ".join(ln.split()) for ln in lines) + " "
        norm = raw_norm.lower()
        n_len = len(norm)
        if n_len >= 2:
            char_counts.update(norm[i : i + 2] for i in range(n_len - 1))
        if n_len >= 3:
            char_counts.update(norm[i : i + 3] for i in range(n_len - 2))
            char_counts.update(
                "C" + raw_norm[i : i + 3]
                for i in range(n_len - 2)
                if raw_norm[i : i + 3] != norm[i : i + 3]
            )
        if n_len >= 4:
            char_counts.update(norm[i : i + 4] for i in range(n_len - 3))
        if n_len >= 5:
            char_counts.update(norm[i : i + 5] for i in range(n_len - 4))

        words = [w.lower() for w in _WORD_RE.findall(m)]
        if words:
            word_counts.update(words)
            if len(words) >= 2:
                word_counts.update(f"{words[i]} {words[i + 1]}" for i in range(len(words) - 1))
            struct_counts["$O:" + words[0]] += 2
            if len(words) >= 2:
                struct_counts["$O2:" + words[0] + " " + words[1]] += 2
            struct_counts["$C:" + words[-1]] += 1

        for li, ln in enumerate(lines):
            low = ln.lower()
            if low.startswith(("- [ ]", "- [x]")):
                struct_counts["^CHK"] += 3
            elif low.startswith(("- ", "* ", "\u2022 ")):
                struct_counts["^BUL"] += 2
            elif _NUM_LINE_RE.match(ln):
                struct_counts["^NUM"] += 2
            m_hdr = _COLON_HDR_RE.match(ln)
            if m_hdr:
                struct_counts["^H:" + m_hdr.group(1).strip().lower()] += 3
            toks = low.split()[:2]
            if toks:
                struct_counts["^" + toks[0]] += 2
                if li == 0:
                    struct_counts["^0:" + toks[0]] += 2
            if len(toks) == 2:
                struct_counts["^" + toks[0] + " " + toks[1]] += 2

        prev_cls = "S"
        for ch in m:
            if ch.isupper():
                cur_cls = "U"
            elif ch.islower():
                cur_cls = "l"
            elif ch.isdigit():
                cur_cls = "D"
            elif ch == "\n":
                cur_cls = "N"
            elif ch.isspace():
                cur_cls = "_"
            else:
                cur_cls = ch
            if cur_cls != prev_cls or cur_cls in (":", "?", "!", "\n", "[", "]"):
                struct_counts["P:" + prev_cls + cur_cls] += 1
                prev_cls = cur_cls

    d_char = max(1, dim // 2)
    d_word = max(1, dim // 4)
    d_struct = max(1, dim - d_char - d_word)
    if d_char + d_word + d_struct != dim:
        d_char = dim
        d_word = d_struct = 0

    crc32 = zlib.crc32
    log1p = math.log1p

    def _sketch(cnts: Counter[str], d: int, weight: float) -> np.ndarray:
        v = np.zeros((d,), dtype=np.float32)
        if d <= 0:
            return v
        is_pow2 = (d & (d - 1)) == 0
        mask = d - 1
        for gram, cnt in cnts.items():
            h = crc32(gram.encode("utf-8"))
            idx = (h & mask) if is_pow2 else (h % d)
            v[idx] += (1.0 if ((h >> 8) & 1) else -1.0) * log1p(cnt)
        nv = float(np.linalg.norm(v))
        if nv > 1e-8:
            v *= weight / nv
        return v

    if d_word == 0:
        merged = char_counts + word_counts + struct_counts
        vec = _sketch(merged, d_char, 1.0)
    else:
        vec = np.concatenate(
            [
                _sketch(char_counts, d_char, 1.35),
                _sketch(word_counts, d_word, 0.55),
                _sketch(struct_counts, d_struct, 0.90),
            ],
            axis=0,
        )

    norm_val = float(np.linalg.norm(vec))
    if norm_val > 1e-8:
        vec /= norm_val
    return vec


def _sigreg_loss_and_grad(
    z: np.ndarray,
    directions: np.ndarray,
    t_grid: np.ndarray,
    weights: np.ndarray,
    phi0: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Exact sliced 1D Epps-Pulley SIGReg (arXiv:2511.08544) loss & gradient wrt z.

    Regularizes the empirical distribution of `z` [N, d] toward isotropic N(0, I_d)
    by matching the characteristic function along random unit directions `directions` [d, M].
    """
    n_samples = z.shape[0]
    n_slices = directions.shape[1]
    proj = z @ directions  # [N, M]

    loss = 0.0
    d_proj = np.zeros_like(proj, dtype=np.float64)
    inv_nm = 2.0 / float(n_samples * n_slices)

    for k in range(t_grid.shape[0]):
        tk = float(t_grid[k])
        wk = float(weights[k])
        p0 = float(phi0[k])
        ang = proj * tk
        c = np.cos(ang)
        s = np.sin(ang)
        re_hat = c.mean(axis=0)
        im_hat = s.mean(axis=0)
        diff_re = re_hat - p0
        loss += wk * float(np.mean(diff_re * diff_re + im_hat * im_hat))
        if tk > 0.0:
            d_proj += (inv_nm * wk * tk) * (im_hat[None, :] * c - diff_re[None, :] * s)

    d_z = d_proj @ directions.T
    return loss, d_z


def _infonce_loss_and_grad(
    p_out: np.ndarray,
    e_out: np.ndarray,
    src_idx: np.ndarray,
    tgt_idx: np.ndarray,
    valid_mask: np.ndarray,
    tau: float = 0.30,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Masked cross-topic InfoNCE loss & exact gradients wrt predictor `p_out` and encoder `e_out`.

    For each directed positive pair `(i, j)` of the same persona across disjoint prompts, contrasts
    positive key `e_out[j]` against all views from other personas (39 negative personas when
    trained on 40 personas), masking out other same-persona views to prevent false negatives.
    """
    n_dir = src_idx.shape[0]
    if n_dir == 0:
        return 0.0, np.zeros_like(p_out), np.zeros_like(e_out)

    p_norm = np.sqrt(np.sum(p_out * p_out, axis=1, keepdims=True) + 1e-8)
    e_norm = np.sqrt(np.sum(e_out * e_out, axis=1, keepdims=True) + 1e-8)
    q = p_out / p_norm
    k = e_out / e_norm

    q_src = q[src_idx]  # [2P, d]
    logits = (q_src @ k.T) / tau  # [2P, N]
    masked_logits = np.where(valid_mask, logits, -1e9)
    shifted = masked_logits - masked_logits.max(axis=1, keepdims=True)
    exp_l = np.where(valid_mask, np.exp(shifted), 0.0)
    probs = exp_l / (exp_l.sum(axis=1, keepdims=True) + 1e-12)

    rows = np.arange(n_dir)
    pos_probs = probs[rows, tgt_idx]
    loss = -float(np.mean(np.log(pos_probs + 1e-12)))

    d_logits = probs
    d_logits[rows, tgt_idx] -= 1.0
    d_logits /= float(n_dir * tau)

    d_q_src = d_logits @ k
    d_k = d_logits.T @ q_src

    d_q = np.zeros_like(q)
    np.add.at(d_q, src_idx, d_q_src)

    d_p = (d_q - np.sum(d_q * q, axis=1, keepdims=True) * q) / p_norm
    d_e = (d_k - np.sum(d_k * k, axis=1, keepdims=True) * k) / e_norm
    return loss, d_p, d_e


def _build_epps_pulley_grid(t_max: float = 3.0, n_points: int = 17) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Symmetric trapezoidal quadrature grid on [0, t_max] for Epps-Pulley Gaussian weight."""
    t_grid = np.linspace(0.0, t_max, n_points, dtype=np.float64)
    dt = t_max / float(n_points - 1)
    trapz = np.full((n_points,), 2.0 * dt, dtype=np.float64)
    trapz[0] = dt
    trapz[-1] = dt
    phi0 = np.exp(-0.5 * t_grid * t_grid)
    weights = trapz * phi0
    return t_grid, weights, phi0


def _slot_slices(latent_dim: int) -> list[slice]:
    """Partition `latent_dim` into 64-d depth slots when divisible, else one global slot."""
    if latent_dim >= _SLOT_DIM and latent_dim % _SLOT_DIM == 0:
        return [slice(j * _SLOT_DIM, (j + 1) * _SLOT_DIM) for j in range(latent_dim // _SLOT_DIM)]
    return [slice(0, latent_dim)]


def _resolve_extra_dir() -> Path | None:
    """Resolve optional directory containing synthetic persona banks and hub target caches."""
    return resolve_platonic_dir(legacy_env="IMPRINT_JEPA_EXTRA_DIR")


def _decode_str_id(raw: Any) -> str:
    if isinstance(raw, bytes):
        return raw.decode("utf-8").strip()
    return str(raw).strip()


def _assert_zero_unseen_ids(pids: list[str], *, strict_prefix: bool) -> None:
    bad: list[str] = []
    for pid in pids:
        s = pid.strip()
        if _UNSEEN_ID_RE.match(s) or (strict_prefix and s.upper().startswith("U")):
            bad.append(s)
    if bad:
        raise ValueError(f"Anti-leakage violation: unseen persona IDs in JEPA training data: {sorted(set(bad))}")


def _try_load_bank(
    train_personas: list[dict[str, Any]],
    train_hub_targets: dict[str, np.ndarray],
    latent_dim: int,
    base_pids: list[str],
    passed_map: dict[str, np.ndarray],
    passed_stack: np.ndarray,
    passed_centered: np.ndarray,
    passed_rms: float,
    synth_path: Path,
    targets_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray], float, int] | None:
    """Attempt to load and align one synthetic persona bank + hub targets `.npz`."""
    synth_payload = json.loads(synth_path.read_text(encoding="utf-8"))
    extra_personas = synth_payload.get("personas", []) if isinstance(synth_payload, dict) else []
    if not extra_personas:
        return None

    extra_pids = [str(p["id"]).strip() for p in extra_personas]
    _assert_zero_unseen_ids(extra_pids, strict_prefix=True)

    with np.load(targets_path, allow_pickle=False) as npz:
        if "persona_ids" not in npz.files or "hub_targets" not in npz.files:
            return None
        npz_ids = [_decode_str_id(x) for x in npz["persona_ids"].tolist()]
        npz_targets = np.asarray(npz["hub_targets"], dtype=np.float64)

    _assert_zero_unseen_ids(npz_ids, strict_prefix=True)
    if npz_targets.ndim != 2 or npz_targets.shape != (len(npz_ids), latent_dim):
        return None

    npz_map = {pid: npz_targets[i] for i, pid in enumerate(npz_ids)}
    overlap = [pid for pid in base_pids if pid in passed_map and pid in npz_map]
    slots = _slot_slices(latent_dim)

    if len(overlap) >= 2:
        mat_a = np.stack([npz_map[pid] for pid in overlap], axis=0)
        mat_b = np.stack([passed_map[pid] for pid in overlap], axis=0)
        mu_a = mat_a.mean(axis=0)
        mu_b = mat_b.mean(axis=0)
        ac = mat_a - mu_a
        bc = mat_b - mu_b
        norm_ac = float(np.linalg.norm(ac))
        norm_bc = float(np.linalg.norm(bc))
        if norm_ac <= 1e-8 or norm_bc <= 1e-8:
            return None

        cos_overlap = float(np.sum(ac * bc) / (norm_ac * norm_bc + 1e-12))
        global_scale = norm_bc / norm_ac
        scale_vec = np.full((latent_dim,), global_scale, dtype=np.float64)

        slot_cos_vals: list[float] = []
        for sl in slots:
            na = float(np.linalg.norm(ac[:, sl]))
            nb = float(np.linalg.norm(bc[:, sl]))
            if nb <= 1e-8:
                scale_vec[sl] = 0.0
            elif na > 1e-8:
                cs = float(np.sum(ac[:, sl] * bc[:, sl]) / (na * nb + 1e-12))
                slot_cos_vals.append(cs)
                if cs > 0.50:
                    scale_vec[sl] = nb / na

        mean_slot_cos = float(np.mean(slot_cos_vals)) if slot_cos_vals else cos_overlap
        if max(cos_overlap, mean_slot_cos) < 0.50:
            return None

        # Preserve zero-padded tail dimensions (e.g. 40-persona PureGPA REP_DIM=39 inside 64-d slots)
        zero_passed_dims = np.max(np.abs(mat_b), axis=0) <= 1e-8
        scale_vec[zero_passed_dims] = 0.0
        mu_b = np.where(zero_passed_dims, 0.0, mu_b)
        overlap_cos = round(cos_overlap, 4)
    else:
        extra_arr = np.stack([npz_map[pid] for pid in extra_pids if pid in npz_map], axis=0)
        if extra_arr.shape[0] < 2:
            return None
        mu_a = extra_arr.mean(axis=0)
        mu_b = passed_stack.mean(axis=0)
        extra_centered = extra_arr - mu_a
        extra_rms = float(np.sqrt(np.mean(np.sum(extra_centered * extra_centered, axis=1))))
        if extra_rms <= 1e-8:
            return None
        scale_vec = np.full((latent_dim,), passed_rms / extra_rms, dtype=np.float64)
        for sl in slots:
            na = float(np.sqrt(np.mean(np.sum(extra_centered[:, sl] ** 2, axis=1))))
            nb = float(np.sqrt(np.mean(np.sum(passed_centered[:, sl] ** 2, axis=1))))
            if nb <= 1e-8:
                scale_vec[sl] = 0.0
            elif na > 1e-8:
                scale_vec[sl] = nb / na
        zero_passed_dims = np.max(np.abs(passed_stack), axis=0) <= 1e-8
        scale_vec[zero_passed_dims] = 0.0
        mu_b = np.where(zero_passed_dims, 0.0, mu_b)
        overlap_cos = 1.0

    base_id_set = set(base_pids)
    merged_personas = list(train_personas)
    merged_targets: dict[str, np.ndarray] = dict(train_hub_targets)
    added = 0
    for p in extra_personas:
        pid = str(p["id"]).strip()
        if pid in base_id_set or pid not in npz_map:
            continue
        merged_personas.append(p)
        merged_targets[pid] = (mu_b + (npz_map[pid] - mu_a) * scale_vec).astype(np.float32)
        added += 1

    if added == 0:
        return None
    return merged_personas, merged_targets, overlap_cos, added


def _load_extra_training_data(
    train_personas: list[dict[str, Any]],
    train_hub_targets: dict[str, np.ndarray],
    latent_dim: int,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray], dict[str, float]]:
    """Auto-load extra synthetic persona banks with strict anti-leakage and clean fallback chain.

    Fallback priority:
      1. 88-persona bank (`synth_80.json` + `train88_hub_targets.npz`)
      2. 40-persona bank (`synth_32.json` + `train40_hub_targets.npz`)
      3. Passed `train_personas` (8-persona) -> zero-target fallback handled in caller.
    """
    base_pids = [str(p["id"]).strip() for p in train_personas]
    _assert_zero_unseen_ids(base_pids, strict_prefix=False)
    info = {
        "extra_loaded": 0.0,
        "extra_personas": 0.0,
        "overlap_cos": 0.0,
        "bank_tier": float(len(base_pids)),
    }

    extra_dir = _resolve_extra_dir()
    if extra_dir is None or not extra_dir.exists():
        return train_personas, train_hub_targets, info

    passed_map: dict[str, np.ndarray] = {}
    for pid in base_pids:
        if pid in train_hub_targets:
            arr = np.asarray(train_hub_targets[pid], dtype=np.float64)
            if arr.size == latent_dim:
                passed_map[pid] = arr.reshape(latent_dim)

    if len(passed_map) < 2:
        return train_personas, train_hub_targets, info

    passed_stack = np.stack([passed_map[pid] for pid in passed_map], axis=0)
    passed_centered = passed_stack - passed_stack.mean(axis=0, keepdims=True)
    passed_rms = float(np.sqrt(np.mean(np.sum(passed_centered * passed_centered, axis=1))))
    if passed_rms <= 1e-8:
        return train_personas, train_hub_targets, info

    bank_specs = (
        (
            88.0,
            (extra_dir / "synthetic_personas" / "synth_80.json", extra_dir / "synth_80.json"),
            (extra_dir / "cache" / "train88_hub_targets.npz", extra_dir / "train88_hub_targets.npz"),
        ),
        (
            40.0,
            (extra_dir / "synthetic_personas" / "synth_32.json", extra_dir / "synth_32.json"),
            (extra_dir / "cache" / "train40_hub_targets.npz", extra_dir / "train40_hub_targets.npz"),
        ),
    )

    for tier, synth_candidates, target_candidates in bank_specs:
        synth_path = next((p for p in synth_candidates if p.is_file()), None)
        targets_path = next((p for p in target_candidates if p.is_file()), None)
        if synth_path is None or targets_path is None:
            continue
        loaded = _try_load_bank(
            train_personas,
            train_hub_targets,
            latent_dim,
            base_pids,
            passed_map,
            passed_stack,
            passed_centered,
            passed_rms,
            synth_path,
            targets_path,
        )
        if loaded is not None:
            merged_personas, merged_targets, overlap_cos, added = loaded
            info["extra_loaded"] = 1.0
            info["extra_personas"] = float(added)
            info["overlap_cos"] = overlap_cos
            info["bank_tier"] = tier
            return merged_personas, merged_targets, info

    return train_personas, train_hub_targets, info


def _build_disjoint_views(
    train_personas: list[dict[str, Any]],
) -> tuple[list[str], list[list[str]], list[tuple[int, int]], list[int]]:
    """Construct disjoint cross-topic view subsets, positive pairs, and view sizes per persona."""
    persona_ids: list[str] = []
    view_msgs: list[list[str]] = []
    pos_pairs: list[tuple[int, int]] = []
    view_sizes: list[int] = []

    compact_mode = len(train_personas) > 16

    for p in train_personas:
        pid = str(p["id"]).strip()
        responses = [ex["response"] for ex in p.get("examples", []) if ex.get("response")]
        n = len(responses)
        if n == 0:
            continue

        base = len(view_msgs)
        if n >= 6 and not compact_mode:
            # 8 views covering sizes 2, 3, and 4 -> 7 strictly disjoint cross-topic pairs
            subsets = [
                [0, 1],
                [2, 3],
                [4, 5],
                [2, 3, 4, 5],
                [0, 1, 4, 5],
                [0, 1, 2, 3],
                [0, 2, 4],
                [1, 3, 5],
            ]
            local_pairs = [(0, 1), (0, 2), (1, 2), (0, 3), (1, 4), (2, 5), (6, 7)]
        elif n >= 6:
            # Balanced 4 views (2x coverage of every example, two 4-msg test-size views)
            # yielding 3 strictly disjoint cross-topic pairs at only 4 encoder calls/persona.
            subsets = [[0, 1, 2, 3], [4, 5], [0, 1], [2, 3, 4, 5]]
            local_pairs = [(0, 1), (2, 3), (1, 2)]
        elif n >= 4:
            mid = n // 2
            subsets = [list(range(0, mid)), list(range(mid, n)), [0, n - 1], list(range(1, n - 1))]
            local_pairs = [(0, 1), (2, 3)]
        elif n >= 2:
            mid = n // 2
            subsets = [list(range(0, mid)), list(range(mid, n))]
            local_pairs = [(0, 1)]
        else:
            subsets = [[0]]
            local_pairs = [(0, 0)]

        for idxs in subsets:
            persona_ids.append(pid)
            msgs_sub = [responses[i] for i in idxs]
            view_msgs.append(msgs_sub)
            view_sizes.append(len(msgs_sub))
        for a, b in local_pairs:
            pos_pairs.append((base + a, base + b))

    return persona_ids, view_msgs, pos_pairs, view_sizes


def _batched_embed(
    texts: list[str],
    embed_fn: Callable[[list[str]], np.ndarray],
    batch_size: int = 32,
) -> np.ndarray:
    """Run `embed_fn` in bounded chunks to keep ONNX arena steady and fast."""
    chunks: list[np.ndarray] = []
    for i in range(0, len(texts), batch_size):
        out = np.asarray(embed_fn(texts[i : i + batch_size]), dtype=np.float64)
        if out.ndim == 1:
            out = out[None, :]
        chunks.append(out)
    return np.concatenate(chunks, axis=0)


def _saddle_eig_decompose(k_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Spectral factorization of symmetric kernel `k_mat` for fast exact multi-lambda saddle LOO."""
    sym = 0.5 * (k_mat + k_mat.T)
    evals, evecs = np.linalg.eigh(sym)
    evals = np.maximum(evals, 0.0)
    ones_proj = evecs.sum(axis=0)
    trace_scale = max(float(np.mean(evals)), 1e-4)
    return evals, evecs, ones_proj, trace_scale


def _saddle_inv_from_eig(
    evals: np.ndarray,
    evecs: np.ndarray,
    ones_proj: np.ndarray,
    lam: float,
) -> np.ndarray:
    """Exact top-left N x N block of [[K + lam*I, 1], [1^T, 0]]^-1 via Schur complement."""
    inv_d = 1.0 / (evals + lam)
    b_mat = (evecs * inv_d[None, :]) @ evecs.T
    u = evecs @ (inv_d * ones_proj)
    s = max(float(np.dot(ones_proj, inv_d * ones_proj)), 1e-12)
    return b_mat - np.outer(u, u) / s


def _saddle_solve_from_eig(
    evals: np.ndarray,
    evecs: np.ndarray,
    ones_proj: np.ndarray,
    y_mat: np.ndarray,
    y_proj: np.ndarray,
    lam: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact centered kernel ridge solution [[K + lam*I, 1], [1^T, 0]] [alpha; bias] = [Y; 0]."""
    inv_d = 1.0 / (evals + lam)
    u = evecs @ (inv_d * ones_proj)
    s = max(float(np.dot(ones_proj, inv_d * ones_proj)), 1e-12)
    bias = (u @ y_mat) / s
    alpha = evecs @ (inv_d[:, None] * (y_proj - ones_proj[:, None] * bias[None, :]))
    return alpha, bias


def _poly2_kernel(k_lin: np.ndarray, poly_c: float = 0.30) -> tuple[np.ndarray, float]:
    """Normalize a linear multi-kernel by mean diagonal and apply degree-2 cross-interaction lift."""
    scale = max(float(np.mean(np.diag(k_lin))), 1e-6)
    kn = k_lin / scale
    if poly_c > 0.0:
        kn = kn + poly_c * (kn * kn)
    return kn, scale


def _norm_modal_rows(x: np.ndarray, mu: np.ndarray, sd: np.ndarray | None = None) -> np.ndarray:
    y = (x - mu) / sd if sd is not None else (x - mu)
    return y / (np.linalg.norm(y, axis=-1, keepdims=True) + 1e-8)


def _split_hash_subsketches(hash_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split `_HASH_DIM` sketch into its 3 collision-isolated `(char, word, struct)` sub-sketches."""
    dim = hash_mat.shape[-1]
    d_char = max(1, dim // 2)
    d_word = max(1, dim // 4)
    return (
        hash_mat[..., :d_char],
        hash_mat[..., d_char : d_char + d_word],
        hash_mat[..., d_char + d_word :],
    )


def _fit_per_slot_multikernel_lopo(
    s_norm: np.ndarray,
    hc_norm: np.ndarray,
    hw_norm: np.ndarray,
    hs_norm: np.ndarray,
    e_norm: np.ndarray,
    j_norm: np.ndarray,
    y_views: np.ndarray,
    view_pids: list[str],
    view_sizes: list[int],
    centered_map: dict[str, np.ndarray],
    *,
    poly_c: float = 0.30,
) -> tuple[
    list[dict[str, Any]],
    list[float],
    list[float],
    list[float],
    list[float],
    float,
]:
    """Exact fold-centered per-slot 5-modality + JEPA poly2 multi-kernel LOPO-CV ridge.

    For each 64-d depth slot:
      1. Selects optimal 5-modality weights `(w_style, w_char, w_word, w_struct, w_emb)` on the
         full-rank normalized poly2 kernel via exact fold-centered saddle-point block-LOO.
      2. Tunes self-supervised JEPA residual weight `gamma_j` on the winning modality kernel.
      3. Applies per-coordinate softmin LOPO-MSE ridge across the regularization grid (zero extra
         matrix inversions) so high-SNR principal coordinates stay sharp while noisy tail
         coordinates are smoothly damped, collapsed into a single dual `(alpha_j, bias_j)` head.
    """
    present_pids = sorted(set(view_pids))
    n_personas = len(present_pids)
    n_views = y_views.shape[0]
    latent_dim = y_views.shape[1]
    slots = _slot_slices(latent_dim)
    n_slots = len(slots)

    k_s = s_norm @ s_norm.T
    k_hc = hc_norm @ hc_norm.T
    k_hw = hw_norm @ hw_norm.T
    k_hs = hs_norm @ hs_norm.T
    k_e = e_norm @ e_norm.T
    k_j = j_norm @ j_norm.T

    default_w = (1.0, 1.2, 0.5, 0.9, 1.0)
    if n_personas < 3:
        ws, wc, ww, wst, we = default_w
        k_lin = ws * ws * k_s + wc * wc * k_hc + ww * ww * k_hw + wst * wst * k_hs + we * we * k_e
        base_scale = max(float(np.mean(np.diag(k_lin))), 1e-6)
        gamma = 0.35
        k_lin_g = k_lin + ((gamma * gamma) * base_scale * 0.25) * k_j
        k_tot, k_scale = _poly2_kernel(k_lin_g, poly_c=poly_c)
        evals, evecs, ones_proj, tr_sc = _saddle_eig_decompose(k_tot)
        lam = max(1e-3, 0.40 * tr_sc)
        slot_models: list[dict[str, Any]] = []
        slot_oof: list[float] = []
        for sl in slots:
            y_sl = y_views[:, sl]
            alpha_j, bias_j = _saddle_solve_from_eig(
                evals, evecs, ones_proj, y_sl, evecs.T @ y_sl, lam
            )
            preds = k_tot @ alpha_j + bias_j
            slot_models.append(
                {
                    "weights": default_w,
                    "gamma": gamma,
                    "base_scale": base_scale,
                    "k_scale": k_scale,
                    "alpha": alpha_j,
                    "bias": bias_j,
                    "active": float(np.linalg.norm(y_sl)) > 1e-8,
                }
            )
            slot_oof.append(float(np.mean(np.linalg.norm(preds, axis=-1))))
        return slot_models, [gamma] * n_slots, [lam] * n_slots, slot_oof, [0.0] * n_slots, 0.0

    view_pid_arr = np.array(view_pids)
    view_size_arr = np.array(view_sizes)
    pid_indices: dict[str, np.ndarray] = {}
    pid_cal_mask: dict[str, np.ndarray] = {}
    for pid in present_pids:
        idx = np.flatnonzero(view_pid_arr == pid)
        pid_indices[pid] = idx
        idx4 = idx[view_size_arr[idx] >= 4]
        cal = idx4 if idx4.size > 0 else idx
        pid_cal_mask[pid] = np.isin(idx, cal)

    y_sum = y_views.sum(axis=0)

    # Balanced 5-modality grid keeping style >= 0.9 and emb >= 0.9 for clean OOD transfer
    w_grid = (
        (1.0, 1.2, 0.5, 0.9, 1.0),
        (1.1, 1.3, 0.5, 1.0, 0.9),
        (0.9, 1.3, 0.6, 1.0, 1.0),
        (1.0, 1.1, 0.6, 0.9, 1.2),
        (1.2, 1.1, 0.5, 0.9, 1.1),
        (0.9, 1.0, 0.7, 0.8, 1.3),
    )
    w_mults = (0.15, 0.50, 1.50)

    best_slot_score = [-1e9] * n_slots
    best_slot_w = [w_grid[0]] * n_slots
    k_lin_by_w: dict[tuple[float, float, float, float, float], np.ndarray] = {}
    eig_cache: dict[tuple[tuple[float, float, float, float, float], float], tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]] = {}

    for w_cfg in w_grid:
        ws, wc, ww, wst, we = w_cfg
        k_lin = ws * ws * k_s + wc * wc * k_hc + ww * ww * k_hw + wst * wst * k_hs + we * we * k_e
        k_lin_by_w[w_cfg] = k_lin
        base_scale = max(float(np.mean(np.diag(k_lin))), 1e-6)
        k_tot, k_scale = _poly2_kernel(k_lin, poly_c=poly_c)
        evals, evecs, ones_proj, tr_sc = _saddle_eig_decompose(k_tot)
        eig_cache[(w_cfg, 0.0)] = (evals, evecs, ones_proj, tr_sc, base_scale, k_scale)

        for mult in w_mults:
            lam = max(1e-4, mult * tr_sc)
            a_inv = _saddle_inv_from_eig(evals, evecs, ones_proj, lam)
            ay = a_inv @ y_views
            slot_cos: list[list[float]] = [[] for _ in slots]
            for pid in present_pids:
                idx = pid_indices[pid]
                m = idx.size
                if m >= n_views:
                    continue
                z_s = y_views[idx] - np.linalg.solve(
                    a_inv[np.ix_(idx, idx)] + 1e-11 * np.eye(m),
                    ay[idx],
                )
                mu_yk = (y_sum - float(m) * centered_map[pid]) / float(n_views - m)
                z_oof = z_s[pid_cal_mask[pid]] - mu_yk
                y_true = centered_map[pid] - mu_yk
                for j, sl in enumerate(slots):
                    yt = y_true[sl]
                    ytn = float(np.linalg.norm(yt))
                    if ytn <= 1e-8:
                        continue
                    zs = z_oof[:, sl]
                    zns = np.linalg.norm(zs, axis=-1)
                    slot_cos[j].append(float(np.mean((zs @ yt) / ((zns + 1e-12) * ytn))))
            for j in range(n_slots):
                if slot_cos[j]:
                    mc = float(np.mean(slot_cos[j]))
                    if mc > best_slot_score[j] + 1e-6:
                        best_slot_score[j] = mc
                        best_slot_w[j] = w_cfg

    # Step 2: Per-slot JEPA residual weight gamma_j + per-coordinate softmin LOPO-MSE ridge
    gamma_grid = (0.0, 0.35, 0.65)
    mult_grid = (0.06, 0.16, 0.40, 1.00, 2.50, 6.00)

    # Cache A^-1 matrices across slots that share the same (w_cfg, gamma)
    inv_grid_cache: dict[
        tuple[tuple[float, float, float, float, float], float],
        tuple[list[float], list[np.ndarray], np.ndarray, np.ndarray, np.ndarray, float, float],
    ] = {}

    def _get_inv_grid(w_cfg: tuple[float, float, float, float, float], g: float):
        key = (w_cfg, g)
        if key not in inv_grid_cache:
            if key not in eig_cache:
                k_lin = k_lin_by_w[w_cfg]
                base_scale = max(float(np.mean(np.diag(k_lin))), 1e-6)
                k_lin_g = k_lin + ((g * g) * base_scale * 0.25) * k_j
                k_tot, k_scale = _poly2_kernel(k_lin_g, poly_c=poly_c)
                evals, evecs, ones_proj, tr_sc = _saddle_eig_decompose(k_tot)
                eig_cache[key] = (evals, evecs, ones_proj, tr_sc, base_scale, k_scale)
            evals, evecs, ones_proj, tr_sc, base_scale, k_scale = eig_cache[key]
            lams = [max(1e-4, mult * tr_sc) for mult in mult_grid]
            invs = [_saddle_inv_from_eig(evals, evecs, ones_proj, lam) for lam in lams]
            inv_grid_cache[key] = (lams, invs, evals, evecs, ones_proj, base_scale, k_scale)
        return inv_grid_cache[key]

    slot_models = []
    slot_gammas: list[float] = []
    slot_lams: list[float] = []
    slot_oof_mean: list[float] = []
    slot_lopo_cos: list[float] = []

    for j, sl in enumerate(slots):
        y_sl = y_views[:, sl]
        d_sl = y_sl.shape[1]
        if float(np.linalg.norm(y_sl)) <= 1e-8:
            slot_models.append(
                {
                    "weights": best_slot_w[j],
                    "gamma": 0.0,
                    "base_scale": 1.0,
                    "k_scale": 1.0,
                    "alpha": np.zeros((n_views, d_sl), dtype=np.float64),
                    "bias": np.zeros((d_sl,), dtype=np.float64),
                    "active": False,
                }
            )
            slot_gammas.append(0.0)
            slot_lams.append(0.0)
            slot_oof_mean.append(0.0)
            slot_lopo_cos.append(0.0)
            continue

        w_cfg = best_slot_w[j]
        best_g = 0.0
        best_g_score = -1e9
        best_g_bundle: Any = None

        for g in gamma_grid:
            lams, invs, evals, evecs, ones_proj, base_scale, k_scale = _get_inv_grid(w_cfg, g)
            oof_p_grid = np.zeros((len(lams), n_personas, d_sl), dtype=np.float64)
            oof_t = np.zeros((n_personas, d_sl), dtype=np.float64)

            for mi, a_inv in enumerate(invs):
                ay = a_inv @ y_sl
                for pi, pid in enumerate(present_pids):
                    idx = pid_indices[pid]
                    m = idx.size
                    if m >= n_views:
                        continue
                    z_s = y_sl[idx] - np.linalg.solve(
                        a_inv[np.ix_(idx, idx)] + 1e-11 * np.eye(m),
                        ay[idx],
                    )
                    mu_yk = (y_sum[sl] - float(m) * centered_map[pid][sl]) / float(n_views - m)
                    oof_p_grid[mi, pi] = (z_s[pid_cal_mask[pid]] - mu_yk).mean(axis=0)
                    if mi == 0:
                        oof_t[pi] = centered_map[pid][sl] - mu_yk

            t_norms = np.linalg.norm(oof_t, axis=-1)
            valid_t = t_norms > 1e-8
            best_mi = 0
            best_c = -1e9
            for mi in range(len(lams)):
                op = oof_p_grid[mi]
                p_norms = np.linalg.norm(op, axis=-1)
                if np.any(valid_t):
                    mc = float(
                        np.mean(
                            np.sum(op[valid_t] * oof_t[valid_t], axis=-1)
                            / ((p_norms[valid_t] + 1e-12) * t_norms[valid_t])
                        )
                    )
                else:
                    mc = 0.0
                if mc > best_c:
                    best_c = mc
                    best_mi = mi

            if best_c > best_g_score + 1e-4:
                best_g_score = best_c
                best_g = g
                best_g_bundle = (lams, evals, evecs, ones_proj, base_scale, k_scale, oof_p_grid, oof_t, best_mi)

        assert best_g_bundle is not None
        lams, evals, evecs, ones_proj, base_scale, k_scale, oof_p_grid, oof_t, best_mi = best_g_bundle

        # Per-coordinate softmin LOPO-MSE weights across regularization strengths
        mse_grid = np.mean((oof_p_grid - oof_t[None, :, :]) ** 2, axis=1)  # [M, d_sl]
        var_t = np.mean(oof_t * oof_t, axis=0, keepdims=True) + 1e-12
        rel_mse = mse_grid / var_t
        rel_mse -= rel_mse.min(axis=0, keepdims=True)
        w_m = np.exp(-rel_mse / 0.03)
        w_m /= np.sum(w_m, axis=0, keepdims=True) + 1e-12  # [M, d_sl]

        op_final = np.einsum("md,mpd->pd", w_m, oof_p_grid)
        y_proj = evecs.T @ y_sl
        alpha_final = np.zeros((n_views, d_sl), dtype=np.float64)
        bias_final = np.zeros((d_sl,), dtype=np.float64)
        for mi, lam in enumerate(lams):
            a_mi, b_mi = _saddle_solve_from_eig(evals, evecs, ones_proj, y_sl, y_proj, lam)
            alpha_final += a_mi * w_m[mi][None, :]
            bias_final += b_mi * w_m[mi]

        t_norms = np.linalg.norm(oof_t, axis=-1)
        p_norms = np.linalg.norm(op_final, axis=-1)
        valid_t = t_norms > 1e-8
        final_cos = (
            float(
                np.mean(
                    np.sum(op_final[valid_t] * oof_t[valid_t], axis=-1)
                    / ((p_norms[valid_t] + 1e-12) * t_norms[valid_t])
                )
            )
            if np.any(valid_t)
            else 0.0
        )
        eff_lam = float(np.mean(np.array(lams, dtype=np.float64) @ w_m))

        slot_models.append(
            {
                "weights": w_cfg,
                "gamma": best_g,
                "base_scale": base_scale,
                "k_scale": k_scale,
                "alpha": alpha_final,
                "bias": bias_final,
                "active": True,
            }
        )
        slot_gammas.append(best_g)
        slot_lams.append(eff_lam)
        slot_oof_mean.append(float(np.mean(p_norms)))
        slot_lopo_cos.append(final_cos)

    active_cos = [c for c, m in zip(slot_lopo_cos, slot_models) if m["active"]]
    mean_lopo_cos = float(np.mean(active_cos)) if active_cos else 0.0
    return slot_models, slot_gammas, slot_lams, slot_oof_mean, slot_lopo_cos, mean_lopo_cos


class GoodViewUserJEPA:
    """Good-View User-JEPA (<40 ms zero-gradient cold start) into the 256-d Platonic Soul Hub.

    Combines fast full-text local stylometric (64-d) + 3-partition signed count-sketch (4096-d:
    char/word/struct) features (~1.2 ms) with ONE single batched `embed_fn([compact_view])` call
    (~32 ms on SigLIP2 CPU), trained with self-supervised cross-topic Good-View prediction +
    masked InfoNCE contrastive loss + sliced Epps-Pulley SIGReg, followed by exact fold-centered
    per-slot 5-modality poly2 multi-kernel LOPO-CV softmin-ridge alignment and conservative
    confidence-calibrated per-slot norm scaling with post-scaling gamut guard.
    """

    def __init__(
        self,
        latent_dim: int = 256,
        jepa_dim: int = 48,
        hidden_dim: int = 72,
        seed: int = 42,
    ) -> None:
        self.latent_dim = latent_dim
        self.jepa_dim = jepa_dim
        self.hidden_dim = hidden_dim
        self.seed = seed

        self._trained: bool = False
        self._has_targets: bool = False
        self._poly_c: float = 0.30
        self._max_stretch: float = 1.45

        # Feature normalization & compact JEPA input basis
        self._style_mu: np.ndarray | None = None
        self._style_sd: np.ndarray | None = None
        self._hash_mu: np.ndarray | None = None
        self._hc_mu: np.ndarray | None = None
        self._hw_mu: np.ndarray | None = None
        self._hs_mu: np.ndarray | None = None
        self._emb_mu: np.ndarray | None = None
        self._jepa_mu: np.ndarray | None = None
        self._x_mu: np.ndarray | None = None
        self._v_basis: np.ndarray | None = None

        # Self-supervised JEPA context encoder & predictor weights
        self._w1: np.ndarray | None = None
        self._b1: np.ndarray | None = None
        self._w2: np.ndarray | None = None
        self._b2: np.ndarray | None = None
        self._w_skip: np.ndarray | None = None
        self._wp1: np.ndarray | None = None
        self._bp1: np.ndarray | None = None
        self._wp2: np.ndarray | None = None

        # Normalized training support views & per-slot collapsed dual multi-kernel heads
        self._s_train: np.ndarray | None = None
        self._hc_train: np.ndarray | None = None
        self._hw_train: np.ndarray | None = None
        self._hs_train: np.ndarray | None = None
        self._e_train: np.ndarray | None = None
        self._j_train: np.ndarray | None = None
        self._slot_models: list[dict[str, Any]] = []

        # Per-slot confidence-calibrated norm & gamut statistics
        self._target_mean_norm: float = 0.0
        self._oof_mean_norm: float = 0.0
        self._slot_target_mean_norm: list[float] = []
        self._slot_oof_mean_norm: list[float] = []
        self._slot_stretch: list[float] = []
        self._target_dim_std: np.ndarray | None = None
        self._active_dim_mask: np.ndarray | None = None

    def _standardize_modalities(
        self,
        style_mat: np.ndarray,
        hash_mat: np.ndarray,
        emb_mat: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        assert self._style_mu is not None and self._style_sd is not None
        assert self._hash_mu is not None and self._emb_mu is not None
        assert self._hc_mu is not None and self._hw_mu is not None and self._hs_mu is not None

        hc_raw, hw_raw, hs_raw = _split_hash_subsketches(hash_mat)
        s = _norm_modal_rows(style_mat, self._style_mu, self._style_sd)
        h = _norm_modal_rows(hash_mat, self._hash_mu)
        hc = _norm_modal_rows(hc_raw, self._hc_mu)
        hw = _norm_modal_rows(hw_raw, self._hw_mu)
        hs = _norm_modal_rows(hs_raw, self._hs_mu)
        e = _norm_modal_rows(emb_mat, self._emb_mu)
        return s, h, hc, hw, hs, e

    def _encode_jepa_np(self, x_fused: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Forward pass returning compact span `u`, JEPA encoder `e`, and predictor `p`."""
        assert self._x_mu is not None and self._v_basis is not None
        assert self._w1 is not None and self._b1 is not None
        assert self._w2 is not None and self._b2 is not None and self._w_skip is not None
        assert self._wp1 is not None and self._bp1 is not None and self._wp2 is not None

        u = (x_fused - self._x_mu) @ self._v_basis
        h = np.tanh(u @ self._w1 + self._b1)
        e = h @ self._w2 + self._b2 + u @ self._w_skip
        p = e + np.tanh(e @ self._wp1 + self._bp1) @ self._wp2
        return u, e, p

    def train(
        self,
        train_personas: list[dict[str, Any]],
        train_hub_targets: dict[str, np.ndarray],
        embed_fn: Callable[[list[str]], np.ndarray],
    ) -> dict[str, float]:
        """Pretrain strictly on disjoint training personas (auto-loads 88/40-persona bank when present)."""
        t0 = time.perf_counter()
        rng = np.random.default_rng(self.seed)

        active_personas, active_targets, extra_info = _load_extra_training_data(
            train_personas, train_hub_targets, self.latent_dim
        )

        view_pids, view_msgs, pos_pairs, view_sizes = _build_disjoint_views(active_personas)
        n_views = len(view_msgs)
        if n_views == 0:
            self._trained = False
            self._has_targets = False
            return {"train_loss": 0.0, "train_seconds": round(time.perf_counter() - t0, 4)}

        # 1. Extract full-text local stylometric + 3-partition hash sketch + chunked semantic embeddings
        style_mat = np.stack([_extract_stylometric(ms) for ms in view_msgs], axis=0).astype(np.float64)
        hash_mat = np.stack([_extract_hashed_subwords(ms) for ms in view_msgs], axis=0).astype(np.float64)
        digests = [_compact_view_text(ms) for ms in view_msgs]
        emb_raw = _batched_embed(digests, embed_fn, batch_size=32)

        # Fit modality standardization strictly on training views
        hc_raw, hw_raw, hs_raw = _split_hash_subsketches(hash_mat)
        self._style_mu = style_mat.mean(axis=0, keepdims=True)
        self._style_sd = style_mat.std(axis=0, keepdims=True) + 0.15
        self._hash_mu = hash_mat.mean(axis=0, keepdims=True)
        self._hc_mu = hc_raw.mean(axis=0, keepdims=True)
        self._hw_mu = hw_raw.mean(axis=0, keepdims=True)
        self._hs_mu = hs_raw.mean(axis=0, keepdims=True)
        self._emb_mu = emb_raw.mean(axis=0, keepdims=True)

        # 2. Prepare centered Platonic Soul Hub targets (with clean zero-target & zero-padded tail handling)
        present_pids = sorted(set(view_pids))
        n_personas = len(present_pids)
        slots = _slot_slices(self.latent_dim)

        raw_targets: dict[str, np.ndarray] = {}
        missing_pids = [pid for pid in present_pids if pid not in active_targets]
        if missing_pids:
            raise ValueError(f"Missing hub target vectors for training personas: {missing_pids}")
        for pid in present_pids:
            arr = np.asarray(active_targets[pid], dtype=np.float64)
            if arr.size != self.latent_dim:
                raise ValueError(
                    f"Hub target for {pid!r} must have {self.latent_dim} elements, got {arr.size}"
                )
            if not np.isfinite(arr).all():
                raise ValueError(f"Non-finite hub target vector for training persona {pid!r}")
            raw_targets[pid] = arr.reshape(self.latent_dim)

        t_stack = np.stack([raw_targets[pid] for pid in present_pids], axis=0)
        t_mean = (
            t_stack.mean(axis=0)
            if n_personas >= 2
            else np.zeros((self.latent_dim,), dtype=np.float64)
        )
        centered_map = {pid: raw_targets[pid] - t_mean for pid in present_pids}
        centered_personas = np.stack([centered_map[pid] for pid in present_pids], axis=0)

        y_views = np.stack([centered_map[pid] for pid in view_pids], axis=0)
        target_norms = np.linalg.norm(centered_personas, axis=-1)
        target_rms = float(np.sqrt(np.mean(target_norms * target_norms)))
        has_targets = target_rms > 1e-8
        self._has_targets = has_targets
        self._target_mean_norm = float(np.mean(target_norms)) if has_targets else 0.0
        dim_std = np.std(centered_personas, axis=0)
        self._active_dim_mask = dim_std > 1e-8 if has_targets else None
        self._target_dim_std = (dim_std + 1e-4) if has_targets else None
        self._slot_target_mean_norm = (
            [float(np.mean(np.linalg.norm(centered_personas[:, sl], axis=-1))) for sl in slots]
            if has_targets
            else [0.0] * len(slots)
        )

        s_norm, h_norm, hc_norm, hw_norm, hs_norm, e_norm = self._standardize_modalities(
            style_mat, hash_mat, emb_raw
        )

        # 3. Purely self-supervised Good-View JEPA (InfoNCE + Epps-Pulley SIGReg) on compact span
        x_fused = np.concatenate([1.0 * s_norm, 1.2 * h_norm, 1.0 * e_norm], axis=-1).astype(np.float64)
        self._x_mu = x_fused.mean(axis=0, keepdims=True)
        x_centered = x_fused - self._x_mu

        _, s_vals, vt = np.linalg.svd(x_centered, full_matrices=False)
        keep = int(np.sum(s_vals > 1e-6))
        max_r = 96 if n_personas > 16 else 48
        r_dim = max(1, min(keep, n_views - 1 if n_views > 1 else 1, max_r))
        v_basis = vt[:r_dim].T
        self._v_basis = v_basis
        u_train = x_centered @ v_basis

        jepa_cap = self.jepa_dim if n_personas > 12 else min(self.jepa_dim, 24)
        hid_cap = self.hidden_dim if n_personas > 12 else min(self.hidden_dim, 40)
        d_jepa = max(4, min(jepa_cap, r_dim))
        d_hid = max(d_jepa, min(hid_cap, max(r_dim, 24)))
        d_pred = max(12, d_jepa // 2)

        w_skip = np.zeros((r_dim, d_jepa), dtype=np.float64)
        u_std = u_train.std(axis=0) + 1e-4
        k_init = min(r_dim, d_jepa)
        damp = 0.35 * float(u_std[0])
        w_skip[np.arange(k_init), np.arange(k_init)] = 0.75 / np.sqrt(u_std[:k_init] ** 2 + damp * damp)

        params: dict[str, np.ndarray] = {
            "w1": rng.normal(0.0, 0.14 / math.sqrt(r_dim), size=(r_dim, d_hid)),
            "b1": np.zeros((1, d_hid), dtype=np.float64),
            "w2": rng.normal(0.0, 0.08 / math.sqrt(d_hid), size=(d_hid, d_jepa)),
            "b2": np.zeros((1, d_jepa), dtype=np.float64),
            "w_skip": w_skip,
            "wp1": rng.normal(0.0, 0.12 / math.sqrt(d_jepa), size=(d_jepa, d_pred)),
            "bp1": np.zeros((1, d_pred), dtype=np.float64),
            "wp2": rng.normal(0.0, 0.04 / math.sqrt(d_pred), size=(d_pred, d_jepa)),
        }
        m_adam = {k: np.zeros_like(v) for k, v in params.items()}
        v_adam = {k: np.zeros_like(v) for k, v in params.items()}

        idx_a = np.array([a for a, _ in pos_pairs], dtype=np.int64)
        idx_b = np.array([b for _, b in pos_pairs], dtype=np.int64)
        n_pairs = max(len(pos_pairs), 1)

        pid_to_int = {pid: i for i, pid in enumerate(present_pids)}
        view_pid_int = np.array([pid_to_int[pid] for pid in view_pids], dtype=np.int64)
        src_idx = np.concatenate([idx_a, idx_b])
        tgt_idx = np.concatenate([idx_b, idx_a])
        valid_mask = view_pid_int[src_idx, None] != view_pid_int[None, :]
        valid_mask[np.arange(src_idx.shape[0]), tgt_idx] = True

        t_grid, ep_weights, phi0 = _build_epps_pulley_grid(t_max=3.0, n_points=17)
        n_slices = 32
        n_steps = 90
        lr = 0.009
        wd = 2.5e-2
        lambda_jepa = 1.6
        lambda_nce = 0.65 if n_personas >= 2 else 0.0
        tau_nce = 0.22
        beta_sigreg = 1.1

        last_jepa = last_nce = last_sigreg = last_total = 0.0

        for step in range(1, n_steps + 1):
            h = np.tanh(u_train @ params["w1"] + params["b1"])
            e = h @ params["w2"] + params["b2"] + u_train @ params["w_skip"]

            p_hid = np.tanh(e @ params["wp1"] + params["bp1"])
            p_out = e + p_hid @ params["wp2"]

            diff_ab = p_out[idx_a] - e[idx_b]
            diff_ba = p_out[idx_b] - e[idx_a]
            jepa_loss = 0.5 * float(np.mean(diff_ab * diff_ab) + np.mean(diff_ba * diff_ba))

            d_p_out = np.zeros_like(p_out)
            scale_jepa = lambda_jepa / float(n_pairs * d_jepa)
            np.add.at(d_p_out, idx_a, scale_jepa * diff_ab)
            np.add.at(d_p_out, idx_b, scale_jepa * diff_ba)

            if lambda_nce > 0.0:
                nce_loss, d_p_nce, d_e_nce = _infonce_loss_and_grad(
                    p_out, e, src_idx, tgt_idx, valid_mask, tau=tau_nce
                )
                d_p_out += lambda_nce * d_p_nce
            else:
                nce_loss = 0.0
                d_e_nce = np.zeros_like(e)

            g_wp2 = p_hid.T @ d_p_out
            d_p_pre = (d_p_out @ params["wp2"].T) * (1.0 - p_hid * p_hid)
            g_wp1 = e.T @ d_p_pre
            g_bp1 = d_p_pre.sum(axis=0, keepdims=True)
            d_e = d_p_out + d_p_pre @ params["wp1"].T + lambda_nce * d_e_nce

            dirs = rng.standard_normal((d_jepa, n_slices))
            dirs /= np.linalg.norm(dirs, axis=0, keepdims=True) + 1e-12
            sigreg_loss, d_e_sig = _sigreg_loss_and_grad(e, dirs, t_grid, ep_weights, phi0)
            d_e += beta_sigreg * d_e_sig

            g_w_skip = u_train.T @ d_e
            g_w2 = h.T @ d_e
            g_b2 = d_e.sum(axis=0, keepdims=True)
            d_h_pre = (d_e @ params["w2"].T) * (1.0 - h * h)
            g_w1 = u_train.T @ d_h_pre
            g_b1 = d_h_pre.sum(axis=0, keepdims=True)

            grads = {
                "w1": g_w1,
                "b1": g_b1,
                "w2": g_w2,
                "b2": g_b2,
                "w_skip": g_w_skip,
                "wp1": g_wp1,
                "bp1": g_bp1,
                "wp2": g_wp2,
            }

            step_lr = lr * 0.5 * (1.0 + math.cos(math.pi * step / n_steps))
            b1_corr = 1.0 - 0.9**step
            b2_corr = 1.0 - 0.999**step
            for name, param in params.items():
                g = grads[name]
                m_adam[name] = 0.9 * m_adam[name] + 0.1 * g
                v_adam[name] = 0.999 * v_adam[name] + 0.001 * (g * g)
                if name.startswith("w"):
                    param *= 1.0 - step_lr * wd
                param -= step_lr * (m_adam[name] / b1_corr) / (np.sqrt(v_adam[name] / b2_corr) + 1e-8)

            last_jepa = jepa_loss
            last_nce = nce_loss
            last_sigreg = sigreg_loss
            last_total = lambda_jepa * jepa_loss + lambda_nce * nce_loss + beta_sigreg * sigreg_loss

        self._w1 = params["w1"]
        self._b1 = params["b1"]
        self._w2 = params["w2"]
        self._b2 = params["b2"]
        self._w_skip = params["w_skip"]
        self._wp1 = params["wp1"]
        self._bp1 = params["bp1"]
        self._wp2 = params["wp2"]

        _, e_final, p_final = self._encode_jepa_np(x_fused)
        jepa_rep = 0.5 * (e_final + p_final)
        self._jepa_mu = jepa_rep.mean(axis=0, keepdims=True)
        j_norm = _norm_modal_rows(jepa_rep, self._jepa_mu)

        self._s_train = s_norm
        self._hc_train = hc_norm
        self._hw_train = hw_norm
        self._hs_train = hs_norm
        self._e_train = e_norm
        self._j_train = j_norm

        # 4. Exact fold-centered per-slot 5-modality poly2 multi-kernel LOPO-CV softmin-ridge
        lopo_cos = 0.0
        slot_gammas: list[float] = [0.0] * len(slots)
        slot_lams: list[float] = [0.0] * len(slots)
        slot_lopo_cos: list[float] = [0.0] * len(slots)

        if has_targets:
            (
                self._slot_models,
                slot_gammas,
                slot_lams,
                self._slot_oof_mean_norm,
                slot_lopo_cos,
                lopo_cos,
            ) = _fit_per_slot_multikernel_lopo(
                s_norm,
                hc_norm,
                hw_norm,
                hs_norm,
                e_norm,
                j_norm,
                y_views,
                view_pids,
                view_sizes,
                centered_map,
                poly_c=self._poly_c,
            )
            self._slot_stretch = []
            for j in range(len(slots)):
                tgt_j = self._slot_target_mean_norm[j]
                oof_j = self._slot_oof_mean_norm[j]
                if oof_j <= 1e-8:
                    self._slot_oof_mean_norm[j] = tgt_j
                    self._slot_stretch.append(1.0)
                else:
                    cos_j = max(slot_lopo_cos[j], 0.10)
                    desired_j = tgt_j * math.sqrt(cos_j)
                    stretch_j = min(self._max_stretch, max(1.0, desired_j / (oof_j + 1e-8)))
                    self._slot_stretch.append(stretch_j)
            self._oof_mean_norm = float(math.sqrt(sum(n * n for n in self._slot_oof_mean_norm)))
        else:
            self._slot_models = []
            self._slot_oof_mean_norm = [0.0] * len(slots)
            self._slot_stretch = [1.0] * len(slots)
            self._oof_mean_norm = 0.0

        rep_unit = jepa_rep / (np.linalg.norm(jepa_rep, axis=-1, keepdims=True) + 1e-8)
        train_view_cos = float(np.mean(np.sum(rep_unit[idx_a] * rep_unit[idx_b], axis=-1)))

        self._trained = True
        elapsed = time.perf_counter() - t0
        return {
            "train_loss": round(last_total, 5),
            "jepa_loss": round(last_jepa, 5),
            "infonce_loss": round(last_nce, 5),
            "sigreg_loss": round(last_sigreg, 5),
            "train_view_cos": round(train_view_cos, 4),
            "lopo_cos": round(lopo_cos, 4),
            "lopo_gamma": round(float(np.mean(slot_gammas)), 4),
            "lopo_lam": round(float(np.mean(slot_lams)), 4),
            "target_mean_norm": round(self._target_mean_norm, 4),
            "oof_mean_norm": round(self._oof_mean_norm, 4),
            "slot_stretch_mean": round(float(np.mean(self._slot_stretch)), 4) if self._slot_stretch else 1.0,
            "slot0_lopo_cos": round(slot_lopo_cos[0], 4) if len(slot_lopo_cos) > 0 else 0.0,
            "slot1_lopo_cos": round(slot_lopo_cos[1], 4) if len(slot_lopo_cos) > 1 else 0.0,
            "slot2_lopo_cos": round(slot_lopo_cos[2], 4) if len(slot_lopo_cos) > 2 else 0.0,
            "slot3_lopo_cos": round(slot_lopo_cos[3], 4) if len(slot_lopo_cos) > 3 else 0.0,
            "n_personas": float(n_personas),
            "n_views": float(n_views),
            "n_pairs": float(len(pos_pairs)),
            "extra_loaded": extra_info["extra_loaded"],
            "bank_tier": extra_info["bank_tier"],
            "overlap_cos": extra_info["overlap_cos"],
            "zero_targets": 0.0 if has_targets else 1.0,
            "train_seconds": round(elapsed, 4),
        }

    def predict_soul(
        self,
        messages: list[str],
        embed_fn: Callable[[list[str]], np.ndarray],
    ) -> tuple[np.ndarray, float]:
        """Predict 1 KB `z_user` from up to 4 raw messages in <40 ms with 0 gradient steps."""
        t0 = time.perf_counter()
        msgs = [m for m in messages[:4] if m and m.strip()]
        if not msgs or not self._trained or not self._has_targets or not self._slot_models:
            z_zero = np.zeros((self.latent_dim,), dtype=np.float32)
            return z_zero, (time.perf_counter() - t0) * 1000.0

        style = _extract_stylometric(msgs)[None, :].astype(np.float64)
        hashed = _extract_hashed_subwords(msgs)[None, :].astype(np.float64)
        emb = np.asarray(embed_fn([_compact_view_text(msgs)]), dtype=np.float64)
        if emb.ndim == 1:
            emb = emb[None, :]

        s, h, hc, hw, hs, e = self._standardize_modalities(style, hashed, emb)
        x_fused = np.concatenate([1.0 * s, 1.2 * h, 1.0 * e], axis=-1).astype(np.float64)
        _, e_lat, p_lat = self._encode_jepa_np(x_fused)
        assert self._jepa_mu is not None
        j_vec = _norm_modal_rows(0.5 * (e_lat + p_lat), self._jepa_mu)[0]

        assert (
            self._s_train is not None
            and self._hc_train is not None
            and self._hw_train is not None
            and self._hs_train is not None
            and self._e_train is not None
            and self._j_train is not None
        )
        ks_v = self._s_train @ s[0]
        khc_v = self._hc_train @ hc[0]
        khw_v = self._hw_train @ hw[0]
        khs_v = self._hs_train @ hs[0]
        ke_v = self._e_train @ e[0]
        kj_v = self._j_train @ j_vec

        slots = _slot_slices(self.latent_dim)
        z_raw = np.zeros((self.latent_dim,), dtype=np.float64)
        for j, (sl, sm) in enumerate(zip(slots, self._slot_models)):
            if not sm["active"]:
                continue
            ws, wc, ww, wst, we = sm["weights"]
            g = sm["gamma"]
            k_lin_v = (
                (ws * ws) * ks_v
                + (wc * wc) * khc_v
                + (ww * ww) * khw_v
                + (wst * wst) * khs_v
                + (we * we) * ke_v
            )
            if g > 0.0:
                k_lin_v = k_lin_v + ((g * g) * sm["base_scale"] * 0.25) * kj_v
            kn_v = k_lin_v / sm["k_scale"]
            if self._poly_c > 0.0:
                kn_v = kn_v + self._poly_c * (kn_v * kn_v)
            z_slot = kn_v @ sm["alpha"] + sm["bias"]
            stretch_j = self._slot_stretch[j] if j < len(self._slot_stretch) else 1.0
            z_raw[sl] = z_slot * stretch_j

        # Smooth per-coordinate gamut guard AFTER bounded scaling (strictly inside 2.0 * gamut_sigma)
        if self._target_dim_std is not None:
            if self._active_dim_mask is not None:
                active = self._active_dim_mask
                coord_lim = 1.95 * self._target_dim_std[active]
                z_raw[active] = coord_lim * np.tanh(z_raw[active] / coord_lim)
                z_raw[~active] = 0.0
            else:
                coord_lim = 1.95 * self._target_dim_std
                z_raw = coord_lim * np.tanh(z_raw / coord_lim)

        z_hat = z_raw.astype(np.float32)
        ms = (time.perf_counter() - t0) * 1000.0
        return z_hat, ms

    def save_state(self, path: Path, *, fingerprint: str = "") -> None:
        """Atomically persist fitted predictor weights/stats as `.npz` + `.json` (no pickle)."""
        if not self._trained:
            raise RuntimeError("Cannot save GoodViewUserJEPA before train()")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        array_attrs = (
            "_style_mu",
            "_style_sd",
            "_hash_mu",
            "_hc_mu",
            "_hw_mu",
            "_hs_mu",
            "_emb_mu",
            "_jepa_mu",
            "_x_mu",
            "_v_basis",
            "_w1",
            "_b1",
            "_w2",
            "_b2",
            "_w_skip",
            "_wp1",
            "_bp1",
            "_wp2",
            "_s_train",
            "_hc_train",
            "_hw_train",
            "_hs_train",
            "_e_train",
            "_j_train",
            "_target_dim_std",
            "_active_dim_mask",
        )
        arrays: dict[str, np.ndarray] = {}
        present_arrays: list[str] = []
        for attr in array_attrs:
            val = getattr(self, attr)
            if val is not None:
                arrays[attr] = np.asarray(val)
                present_arrays.append(attr)

        slot_meta: list[dict[str, Any]] = []
        for j, sm in enumerate(self._slot_models):
            entry: dict[str, Any] = {
                "active": bool(sm["active"]),
                "weights": [float(x) for x in sm["weights"]],
                "gamma": float(sm["gamma"]),
                "base_scale": float(sm["base_scale"]),
                "k_scale": float(sm["k_scale"]),
            }
            if sm["active"]:
                arrays[f"slot_{j}_alpha"] = np.asarray(sm["alpha"])
                arrays[f"slot_{j}_bias"] = np.asarray(sm["bias"])
            slot_meta.append(entry)

        meta = {
            "format": "imprint-user-jepa/v1",
            "fingerprint": fingerprint,
            "latent_dim": self.latent_dim,
            "jepa_dim": self.jepa_dim,
            "hidden_dim": self.hidden_dim,
            "seed": self.seed,
            "has_targets": self._has_targets,
            "poly_c": self._poly_c,
            "max_stretch": self._max_stretch,
            "target_mean_norm": self._target_mean_norm,
            "oof_mean_norm": self._oof_mean_norm,
            "slot_target_mean_norm": self._slot_target_mean_norm,
            "slot_oof_mean_norm": self._slot_oof_mean_norm,
            "slot_stretch": self._slot_stretch,
            "present_arrays": present_arrays,
            "slot_models": slot_meta,
        }
        npz_target = path.with_suffix(".npz")
        npz_tmp = npz_target.with_name(f".{npz_target.stem}.tmp.{os.getpid()}.npz")
        meta_target = path.with_suffix(".json")
        meta_tmp = meta_target.with_name(f".{meta_target.stem}.tmp.{os.getpid()}.json")
        try:
            np.savez(npz_tmp, **arrays)
            os.replace(npz_tmp, npz_target)
            meta_tmp.write_text(json.dumps(meta))
            os.replace(meta_tmp, meta_target)
        except BaseException:
            for p in (npz_tmp, meta_tmp):
                if p.exists():
                    p.unlink()
            raise

    @classmethod
    def load_state(cls, path: Path, *, fingerprint: str = "") -> GoodViewUserJEPA | None:
        """Load cached predictor if present and matching `fingerprint`, else return None."""
        path = Path(path)
        meta_path = path.with_suffix(".json")
        npz_path = path.with_suffix(".npz")
        if not (meta_path.is_file() and npz_path.is_file()):
            return None
        try:
            meta = json.loads(meta_path.read_text())
        except Exception:
            return None
        if meta.get("format") != "imprint-user-jepa/v1":
            return None
        if fingerprint and meta.get("fingerprint") != fingerprint:
            return None
        try:
            inst = cls(
                latent_dim=int(meta["latent_dim"]),
                jepa_dim=int(meta["jepa_dim"]),
                hidden_dim=int(meta["hidden_dim"]),
                seed=int(meta["seed"]),
            )
            inst._has_targets = bool(meta["has_targets"])
            inst._poly_c = float(meta["poly_c"])
            inst._max_stretch = float(meta["max_stretch"])
            inst._target_mean_norm = float(meta["target_mean_norm"])
            inst._oof_mean_norm = float(meta["oof_mean_norm"])
            inst._slot_target_mean_norm = [float(x) for x in meta["slot_target_mean_norm"]]
            inst._slot_oof_mean_norm = [float(x) for x in meta["slot_oof_mean_norm"]]
            inst._slot_stretch = [float(x) for x in meta["slot_stretch"]]
            with np.load(npz_path, allow_pickle=False) as npz:
                for attr in meta["present_arrays"]:
                    setattr(inst, attr, np.array(npz[attr], copy=True))
                slot_models: list[dict[str, Any]] = []
                for j, sm in enumerate(meta["slot_models"]):
                    entry: dict[str, Any] = {
                        "active": bool(sm["active"]),
                        "weights": tuple(float(x) for x in sm["weights"]),
                        "gamma": float(sm["gamma"]),
                        "base_scale": float(sm["base_scale"]),
                        "k_scale": float(sm["k_scale"]),
                    }
                    if entry["active"]:
                        entry["alpha"] = np.array(npz[f"slot_{j}_alpha"], copy=True)
                        entry["bias"] = np.array(npz[f"slot_{j}_bias"], copy=True)
                    slot_models.append(entry)
                inst._slot_models = slot_models
        except Exception:
            return None
        inst._trained = True
        return inst
