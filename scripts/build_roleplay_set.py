"""Build the roleplay benchmark set from public-domain books on Project Gutenberg.

Each character gets real lines from their book: 32 for training and 16 held out as style
references that no soul or prompt ever sees. A local model then writes, for every training line,
the short message it could be replying to. The output is benchmarks/roleplay/characters.json.

    uv run python scripts/build_roleplay_set.py            # download, extract, write prompts
    uv run python scripts/build_roleplay_set.py --no-prompts

Downloads go to ~/.cache/imprint/gutenberg. Selection is seeded, so a rebuild gives the same lines.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = REPO_ROOT / "benchmarks" / "roleplay" / "characters.json"
CACHE = Path.home() / ".cache" / "imprint" / "gutenberg"
PROMPT_MODEL = "mlx-community/Qwen3.6-35B-A3B-4bit"

N_TRAIN, N_REFERENCE = 32, 16
MIN_WORDS, MAX_WORDS = 12, 90
SEED = 0

SPEECH_VERBS = (
    "said|cried|remarked|answered|replied|observed|asked|continued|returned|exclaimed|"
    "murmured|added|shouted|roared|whispered|went on|resumed|interrupted"
)

CHARACTERS = [
    {
        "id": "holmes",
        "name": "Sherlock Holmes",
        "work": "The Adventures of Sherlock Holmes",
        "author": "Arthur Conan Doyle",
        "kind": "fictional",
        "gutenberg": 1661,
        "extract": {"type": "attributed", "names": ["Sherlock Holmes", "Holmes"]},
    },
    {
        "id": "hamlet",
        "name": "Hamlet",
        "work": "Hamlet",
        "author": "William Shakespeare",
        "kind": "fictional",
        "gutenberg": 1524,
        "extract": {"type": "play", "label": "HAMLET."},
    },
    {
        "id": "silver",
        "name": "Long John Silver",
        "work": "Treasure Island",
        "author": "Robert Louis Stevenson",
        "kind": "fictional",
        "gutenberg": 120,
        "extract": {"type": "attributed", "names": ["Long John", "Silver"]},
    },
    {
        "id": "scrooge",
        "name": "Ebenezer Scrooge",
        "work": "A Christmas Carol",
        "author": "Charles Dickens",
        "kind": "fictional",
        "gutenberg": 46,
        "extract": {"type": "attributed", "names": ["Scrooge"]},
    },
    {
        "id": "lord_henry",
        "name": "Lord Henry Wotton",
        "work": "The Picture of Dorian Gray",
        "author": "Oscar Wilde",
        "kind": "fictional",
        "gutenberg": 174,
        "extract": {"type": "attributed", "names": ["Lord Henry"]},
    },
    {
        "id": "elizabeth",
        "name": "Elizabeth Bennet",
        "work": "Pride and Prejudice",
        "author": "Jane Austen",
        "kind": "fictional",
        "gutenberg": 1342,
        "extract": {"type": "attributed", "names": ["Elizabeth"]},
    },
    {
        "id": "marcus",
        "name": "Marcus Aurelius",
        "work": "Meditations (Meric Casaubon translation)",
        "author": "Marcus Aurelius",
        "kind": "real",
        "gutenberg": 2680,
        "extract": {"type": "meditations"},
    },
    {
        "id": "socrates",
        "name": "Socrates",
        "work": "Plato's Phaedrus (Benjamin Jowett translation)",
        "author": "Plato",
        "kind": "real",
        "gutenberg": 1636,
        "extract": {"type": "dialogue", "label": "SOCRATES:"},
    },
]

# The same test messages for every character, so differences between replies come from voice,
# not topic. None of them appear in any book.
EVAL_PROMPTS = [
    "What do you make of people who stare at their phones all day?",
    "My friend keeps borrowing money and never pays it back. What should I do?",
    "Describe your ideal morning.",
    "I have a job interview tomorrow and I'm nervous. Any advice?",
    "Is it ever right to lie?",
    "Someone insulted you in front of everyone. How do you answer them?",
    "What would you do with a free afternoon and no obligations?",
    "Explain how a train works to a child.",
    "Should I learn to cook, or is it a waste of time?",
    "Tell me about a mistake you regret.",
    "What makes a person truly trustworthy?",
    "It's been raining for a week. How do you keep your spirits up?",
]

PROMPT_INSTRUCTION = (
    "Below is a line someone said. Write the one short message, from another person, that this "
    "line could be a reply to. Do not name anyone, do not quote the line, and write in plain "
    "modern English. Answer with the message only.\n\nLine:\n{reply}"
)


def fetch(gutenberg_id: int, cache: Path) -> str:
    path = cache / f"pg{gutenberg_id}.txt"
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        url = f"https://www.gutenberg.org/cache/epub/{gutenberg_id}/pg{gutenberg_id}.txt"
        with urllib.request.urlopen(url, timeout=60) as resp:
            path.write_bytes(resp.read())
    text = path.read_text(encoding="utf-8-sig")
    start = re.search(r"^\*\*\* START OF .*$", text, re.M)
    end = re.search(r"^\*\*\* END OF .*$", text, re.M)
    return text[start.end() : end.start()] if start and end else text


def _words(text: str) -> int:
    return len(text.split())


def _clean(text: str) -> str:
    text = re.sub(r"_([^_]+)_", r"\1", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def _trim(text: str) -> str | None:
    """Keep passages of MIN..MAX words; cut long ones at the last sentence end before MAX."""
    if _words(text) < MIN_WORDS:
        return None
    if _words(text) <= MAX_WORDS:
        return text
    cut = " ".join(text.split()[:MAX_WORDS])
    ends = [m.end() for m in re.finditer(r"[.!?;](?=\s|$)", cut)]
    if not ends or _words(cut[: ends[-1]]) < MIN_WORDS:
        return None
    return cut[: ends[-1]]


def _paragraphs(body: str) -> list[str]:
    return [" ".join(p.split()) for p in re.split(r"\n\s*\n", body) if p.strip()]


def _join_quotes(para: str) -> str:
    """Join the quoted pieces of one paragraph into a single speech.

    A piece that ends in a comma before the narration ("…effect,” remarked Holmes. “This…")
    ends a sentence when the narration ends with a period, and continues it otherwise
    ("Dorian,” said Lord Henry, “I had…").
    """
    matches = list(re.finditer(r"“([^”]+)”?", para))
    pieces = []
    for i, m in enumerate(matches):
        piece = m.group(1).strip()
        if not piece:
            continue
        if piece.endswith(",") and i + 1 < len(matches):
            gap = para[m.end() : matches[i + 1].start()].strip()
            if gap.endswith("."):
                piece = piece[:-1] + "."
        pieces.append(piece)
    speech = " ".join(pieces)
    return speech[:-1] + "." if speech.endswith(",") else speech


def extract_attributed(body: str, names: list[str]) -> list[str]:
    """Quoted speech from paragraphs that attribute it to the character ("said Holmes")."""
    name_re = "|".join(re.escape(n) for n in names)
    possessive = r"(?!['’]s\b)"
    attrib = re.compile(
        rf"\b(?:{SPEECH_VERBS})\s+(?:{name_re})\b{possessive}|\b(?:{name_re})\s+(?:{SPEECH_VERBS})\b"
    )
    out = []
    for para in _paragraphs(body):
        para = re.sub(r'"([^"]*)("|$)', r"“\1\2", para).replace('"', "”")
        if not para.startswith("“") or not attrib.search(para):
            continue
        speech = _join_quotes(para)
        if speech:
            out.append(_clean(speech))
    return out


def extract_play(body: str, label: str) -> list[str]:
    """Speeches under a speaker label, verse line breaks kept, stage directions dropped."""
    out = []
    for block in re.split(r"\n\s*\n", body):
        lines = block.strip().splitlines()
        if not lines or lines[0].strip() != label:
            continue
        verse = [re.sub(r"\[.*?\]", "", ln).strip() for ln in lines[1:]]
        verse = [ln for ln in verse if ln and not ln.startswith("[")]
        if verse:
            out.append(_clean("\n".join(verse)))
    return out


def extract_dialogue(body: str, label: str) -> list[str]:
    """Turns that start with "LABEL: " in a Jowett dialogue."""
    turns = re.split(r"\n(?=[A-Z]{3,}: )", body)
    return [_clean(" ".join(t[len(label) :].split())) for t in turns if t.startswith(label)]


def extract_meditations(body: str) -> list[str]:
    """Numbered sections of books two to twelve (book one is a list of thanks)."""
    start = body.index("THE SECOND BOOK")
    end = body.index("APPENDIX", start)
    out = []
    for para in _paragraphs(body[start:end]):
        m = re.match(r"^[IVXLC]+\.\s+(.*)$", para)
        if m:
            out.append(_clean(m.group(1)))
    return out


def extract(character: dict, body: str) -> list[str]:
    spec = character["extract"]
    if spec["type"] == "attributed":
        raw = extract_attributed(body, spec["names"])
    elif spec["type"] == "play":
        raw = extract_play(body, spec["label"])
    elif spec["type"] == "dialogue":
        raw = extract_dialogue(body, spec["label"])
    else:
        raw = extract_meditations(body)
    seen, passages = set(), []
    for text in raw:
        trimmed = _trim(text)
        if trimmed and trimmed not in seen:
            seen.add(trimmed)
            passages.append(trimmed)
    return passages


def write_prompts(dataset: dict) -> None:
    import mlx_lm
    from mlx_lm.sample_utils import make_sampler

    model, tokenizer = mlx_lm.load(PROMPT_MODEL)
    sampler = make_sampler(temp=0.0)
    for character in dataset["characters"]:
        for pair in character["train"]:
            messages = [{"role": "user", "content": PROMPT_INSTRUCTION.format(reply=pair["reply"])}]
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            text = mlx_lm.generate(model, tokenizer, prompt=prompt, max_tokens=60, sampler=sampler)
            pair["prompt"] = text.strip().strip('"“”').strip()
        print(f"  prompts written for {character['name']}", flush=True)


def build(cache: Path, with_prompts: bool) -> dict:
    characters = []
    for spec in CHARACTERS:
        passages = extract(spec, fetch(spec["gutenberg"], cache))
        need = N_TRAIN + N_REFERENCE
        if len(passages) < need:
            raise SystemExit(f"{spec['name']}: {len(passages)} passages, need {need}")
        picked = random.Random(f"{SEED}:{spec['id']}").sample(passages, need)
        print(f"{spec['name']}: {len(passages)} candidate passages, using {need}", flush=True)
        characters.append(
            {
                **{k: v for k, v in spec.items() if k != "extract"},
                "train": [{"prompt": "", "reply": text} for text in picked[:N_TRAIN]],
                "reference": picked[N_TRAIN:],
            }
        )
    dataset = {
        "version": "1",
        "description": (
            "Roleplay benchmark: real lines from public-domain books (Project Gutenberg). "
            "'train' lines teach a soul; 'reference' lines are held out for style matching. "
            "Training prompts were written by a local model; eval_prompts are shared by all characters."
        ),
        "prompt_model": PROMPT_MODEL if with_prompts else None,
        "eval_prompts": EVAL_PROMPTS,
        "characters": characters,
    }
    if with_prompts:
        write_prompts(dataset)
    return dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-prompts", action="store_true", help="skip the local model step")
    parser.add_argument("--cache-dir", type=Path, default=CACHE)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    dataset = build(args.cache_dir, with_prompts=not args.no_prompts)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dataset, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
