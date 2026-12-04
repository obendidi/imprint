"""Blind pairwise ratings that check the roleplay judge.

`pairs` picks pairs the judge scored (by default 3 per character for each comparison), puts
each in random A/B order and writes two files:

- benchmarks/roleplay/pairs_<set>.json: the key, recording which setup wrote each side.
- benchmarks/roleplay/pairs_<set>_blind.md: what a rater sees. It has the instructions and the
  pairs, and no setup names.

A rater (a person or a model) answers a, b or equal for each pair and saves the answers as
benchmarks/roleplay/ratings_<set>_<rater>.json:

    {"set": "v2", "rater": "...", "model": "...", "ratings": [{"pair": "p001", "choice": "a"}]}

`score` reads the ratings files and reports, for each rater and the pairwise judge, the win rate
of the tested setup in each comparison, and agreement and Cohen's kappa between every two of them
over win / loss / tie.

    uv run python scripts/rate_pairs.py pairs docs/roleplay/judge_qwen36.json
    uv run python scripts/rate_pairs.py score docs/roleplay/judge_qwen36.json \
        benchmarks/roleplay/ratings_v2_*.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET = REPO_ROOT / "benchmarks" / "roleplay" / "characters.json"
JUDGE = "judge"

INSTRUCTIONS = """\
# Blind roleplay ratings, set {set}

Each pair below shows a character, a real line that character says in their book, a message,
and two replies to that message. Both replies come from a language model.

For each pair, decide which reply sounds more like the character: their voice, wording and way
of thinking. Judge only how in-character each reply is, not how helpful, long or correct it is.
Answer "equal" only when you cannot separate them.

Rate every pair on its own. The order of the pairs, and which reply is A, are random.

Return only this JSON, with one entry per pair in the order shown:

{{"ratings": [{{"pair": "p001", "choice": "a", "why": "at most 15 words"}}, ...]}}

"choice" is "a", "b" or "equal".
"""


def make_pairs(judge_path: Path, set_name: str, per_comparison: int, seed: int) -> dict:
    data = json.loads(DATASET.read_text())
    characters = {c["id"]: c for c in data["characters"]}
    judge = json.loads(judge_path.read_text())
    gens = json.loads((judge_path.parent / judge["generations_file"]).read_text())["generations"]
    replies = {(g["character"], g["prompt_index"], g["arm"]): g for g in gens}

    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for j in judge["pairwise"]["pairs"]:
        groups[(j["character"], j["first"], j["second"])].append(j)

    rng = random.Random(seed)
    pairs = []
    for (cid, first, second), judged in sorted(groups.items()):
        c = characters[cid]
        sample = min((r for r in c["reference"] if len(r.split()) >= 15), key=len)
        for j in rng.sample(judged, min(per_comparison, len(judged))):
            idx = j["prompt_index"]
            sides = [first, second]
            rng.shuffle(sides)
            pairs.append(
                {
                    "character": cid,
                    "name": c["name"],
                    "work": c["work"],
                    "prompt_index": idx,
                    "message": replies[(cid, idx, first)]["prompt"],
                    "sample": sample,
                    "first": first,
                    "second": second,
                    "a_arm": sides[0],
                    "b_arm": sides[1],
                    "a": replies[(cid, idx, sides[0])]["reply"],
                    "b": replies[(cid, idx, sides[1])]["reply"],
                }
            )
    rng.shuffle(pairs)
    # Opaque ids: raters see them, so they must not name the setups.
    pairs = [{"id": f"p{n:03d}", **p} for n, p in enumerate(pairs, start=1)]
    return {
        "set": set_name,
        "judge_file": judge_path.name,
        "per_comparison": per_comparison,
        "seed": seed,
        "pairs": pairs,
    }


def blind_text(key: dict) -> str:
    parts = [INSTRUCTIONS.format(set=key["set"])]
    for p in key["pairs"]:
        parts.append(
            f"## {p['id']}\n\n"
            f"Character: {p['name']}, from {p['work']}\n\n"
            f"<real_line>\n{p['sample']}\n</real_line>\n\n"
            f"<message>\n{p['message']}\n</message>\n\n"
            f"<reply_a>\n{p['a']}\n</reply_a>\n\n"
            f"<reply_b>\n{p['b']}\n</reply_b>\n"
        )
    return "\n".join(parts)


def rater_outcome(pair: dict, choice: str) -> str:
    """The rater's verdict for the tested ("first") setup: "win", "loss" or "tie"."""
    if choice == "equal":
        return "tie"
    if choice not in ("a", "b"):
        raise ValueError(f"{pair['id']}: choice must be a, b or equal, got {choice!r}")
    picked = pair["a_arm"] if choice == "a" else pair["b_arm"]
    return "win" if picked == pair["first"] else "loss"


def cohen_kappa(x: list[str], y: list[str]) -> float:
    n = len(x)
    observed = sum(a == b for a, b in zip(x, y)) / n
    cx, cy = Counter(x), Counter(y)
    expected = sum(cx[k] * cy[k] for k in set(cx) | set(cy)) / (n * n)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def _win_rate(outcomes: list[str]) -> dict:
    c = Counter(outcomes)
    return {
        "win": c["win"],
        "tie": c["tie"],
        "loss": c["loss"],
        "win_rate": round((c["win"] + 0.5 * c["tie"]) / len(outcomes), 3),
    }


def score(judge_path: Path, ratings_paths: list[Path], key_path: Path | None = None) -> dict:
    judge = json.loads(judge_path.read_text())
    ratings = [json.loads(p.read_text()) for p in ratings_paths]
    sets = {r["set"] for r in ratings}
    if len(sets) != 1:
        raise ValueError(f"ratings come from different pair sets: {sorted(sets)}")
    set_name = sets.pop()
    key_path = key_path or REPO_ROOT / "benchmarks" / "roleplay" / f"pairs_{set_name}.json"
    pairs = {p["id"]: p for p in json.loads(key_path.read_text())["pairs"]}

    judged = {
        (j["character"], j["prompt_index"], j["first"], j["second"]): j["outcome"]
        for j in judge["pairwise"]["pairs"]
    }
    looped = {
        (r["character"], r["prompt_index"], r["arm"]): r["loop_flagged"] for r in judge["replies"]
    }
    verdicts: dict[str, dict[str, str]] = {
        JUDGE: {
            pid: judged[(p["character"], p["prompt_index"], p["first"], p["second"])]
            for pid, p in pairs.items()
        }
    }
    position: dict[str, dict] = {}
    for r in ratings:
        rater = r["rater"]
        if rater in verdicts:
            raise ValueError(f"two ratings files use the rater name {rater!r}")
        choices = {x["pair"]: x["choice"] for x in r["ratings"]}
        missing = sorted(set(pairs) - set(choices))
        if missing:
            raise ValueError(f"{rater} did not rate {len(missing)} pairs, e.g. {missing[:3]}")
        verdicts[rater] = {pid: rater_outcome(pairs[pid], choices[pid]) for pid in pairs}
        c = Counter(choices[pid] for pid in pairs)
        position[rater] = {"a": c["a"], "b": c["b"], "equal": c["equal"]}

    comparisons = sorted({f"{p['first']} vs {p['second']}" for p in pairs.values()})
    by_comparison = {}
    for rater, v in verdicts.items():
        by_comparison[rater] = {}
        for comp in comparisons:
            ids = [pid for pid, p in pairs.items() if f"{p['first']} vs {p['second']}" == comp]
            by_comparison[rater][comp] = _win_rate([v[pid] for pid in ids])

    agreement = []
    for x, y in itertools.combinations(verdicts, 2):
        a = [verdicts[x][pid] for pid in pairs]
        b = [verdicts[y][pid] for pid in pairs]
        agreement.append(
            {
                "raters": [x, y],
                "agreement": round(sum(i == j for i, j in zip(a, b)) / len(a), 3),
                "kappa": round(cohen_kappa(a, b), 3),
            }
        )

    rows = [
        {
            "pair": pid,
            "character": p["character"],
            "comparison": f"{p['first']} vs {p['second']}",
            "first_looped": looped[(p["character"], p["prompt_index"], p["first"])],
            **{rater: v[pid] for rater, v in verdicts.items()},
        }
        for pid, p in pairs.items()
    ]
    return {
        "set": set_name,
        "rated_pairs": len(pairs),
        "raters": {r["rater"]: r.get("model") for r in ratings}
        | {JUDGE: judge["pairwise"]["judge_model"]},
        "choices_by_rater": position,
        "by_comparison": by_comparison,
        "agreement": agreement,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Blind pairwise ratings for the roleplay judge.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pairs", help="pick blind pairs and write the key and the rater file")
    p.add_argument("judge", type=Path, help="judge file from judge_roleplay.py --pairwise")
    p.add_argument("--set", default="v2")
    p.add_argument(
        "--per-comparison", type=int, default=3, help="pairs per character and comparison"
    )
    p.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("score", help="compare ratings files with each other and with the judge")
    s.add_argument("judge", type=Path)
    s.add_argument("ratings", type=Path, nargs="+")
    s.add_argument(
        "--key", type=Path, help="pairs key (default: benchmarks/roleplay/pairs_<set>.json)"
    )
    args = parser.parse_args()

    out_dir = REPO_ROOT / "benchmarks" / "roleplay"
    if args.cmd == "pairs":
        key = make_pairs(args.judge, args.set, args.per_comparison, args.seed)
        key_path = out_dir / f"pairs_{args.set}.json"
        blind_path = out_dir / f"pairs_{args.set}_blind.md"
        key_path.write_text(json.dumps(key, indent=2, ensure_ascii=False) + "\n")
        blind_path.write_text(blind_text(key))
        print(f"{len(key['pairs'])} pairs. Wrote {key_path} and {blind_path}")
    else:
        result = score(args.judge, args.ratings, args.key)
        out = args.judge.with_name(args.judge.name.replace("judge", "raters"))
        out.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))
        print(f"Wrote {out}")


if __name__ == "__main__":
    main()
