"""The onboarding wizard trains only on the pasted messages unless the Founder Voice preset is chosen."""

from __future__ import annotations

from imprint.corpus import FOUNDER_VOICE_TRAIN, MIN_PASTED_EXAMPLES, synthesize_onboarding_profile

FOUNDER_REPLIES = {ex.preferred_response for ex in FOUNDER_VOICE_TRAIN}
MINE = ["Short answer: no, the migration isn't done.", "Merci pour le retour, on garde la version actuelle."]


def _synth(**overrides: object) -> dict:
    args = {
        "display_name": "Me",
        "decision_style": "Answer first",
        "formatting_rules": "Short bullets",
        "pet_peeves": "Great question!",
        "sample_messages": MINE,
        "include_founder_pack": False,
    }
    args.update(overrides)
    return synthesize_onboarding_profile(**args)


def test_few_messages_are_not_padded_with_founder_voice() -> None:
    data = _synth()
    assert data["pasted_examples"] == 2
    assert data["min_pasted_examples"] == MIN_PASTED_EXAMPLES == 4
    assert [p["preferred_response"] for p in data["pairs"]] == MINE
    assert not FOUNDER_REPLIES & {p["preferred_response"] for p in data["pairs"]}


def test_founder_preset_is_added_only_when_asked() -> None:
    data = _synth(include_founder_pack=True)
    assert data["pasted_examples"] == 2
    assert len(data["pairs"]) == 2 + len(FOUNDER_VOICE_TRAIN)


def test_empty_answers_do_not_borrow_the_founder_profile() -> None:
    data = _synth(decision_style="", formatting_rules="", pet_peeves="")
    assert data["summary"] == ""
    assert data["voice_traits"] == []
    assert all(p["note"] == "" for p in data["pairs"])


def test_short_messages_do_not_count() -> None:
    data = _synth(sample_messages=["ok", "sounds good", *MINE])
    assert data["pasted_examples"] == 2
