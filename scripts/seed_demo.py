"""Seed a realistic demo workspace (Fact Ledger + voice corrections) for Imprint."""

from __future__ import annotations

from imprint.config import Settings
from imprint.storage import ImprintStore

SAMPLE_PROFILE = {
    "display_name": "Founder Executive Voice",
    "summary": (
        "Direct, conclusion-first technical advisor. Leads with the decision in line 1, "
        "uses concrete numbers and short bullets, skips pleasantries and filler adjectives, "
        "and ends with one explicit next step."
    ),
    "voice_traits": [
        "Conclusion first",
        "No filler or pleasantries",
        "Concrete numbers over adjectives",
        "One clear next step",
    ],
}

SAMPLE_FACTS = [
    (
        "project",
        "Imprint Q4 hardware target",
        "Primary local machine is Apple M4 Pro with 48 GB unified RAM; target decode speed >= 40 tok/s.",
    ),
    (
        "constraint",
        "Privacy boundary",
        "Open-weights local models only. No user facts stored inside weights via model editing; facts stay in SQLite.",
    ),
    (
        "date",
        "Design partner demo",
        "First external demo scheduled for Tuesday at 10:00 CET with 3 engineering founders.",
    ),
    (
        "person",
        "Alex (infra lead)",
        "Prefers Terraform plans attached before any cloud deploy; owns the staging cluster.",
    ),
]

SAMPLE_CORRECTIONS = [
    (
        "Should we launch the beta with 12 features or cut scope to 3?",
        "That is a great question! There are many pros and cons to consider when launching a beta product.",
        "Cut scope to 3 features.\n- 3 working features ship this week; 12 half-tested features delay feedback by 3 weeks.\n- Next step: pick the 3 workflows a user hits in their first 5 minutes and drop the rest.",
        "Conclusion first, no pleasantries, concrete tradeoff, 1 next step",
    ),
    (
        "Draft a quick status note to Alex about the staging rollout.",
        "Hi Alex! I hope you are having a wonderful week! I just wanted to reach out and let you know...",
        "Alex — staging rollout is ready for review.\n- Terraform plan is attached; zero destructive changes.\n- Next step: confirm apply window so I can run the migration.",
        "Direct message style matching Alex's Terraform preference",
    ),
    (
        "Why did our latency jump after adding the 8 KB markdown profile to the system prompt?",
        "Adding large markdown files to a prompt can significantly impact performance in several ways.",
        "Prefill cost grew linearly with the 8 KB (~2,000 token) system prompt on every turn.\n- Fix: move stable style habits into the 1 KB PorTAL weight vector and retrieve only 2-3 ledger lines per query.\n- Next step: measure p50 TTFT before and after removing the static markdown.",
        "Concrete root cause, concrete fix, concrete metric",
    ),
    (
        "Can we store a user's calendar and phone numbers directly inside LoRA weights?",
        "You could potentially train a LoRA adapter on personal facts, though there are tradeoffs.",
        "No. Keep exact facts in the SQLite ledger, not in weights.\n- Fact editing degrades after ~1,000 updates and cannot guarantee clean deletion.\n- Next step: route dates and contacts through BM25 ledger retrieval and restrict weights to voice and habits.",
        "Clear binary answer backed by evidence",
    ),
    (
        "Summarize the tradeoff between Qwen3.6-35B-A3B and a dense 8B model on a 48 GB Mac.",
        "Both models are excellent options depending on your specific use case and requirements!",
        "Use Qwen3.6-35B-A3B (4-bit MLX) as the primary local brain.\n- It uses 20.4 GB RAM with only 3B active parameters per token, matching small-model speed while keeping 35B knowledge.\n- Next step: freeze the 256 routed experts and attach rank-8 PorTAL to the last 8 shared experts (0.94 MiB).",
        "Direct pick + hardware numbers + concrete architecture",
    ),
    (
        "How should I reply to a prospect asking for a custom SLA before trying the demo?",
        "Thank you so much for your interest! We would be thrilled to discuss custom SLA options with you.",
        "Defer SLA negotiation until after Tuesday's live demo.\n- Agreeing to uptime terms before validating the workflow wastes 2 weeks of legal review.\n- Next step: reply with a 15-minute demo link and offer SLA terms once they confirm fit.",
        "No flattery, crisp business judgment",
    ),
]


def seed_workspace(store: ImprintStore) -> dict[str, int]:
    store.update_profile(
        display_name=SAMPLE_PROFILE["display_name"],
        summary=SAMPLE_PROFILE["summary"],
        voice_traits=SAMPLE_PROFILE["voice_traits"],
    )
    existing_facts = {f.title for f in store.list_facts()}
    facts_added = 0
    for cat, title, content in SAMPLE_FACTS:
        if title not in existing_facts:
            store.add_fact(category=cat, title=title, content=content)
            facts_added += 1

    existing_corrs = {c.prompt for c in store.list_corrections()}
    corrs_added = 0
    for prompt, base, pref, note in SAMPLE_CORRECTIONS:
        if prompt not in existing_corrs:
            store.add_correction(
                prompt=prompt,
                base_response=base,
                preferred_response=pref,
                note=note,
            )
            corrs_added += 1
    return {"facts_added": facts_added, "corrections_added": corrs_added}


def main() -> None:
    cfg = Settings.from_env()
    store = ImprintStore(cfg.data_dir / "imprint.db")
    res = seed_workspace(store)
    print(f"Seeded Imprint workspace at {cfg.data_dir}: {res}")


if __name__ == "__main__":
    main()
