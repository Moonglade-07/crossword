"""Tests verifying every policy field changes generation or grid selection and clamps safely."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from engine import creator, grid, policy


def _cand(
    answer: str,
    topic: str,
    *,
    diff: str = "medium",
    headline: bool = False,
) -> dict:
    return {
        "answer": answer,
        "clue": f"Clue for {topic} story item",
        "word_type": "common",
        "difficulty_label": diff,
        "topic": topic,
        "title": f"Headline {answer if headline else 'other'}",
        "url": f"https://example.com/{topic}/{answer.lower()}",
        "published_date": "2026-12-20",
        "answer_in_headline": headline,
    }


def _rich_pool() -> list[dict]:
    # 10 words per topic with a rich mix of lengths (3..8), difficulties, and headline flags.
    sports = [
        ("ACE", "easy", True), ("GOAL", "easy", True), ("RALLY", "medium", False),
        ("DERBY", "medium", True), ("WICKET", "news_only", False), ("STRIKER", "news_only", False),
        ("SPRINT", "easy", False), ("TROPHY", "news_only", True), ("MEDAL", "medium", False),
        ("PENALTY", "easy", False),
    ]
    ent = [
        ("ACT", "easy", True), ("SONG", "easy", True), ("DRAMA", "medium", False),
        ("STAGE", "medium", True), ("ALBUM", "news_only", False), ("TRAILER", "news_only", False),
        ("SINGER", "easy", False), ("CINEMA", "news_only", True), ("NOVEL", "medium", False),
        ("CONCERT", "easy", False),
    ]
    ca = [
        ("TAX", "easy", True), ("VOTE", "easy", True), ("TRADE", "medium", False),
        ("TARIFF", "medium", True), ("BUDGET", "news_only", False), ("MERGER", "news_only", False),
        ("SENATE", "easy", False), ("MARKET", "news_only", True), ("ENERGY", "medium", False),
        ("SUMMIT", "easy", False),
    ]
    pool = []
    for w, d, h in sports:
        pool.append(_cand(w, "sports", diff=d, headline=h))
    for w, d, h in ent:
        pool.append(_cand(w, "entertainment", diff=d, headline=h))
    for w, d, h in ca:
        pool.append(_cand(w, "current_affairs", diff=d, headline=h))
    return pool


def test_v0_matches_baseline_defaults():
    v0 = policy.default_v0_policy()
    assert v0.version == "v0"
    assert sum(v0.topic_quota.values()) == 8
    assert all(v >= 2 for v in v0.topic_quota.values())
    assert v0.difficulty_mix == {"easy": 3, "medium": 2, "news_only": 3}
    assert v0.headline_answer_count == 2
    assert v0.clue_directness == {"sports": 3, "entertainment": 3, "current_affairs": 3}
    assert v0.preferred_length_range == [4, 8]
    assert v0.clue_rules == []


def test_policy_topic_quota_changes_grid_selection():
    pool = _rich_pool()
    res_ent4 = grid.build_grid(
        pool,
        topic_quota={"sports": 2, "entertainment": 4, "current_affairs": 2},
        difficulty_mix=None,
        min_headline_answers=0,
        seed=42,
    )
    res_sp4 = grid.build_grid(
        pool,
        topic_quota={"sports": 4, "entertainment": 2, "current_affairs": 2},
        difficulty_mix=None,
        min_headline_answers=0,
        seed=42,
    )
    assert res_ent4["topic_quota_achieved"] == {"sports": 2, "entertainment": 4, "current_affairs": 2}
    assert res_sp4["topic_quota_achieved"] == {"sports": 4, "entertainment": 2, "current_affairs": 2}


def test_policy_difficulty_mix_changes_grid_selection():
    pool = _rich_pool()
    res_a = grid.build_grid(
        pool,
        difficulty_mix={"easy": 5, "medium": 1, "news_only": 2},
        min_headline_answers=0,
        seed=42,
    )
    res_b = grid.build_grid(
        pool,
        difficulty_mix={"easy": 2, "medium": 3, "news_only": 3},
        min_headline_answers=0,
        seed=42,
    )
    assert res_a["difficulty_mix_achieved"] == {"easy": 5, "medium": 1, "news_only": 2}
    assert res_b["difficulty_mix_achieved"] == {"easy": 2, "medium": 3, "news_only": 3}


def test_policy_headline_answer_count_changes_grid_and_prompt():
    pool = _rich_pool()
    cand_hl = {c["answer"]: c["answer_in_headline"] for c in pool}
    res0 = grid.build_grid(pool, difficulty_mix=None, min_headline_answers=0, seed=42)
    res5 = grid.build_grid(pool, difficulty_mix=None, min_headline_answers=5, seed=42)
    hl0 = sum(1 for w in res0["words"] if cand_hl[w["answer"]])
    hl5 = sum(1 for w in res5["words"] if cand_hl[w["answer"]])
    assert hl5 >= 5
    assert hl5 != hl0 or hl0 <= 5

    articles = {"A00": {"headline": "H", "body": "B " * 250, "topic": "sports"}}
    p_v0 = creator._build_topic_generation_prompt("sports", articles, policy=policy.default_v0_policy())
    p_hl = creator._build_topic_generation_prompt(
        "sports",
        articles,
        policy=policy.Policy(headline_answer_count=5),
    )
    assert "HEADLINE EMPHASIS" not in p_v0
    assert "HEADLINE EMPHASIS" in p_hl


def test_policy_clue_directness_changes_generation_prompt():
    articles = {"A00": {"headline": "H", "body": "B " * 250, "topic": "sports"}}
    p_low = creator._build_topic_generation_prompt(
        "sports",
        articles,
        policy=policy.Policy(clue_directness={"sports": 1, "entertainment": 3, "current_affairs": 3}),
    )
    p_high = creator._build_topic_generation_prompt(
        "sports",
        articles,
        policy=policy.Policy(clue_directness={"sports": 5, "entertainment": 3, "current_affairs": 3}),
    )
    p_ent = creator._build_topic_generation_prompt(
        "entertainment",
        {"A01": {"headline": "H", "body": "B " * 250, "topic": "entertainment"}},
        policy=policy.Policy(clue_directness={"sports": 5, "entertainment": 3, "current_affairs": 3}),
    )
    assert "1/5 (INDIRECT)" in p_low
    assert "5/5 (NEAR PARAPHRASE)" in p_high
    assert "directness =" not in p_ent.lower()


def test_policy_preferred_length_range_changes_prompt_and_grid():
    articles = {"A00": {"headline": "H", "body": "B " * 250, "topic": "sports"}}
    p_short = creator._build_topic_generation_prompt(
        "sports",
        articles,
        policy=policy.Policy(preferred_length_range=[3, 5]),
    )
    p_long = creator._build_topic_generation_prompt(
        "sports",
        articles,
        policy=policy.Policy(preferred_length_range=[6, 8]),
    )
    assert "STRONGLY PREFER 3-5 letters" in p_short
    assert "STRONGLY PREFER 6-8 letters" in p_long

    pool = _rich_pool()
    g_short = grid.build_grid(pool, difficulty_mix=None, min_headline_answers=0, preferred_length_range=(3, 5), seed=42)
    g_long = grid.build_grid(pool, difficulty_mix=None, min_headline_answers=0, preferred_length_range=(6, 8), seed=42)
    avg_short = sum(len(w["answer"]) for w in g_short["words"]) / 8.0
    avg_long = sum(len(w["answer"]) for w in g_long["words"]) / 8.0
    assert avg_short < avg_long


def test_policy_clue_rules_change_prompt_and_clamp_forbidden_entities():
    articles = {"A00": {"headline": "H", "body": "B " * 250, "topic": "sports"}}
    pol = policy.Policy(clue_rules=["Prefer concrete action verbs over vague labels."])
    prompt = creator._build_topic_generation_prompt("sports", articles, policy=pol)
    assert "ADDITIONAL CLUE RULES:" in prompt
    assert "Prefer concrete action verbs over vague labels." in prompt

    # Clamping: max 2 changes, steps clamped, specific names rejected from clue_rules, max 8 rules.
    v0 = policy.default_v0_policy()
    changes = [
        policy.ProposedChange(
            field="clue_directness",
            sports_directness=5,  # clamped to 3+1=4
            reason="Sports was too hard",
            predicted_effect=policy.PredictedEffect(
                sports_fan="up", entertainment_fan="same", current_affairs_fan="same"
            ),
        ),
        policy.ProposedChange(
            field="clue_rules",
            rule_action="add",
            rule_text="Always write clearer clues about Trump and Tottenham.",
            reason="Bad entity-specific rule",
            predicted_effect=policy.PredictedEffect(
                sports_fan="up", entertainment_fan="same", current_affairs_fan="up"
            ),
        ),
        policy.ProposedChange(
            field="headline_answer_count",
            headline_answer_count=8,  # 3rd change ignored (at most 2!)
            reason="Too many changes",
            predicted_effect=policy.PredictedEffect(
                sports_fan="up", entertainment_fan="up", current_affairs_fan="up"
            ),
        ),
    ]
    v1, applied, skipped = policy.apply_changes(
        v0,
        changes,
        new_version="v1",
        forbidden_rule_terms={"Trump", "Tottenham", "PATEL"},
    )
    assert v1.clue_directness["sports"] == 4
    assert v1.clue_rules == []
    assert v1.headline_answer_count == 2
    assert len(applied) == 1
    assert any("naming specific entity" in s for s in skipped)
