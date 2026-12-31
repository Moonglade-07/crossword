"""Tests for creator per-topic generation, validation, editor pass, and quota behavior."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from google.genai import errors

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from engine import config, creator, llm


def _sample_articles() -> list[dict[str, str]]:
    return [
        {
            "headline": "Mbappé scores twice as Real Madrid win derby",
            "url": "https://example.com/football/mbappe",
            "published_date": "2026-12-20",
            "body": (
                "Kylian Mbappé struck twice at the stadium while the BBC and UEFA watched. "
                "The striker celebrated a dramatic victory before Anthony Barry watched from the stands."
            ),
            "topic": "sports",
        },
        {
            "headline": "Indie singer adds five tour dates after debut album",
            "url": "https://example.com/music/singer",
            "published_date": "2026-12-20",
            "body": (
                "The songwriter released a midnight album featuring eleven tracks and confirmed "
                "five additional arena concerts after tickets sold out rapidly."
            ),
            "topic": "entertainment",
        },
        {
            "headline": "Rival airlines agree merger after budget talks",
            "url": "https://example.com/business/merger",
            "published_date": "2026-12-20",
            "body": (
                "Regulators reviewed the airline deal after months of negotiations in the House of Lords "
                "concerning annual spending and passenger fares across Wessex Water routes."
            ),
            "topic": "current_affairs",
        },
    ]


def test_creator_per_topic_validation_and_strict_editor_pass():
    articles = _sample_articles()

    sports_batch = {
        "candidates": [
            # Valid common headline word
            {"answer": "DERBY", "clue": "Local football rivalry won by Real Madrid", "article_id": "A00", "word_type": "common"},
            # Valid common body word
            {"answer": "STRIKER", "clue": "Forward footballer who netted two winning goals", "article_id": "A00", "word_type": "common"},
            # Valid widely known name (accent-folded Mbappé -> MBAPPE)
            {"answer": "MBAPPE", "clue": "French forward who scored twice for Madrid", "article_id": "A00", "word_type": "name"},
            # Reject: split-name clue continuing partner name ('Barry ...' for ANTHONY)
            {"answer": "ANTHONY", "clue": "Barry watched the match from the stands", "article_id": "A00", "word_type": "name"},
            # Reject: clue over 12 words
            {"answer": "STADIUM", "clue": "The very large sports venue where the famous French forward scored twice today", "article_id": "A00", "word_type": "common"},
            # Reject: all-caps acronym
            {"answer": "BBC", "clue": "British public television and radio broadcaster", "article_id": "A00", "word_type": "name"},
            # Reject: Title-Case acronym
            {"answer": "UEFA", "clue": "European football governing association", "article_id": "A00", "word_type": "name"},
        ]
    }
    ent_batch = {
        "candidates": [
            # Valid common word
            {"answer": "ARENA", "clue": "Large concert venue hosting five extra dates", "article_id": "A01", "word_type": "common"},
            # Reject: clue contains inflected form of answer ('singing' vs SINGER)
            {"answer": "SINGER", "clue": "Artist known for singing live on stage", "article_id": "A01", "word_type": "common"},
            # Reject: clue contains answer directly
            {"answer": "ALBUM", "clue": "Eleven-track album released at midnight", "article_id": "A01", "word_type": "common"},
        ]
    }
    ca_batch = {
        "candidates": [
            # Valid common headline word
            {"answer": "MERGER", "clue": "Corporate deal combining two rival airlines", "article_id": "A02", "word_type": "common"},
            # Valid common headline word (will be dropped by editor for score < 4)
            {"answer": "BUDGET", "clue": "Secret military defense spending plan", "article_id": "A02", "word_type": "common"},
            # Reject: split proper-noun clue ('Water ...' for WESSEX)
            {"answer": "WESSEX", "clue": "Water routes reviewed during airline talks", "article_id": "A02", "word_type": "name"},
            # Reject: joined multi-word phrase
            {"answer": "HOUSELORDS", "clue": "Upper legislative chamber in London", "article_id": "A02", "word_type": "name"},
        ]
    }

    # Surviving code-valid indices: 0=DERBY, 1=STRIKER, 2=MBAPPE, 3=ARENA, 4=MERGER, 5=BUDGET
    editor_batch = {
        "reviews": [
            {"index": 0, "true_to_article": True, "single_clear_answer": True, "reads_naturally": True, "word_type": "common", "widely_known_name": True, "fairness": 5, "enjoyment": 4, "reason": "Crisp clue"},
            {"index": 1, "true_to_article": True, "single_clear_answer": True, "reads_naturally": True, "word_type": "common", "widely_known_name": True, "fairness": 4, "enjoyment": 4, "reason": "Clear definition"},
            {"index": 2, "true_to_article": True, "single_clear_answer": True, "reads_naturally": True, "word_type": "name", "widely_known_name": True, "fairness": 5, "enjoyment": 5, "reason": "Famous player"},
            {"index": 3, "true_to_article": True, "single_clear_answer": True, "reads_naturally": True, "word_type": "common", "widely_known_name": True, "fairness": 4, "enjoyment": 4, "reason": "Good common word"},
            {"index": 4, "true_to_article": True, "single_clear_answer": True, "reads_naturally": True, "word_type": "common", "widely_known_name": True, "fairness": 5, "enjoyment": 5, "reason": "Strong clue"},
            {"index": 5, "true_to_article": False, "single_clear_answer": True, "reads_naturally": True, "word_type": "common", "widely_known_name": True, "fairness": 2, "enjoyment": 3, "reason": "Not a military plan"},
        ]
    }

    calls = []

    def fake_llm_call(**kwargs):
        sid = str(kwargs["sample_id"])
        calls.append((kwargs["model"], sid))
        if sid.endswith("-sports"):
            return sports_batch
        if sid.endswith("-entertainment"):
            return ent_batch
        if sid.endswith("-current_affairs"):
            return ca_batch
        if sid.startswith("control-"):
            lines = [ln for ln in kwargs["prompt"].splitlines() if ln.strip() and ln[0].isdigit()]
            return {"guesses": [{"index": i, "guess": ""} for i in range(len(lines))]}
        assert sid.startswith("editor-")
        return editor_batch

    with patch("engine.creator.llm.generate_json", side_effect=fake_llm_call):
        res = creator.generate_candidates("2026-12-20", articles=articles)

    assert calls[:4] == [
        (config.CREATOR_MODEL, "candidates-2026-12-20-sports"),
        (config.CREATOR_MODEL, "candidates-2026-12-20-entertainment"),
        (config.CREATOR_MODEL, "candidates-2026-12-20-current_affairs"),
        (config.PLAYER_MODEL, "editor-2026-12-20"),
    ]
    assert all(m == config.PLAYER_MODEL and s.startswith("control-2026-12-20") for m, s in calls[4:])

    answers = [c["answer"] for c in res["candidates"]]
    assert answers == ["DERBY", "STRIKER", "MBAPPE", "ARENA", "MERGER"]

    by_ans = {c["answer"]: c for c in res["candidates"]}
    assert by_ans["DERBY"]["word_type"] == "common"
    assert by_ans["DERBY"]["answer_in_headline"] is True
    assert by_ans["STRIKER"]["answer_in_headline"] is False
    assert by_ans["MBAPPE"]["word_type"] == "name"

    stats = res["stats"]
    assert stats["code_rejected"] == 8
    assert stats["editor_rejected"] == 1
    assert len(stats["rejection_examples"]) == 9


def test_quota_limits_and_503_retry_cap():
    assert config.get_model_limits("gemini-3.8-flash") == config.ModelLimits(rpm=5, rpd=20, tpm=250_000)
    assert config.get_model_limits("gemini-3.5-flash-lite") == config.ModelLimits(rpm=15, rpd=500, tpm=250_000)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        with (
            patch.object(config, "LLM_CACHE_DIR", tmp_path / "llm"),
            patch.object(config, "LLM_USAGE_FILE", tmp_path / "usage.json"),
            patch.object(config, "GEMINI_API_KEY", "test-key"),
        ):
            llm._client = None
            llm._rpm_windows.clear()
            llm._tpm_windows.clear()
            llm._call_counts.clear()

            err_503 = errors.APIError(
                503,
                {"error": {"code": 503, "status": "UNAVAILABLE", "message": "High demand"}},
            )
            fake_client = MagicMock()
            fake_client.models.generate_content.side_effect = [err_503, err_503, err_503, err_503]
            llm._client = fake_client

            with patch("engine.llm.time.sleep") as mock_sleep:
                with pytest.raises(llm.LLMError, match="503 UNAVAILABLE after 2 retries"):
                    llm.generate_json(
                        "test 503",
                        {"type": "object", "properties": {"ok": {"type": "boolean"}}},
                        model=config.CREATOR_MODEL,
                        base_backoff=0.01,
                        use_cache=False,
                    )

            assert fake_client.models.generate_content.call_count == 3
            assert mock_sleep.call_count == 2
            assert llm.get_daily_usage(config.CREATOR_MODEL) == 3

            saved_usage = json.loads((tmp_path / "usage.json").read_text(encoding="utf-8"))
            assert saved_usage[llm._quota_day_str()][config.CREATOR_MODEL] == 3


def test_shared_model_quota_across_creator_and_player_calls():
    shared_model = "gemini-3.5-flash-lite"
    assert config.get_model_limits(shared_model) == config.ModelLimits(
        rpm=15, rpd=500, tpm=250_000
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        with (
            patch.object(config, "LLM_CACHE_DIR", tmp_path / "llm"),
            patch.object(config, "LLM_USAGE_FILE", tmp_path / "usage.json"),
            patch.object(config, "GEMINI_API_KEY", "test-key"),
            patch.object(config, "CREATOR_MODEL", shared_model),
            patch.object(config, "PLAYER_MODEL", shared_model),
            patch.dict(
                config.MODEL_RATE_LIMITS,
                {shared_model: config.ModelLimits(rpm=15, rpd=2, tpm=250_000)},
            ),
        ):
            llm._client = None
            llm._rpm_windows.clear()
            llm._tpm_windows.clear()
            llm._call_counts.clear()

            fake_client = MagicMock()
            fake_client.models.generate_content.return_value = SimpleNamespace(text='{"ok": true}')
            llm._client = fake_client

            schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
            llm.generate_json("creator prompt", schema, model=config.CREATOR_MODEL, sample_id="c1", use_cache=False)
            llm.generate_json("player prompt", schema, model=config.PLAYER_MODEL, sample_id="p1", use_cache=False)

            assert llm.get_daily_usage(shared_model) == 2
            with pytest.raises(llm.DailyQuotaExhaustedError):
                llm.generate_json("third prompt", schema, model=config.PLAYER_MODEL, sample_id="p2", use_cache=False)


def test_creator_truncates_article_body_to_600_words():
    long_body = " ".join(f"w{i}" for i in range(900)) + " TAIL_AFTER_600"
    articles = [
        {
            "headline": "Long sports report",
            "url": "https://example.com/sports/long",
            "published_date": "2026-12-20",
            "body": long_body,
            "topic": "sports",
        }
    ]
    seen_prompts = []

    def fake_llm(**kwargs):
        seen_prompts.append(kwargs["prompt"])
        if str(kwargs["sample_id"]).startswith("candidates-"):
            return {"candidates": []}
        return {"reviews": []}

    with patch("engine.creator.llm.generate_json", side_effect=fake_llm):
        creator.generate_candidates("2026-12-20", articles=articles)

    assert seen_prompts
    assert "TAIL_AFTER_600" not in seen_prompts[0]
    assert "w599" in seen_prompts[0]
    assert "w600" not in seen_prompts[0]
