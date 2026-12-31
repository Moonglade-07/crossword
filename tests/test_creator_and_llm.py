"""Tests for creator candidate validation, fact-checking, and quota/503 LLM behavior."""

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
                "The striker celebrated a dramatic victory in the Madrid derby before fans cheered."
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
                "concerning annual spending and passenger fares."
            ),
            "topic": "current_affairs",
        },
    ]


def test_creator_validation_and_factcheck_models():
    articles = _sample_articles()

    fake_gen = {
        "candidates": [
            # Valid headline answer with accent folding (Mbappé -> MBAPPE)
            {"answer": "MBAPPE", "clue": "French forward who scored twice for Madrid", "article_id": "A00"},
            # Valid body-only answer
            {"answer": "STRIKER", "clue": "Attacking footballer who netted two goals", "article_id": "A00"},
            # Reject: unknown article_id
            {"answer": "VICTORY", "clue": "Sweet triumph in the Spanish capital", "article_id": "A99"},
            # Reject: too short (<3)
            {"answer": "IN", "clue": "Short preposition", "article_id": "A00"},
            # Reject: joined multi-word phrase (not a whole word in article)
            {"answer": "HOUSELORDS", "clue": "Upper legislative chamber in London", "article_id": "A02"},
            # Reject: all-caps acronym
            {"answer": "BBC", "clue": "British public broadcaster", "article_id": "A00"},
            # Reject: known Title-Case acronym
            {"answer": "UEFA", "clue": "European football governing body", "article_id": "A00"},
            # Reject: clue contains inflected form of answer ('singing' vs SINGER)
            {"answer": "SINGER", "clue": "Artist known for singing live at arenas", "article_id": "A01"},
            # Reject: clue contains answer directly (check_puzzle rule)
            {"answer": "ALBUM", "clue": "Eleven-track album dropped at midnight", "article_id": "A01"},
            # Valid entertainment word
            {"answer": "ARENA", "clue": "Large venue booked for five extra shows", "article_id": "A01"},
            # Valid current_affairs headline word (will fail fact-check as unsupported/ambiguous)
            {"answer": "BUDGET", "clue": "Secret military defense package", "article_id": "A02"},
            # Valid current_affairs headline word
            {"answer": "MERGER", "clue": "Deal combining two competing carriers", "article_id": "A02"},
            # Reject: duplicate answer
            {"answer": "MERGER", "clue": "Another clue for the same airline deal", "article_id": "A02"},
        ]
    }

    # Code-valid indices in order: 0=MBAPPE, 1=STRIKER, 2=ARENA, 3=BUDGET, 4=MERGER
    fake_factcheck = {
        "results": [
            {"index": 0, "supported": True, "unambiguous": True, "valid_single_word_or_surname": True, "reason": "Supported"},
            {"index": 1, "supported": True, "unambiguous": True, "valid_single_word_or_surname": True, "reason": "Supported"},
            {"index": 2, "supported": True, "unambiguous": True, "valid_single_word_or_surname": True, "reason": "Supported"},
            {"index": 3, "supported": False, "unambiguous": True, "valid_single_word_or_surname": True, "reason": "Not military"},
            {"index": 4, "supported": True, "unambiguous": True, "valid_single_word_or_surname": True, "reason": "Supported"},
        ]
    }

    calls = []

    def fake_llm_call(**kwargs):
        calls.append((kwargs["model"], kwargs["sample_id"]))
        if str(kwargs["sample_id"]).startswith("candidates-"):
            return fake_gen
        assert str(kwargs["sample_id"]).startswith("factcheck-")
        return fake_factcheck

    with patch("engine.creator.llm.generate_json", side_effect=fake_llm_call):
        res = creator.generate_candidates("2026-12-20", articles=articles)

    assert calls == [
        (config.CREATOR_MODEL, "candidates-2026-12-20"),
        (config.PLAYER_MODEL, "factcheck-2026-12-20"),
    ]

    answers = [c["answer"] for c in res["candidates"]]
    assert answers == ["MBAPPE", "STRIKER", "ARENA", "MERGER"]

    by_ans = {c["answer"]: c for c in res["candidates"]}
    assert by_ans["MBAPPE"]["answer_in_headline"] is True
    assert by_ans["MBAPPE"]["topic"] == "sports"
    assert by_ans["MBAPPE"]["title"] == articles[0]["headline"]
    assert by_ans["STRIKER"]["answer_in_headline"] is False
    assert by_ans["ARENA"]["answer_in_headline"] is False
    assert by_ans["MERGER"]["answer_in_headline"] is True

    stats = res["stats"]
    assert stats["code_rejected"] == 8
    assert stats["factcheck_rejected"] == 1
    assert stats["factcheck_rejection_reasons"] == {"unsupported": 1}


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

            # 1 initial call + 2 retries = 3 total attempts, all counted in persistent daily usage!
            assert fake_client.models.generate_content.call_count == 3
            assert mock_sleep.call_count == 2
            assert llm.get_daily_usage(config.CREATOR_MODEL) == 3

            # Subsequent call reloads persistent usage.json cleanly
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
