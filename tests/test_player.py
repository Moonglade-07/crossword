"""Tests for frozen player agent, miss-limit logic, pattern filling, output format, and leak safety."""

from __future__ import annotations

import ast
import hashlib
import json
import sys
from dataclasses import fields
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import check_puzzle
from engine import config, play, player


def _sample_puzzle() -> dict:
    return json.loads((PROJECT_ROOT / "sample_puzzle.json").read_text(encoding="utf-8"))


def _sample_articles() -> list[dict[str, str]]:
    return [
        {
            "headline": "Cricket thriller ends on final delivery",
            "url": "https://secret-source-url.example/sports-1",
            "published_date": "2026-12-30",
            "body": "FULL_SPORTS_BODY_ONE about a dramatic wicket on the final ball.",
            "topic": "sports",
        },
        {
            "headline": "Unused athletics championship recap",
            "url": "https://secret-source-url.example/sports-unused",
            "published_date": "2026-12-30",
            "body": "FULL_SPORTS_BODY_UNUSED from another sports article not in the puzzle.",
            "topic": "sports",
        },
        {
            "headline": "Space drama trailer sets streaming record",
            "url": "https://secret-source-url.example/ent-1",
            "published_date": "2026-12-30",
            "body": "FULL_ENTERTAINMENT_BODY_ONE about the space drama preview.",
            "topic": "entertainment",
        },
        {
            "headline": "Unused festival music line-up announced",
            "url": "https://secret-source-url.example/ent-unused",
            "published_date": "2026-12-30",
            "body": "FULL_ENTERTAINMENT_BODY_UNUSED from an unused entertainment article.",
            "topic": "entertainment",
        },
        {
            "headline": "City budget boosts public school funding",
            "url": "https://secret-source-url.example/ca-1",
            "published_date": "2026-12-30",
            "body": "FULL_CA_BODY_ONE about city council budget allocations.",
            "topic": "current_affairs",
        },
        {
            "headline": "Unused central bank policy update",
            "url": "https://secret-source-url.example/ca-unused",
            "published_date": "2026-12-30",
            "body": "FULL_CA_BODY_UNUSED from an unused current affairs article.",
            "topic": "current_affairs",
        },
    ]


def test_miss_limits_streak_reset_and_empty_or_wrong_length():
    puzzle = _sample_puzzle()
    articles = _sample_articles()
    answers = {w["id"]: w["answer"] for w in puzzle["words"]}
    order = [w["id"] for w in puzzle["words"]]

    # sports_fan limit = 3: 2 misses -> 1 right (resets streak) -> 2 misses -> 1 wrong-length miss -> gave_up=True
    scripted = [
        {"word": order[0], "guess": ""},           # miss 1 (empty)
        {"word": order[1], "guess": "WRONG"},      # miss 2
        {"word": order[2], "guess": answers[order[2]]},  # right -> streak resets to 0
        {"word": order[3], "guess": "AB"},         # miss 1 (wrong length)
        {"word": order[4], "guess": ""},           # miss 2 (empty)
        {"word": order[5], "guess": "ZZZZZZ"},     # miss 3 -> hits limit 3, stops!
        {"word": order[6], "guess": answers[order[6]]},  # must NOT be reached
    ]
    idx = 0

    def fake_llm(**kwargs):
        nonlocal idx
        resp = scripted[idx]
        idx += 1
        return resp

    with patch("engine.player.llm.generate_json", side_effect=fake_llm):
        res = play.play_persona(puzzle, "sports_fan", articles, verbose=False)

    assert len(res["attempts"]) == 6
    assert res["gave_up"] is True
    assert res["words_solved"] == 1

    # entertainment_fan limit = 4: 4 consecutive empty guesses stop at 4
    with patch("engine.player.llm.generate_json", side_effect=[
        {"word": order[i], "guess": ""} for i in range(8)
    ]):
        ent_res = play.play_persona(puzzle, "entertainment_fan", articles, verbose=False)
    assert len(ent_res["attempts"]) == 4
    assert ent_res["gave_up"] is True
    assert ent_res["words_solved"] == 0

    # current_affairs_fan limit = 6: 6 consecutive misses stop at 6; 5 misses + 3 right stops at 8 without giving up
    with patch("engine.player.llm.generate_json", side_effect=[
        {"word": order[i], "guess": "NOPE"} for i in range(8)
    ]):
        ca_giveup = play.play_persona(puzzle, "current_affairs_fan", articles, verbose=False)
    assert len(ca_giveup["attempts"]) == 6
    assert ca_giveup["gave_up"] is True

    mixed = [{"word": order[i], "guess": ""} for i in range(5)] + [
        {"word": order[i], "guess": answers[order[i]]} for i in range(5, 8)
    ]
    with patch("engine.player.llm.generate_json", side_effect=mixed):
        ca_ok = play.play_persona(puzzle, "current_affairs_fan", articles, verbose=False)
    assert len(ca_ok["attempts"]) == 8
    assert ca_ok["gave_up"] is False
    assert ca_ok["words_solved"] == 3


def test_invalid_word_id_gets_one_reask_then_fallback_miss():
    puzzle = _sample_puzzle()
    articles = _sample_articles()
    order = [w["id"] for w in puzzle["words"]]
    captured = []

    responses = [
        # Step 0: invalid word -> triggers 1 re-ask -> valid word solved!
        {"word": "99Z", "guess": "WICKET"},
        {"word": "2D", "guess": "WICKET"},
        # Step 1: already-tried word 2D -> triggers 1 re-ask -> still invalid -> miss on first untried (order[0]=1D)!
        {"word": "2D", "guess": "ALBUM"},
        {"word": "BAD", "guess": "ALBUM"},
        # Step 2..3: two more misses -> sports_fan reaches limit 3 and stops
        {"word": order[2], "guess": ""},
        {"word": order[3], "guess": ""},
    ]

    def fake_llm(**kwargs):
        captured.append(kwargs["prompt"])
        return responses[len(captured) - 1]

    with patch("engine.player.llm.generate_json", side_effect=fake_llm):
        res = play.play_persona(puzzle, "sports_fan", articles, verbose=False)

    assert "99Z" in captured[1]
    assert "2D" in captured[3]
    assert res["attempts"] == [
        {"word": "2D", "guess": "WICKET"},
        {"word": "1D", "guess": ""},
        {"word": order[2], "guess": ""},
        {"word": order[3], "guess": ""},
    ]
    assert res["gave_up"] is True
    assert res["words_solved"] == 1


def test_pattern_filling_and_topic_article_visibility():
    puzzle = _sample_puzzle()
    articles = _sample_articles()
    captured_prompts: dict[str, list[str]] = {p: [] for p in play.PERSONA_ORDER}

    # First miss 1D (no crossing revealed), then solve 3A (ALBUM -> reveals 1D[2]='A', 4D[0]='U', 5D[0]='M'), then quit
    def make_fake(persona):
        seq = [
            {"word": "1D", "guess": "WRONGXX"},
            {"word": "3A", "guess": "ALBUM"},
            {"word": "4D", "guess": ""},
            {"word": "5D", "guess": ""},
            {"word": "6D", "guess": ""},
            {"word": "7A", "guess": ""},
            {"word": "8A", "guess": ""},
            {"word": "2D", "guess": ""},
        ]
        i = 0

        def _fn(**kwargs):
            nonlocal i
            captured_prompts[persona].append(kwargs["prompt"])
            out = seq[i]
            i += 1
            return out

        return _fn

    for persona in play.PERSONA_ORDER:
        with patch("engine.player.llm.generate_json", side_effect=make_fake(persona)):
            play.play_persona(puzzle, persona, articles, verbose=False)

    # Check pattern filling on sports_fan prompts
    sp0, sp1, sp2 = captured_prompts["sports_fan"][0], captured_prompts["sports_fan"][1], captured_prompts["sports_fan"][2]
    assert "1D (down, row 1, col 1, length 7, pattern _______)" in sp0
    assert "3A (across, row 3, col 1, length 5, pattern _____)" in sp1
    # After 3A=ALBUM is solved, 4D (row 3, col 3) starts with 'B' and 5D (row 3, col 5) starts with 'M'
    assert "4D (down, row 3, col 3, length 6, pattern B_____)" in sp2
    assert "5D (down, row 3, col 5, length 5, pattern M____)" in sp2
    # Uncrossed 7A stays all underscores
    assert "7A (across, row 6, col 5, length 5, pattern _____)" in sp2

    # Check topic-scoped visibility & unused articles included & no URLs leaked
    assert "FULL_SPORTS_BODY_ONE" in sp0
    assert "FULL_SPORTS_BODY_UNUSED" in sp0
    assert "FULL_ENTERTAINMENT_BODY_ONE" not in sp0
    assert "FULL_CA_BODY_ONE" not in sp0
    assert "Space drama trailer sets streaming record" in sp0
    assert "Unused festival music line-up announced" in sp0
    assert "secret-source-url.example" not in sp0

    ep0 = captured_prompts["entertainment_fan"][0]
    assert "FULL_ENTERTAINMENT_BODY_ONE" in ep0
    assert "FULL_ENTERTAINMENT_BODY_UNUSED" in ep0
    assert "FULL_SPORTS_BODY_ONE" not in ep0
    assert "FULL_CA_BODY_ONE" not in ep0

    cp0 = captured_prompts["current_affairs_fan"][0]
    assert "FULL_CA_BODY_ONE" in cp0
    assert "FULL_CA_BODY_UNUSED" in cp0
    assert "FULL_SPORTS_BODY_ONE" not in cp0
    assert "FULL_ENTERTAINMENT_BODY_ONE" not in cp0


def test_output_format_matches_sample_and_passes_check_puzzle():
    puzzle = _sample_puzzle()
    articles = _sample_articles()
    answers = {w["id"]: w["answer"] for w in puzzle["words"]}
    order = [w["id"] for w in puzzle["words"]]

    def fake_llm(**kwargs):
        sid = str(kwargs["sample_id"])
        step = int(sid.rsplit("-s", 1)[1])
        wid = order[step]
        return {"word": wid, "guess": answers[wid] if step < 5 else ""}

    with patch("engine.player.llm.generate_json", side_effect=fake_llm):
        out = play.play_puzzle(puzzle, articles=articles, verbose=False)

    assert check_puzzle.check(out) == []
    assert out["player_model"] == config.PLAYER_MODEL
    expected_sha = hashlib.sha256((PROJECT_ROOT / "engine" / "player.py").read_bytes()).hexdigest()
    assert out["player_sha256"] == expected_sha
    assert len(out["player_sha256"]) == 64


def test_proof_no_answer_reaches_prompt_except_solved_crossings_or_article_text():
    # Sentinel puzzle where answers NEVER appear in clues or article text.
    # 1A (row 1, col 1..6) = QZJXKV crosses 1D (row 1..6, col 1) = QAZWSX at (1,1)='Q'
    # and crosses 2D (row 1..6, col 5) = KPLOKM at (1,5)='K'.
    sentinels = ["QZJXKV", "QAZWSX", "KPLOKM", "WPYMNB", "VFRTGB", "XCVBNM", "EDCRFV", "TGBYHN"]
    sentinel_puzzle = {
        "puzzle_id": "leak-proof-1",
        "news_date": "2026-12-30",
        "grid": [
            "QZJXKV###",
            "A###P####",
            "Z###L####",
            "W###O####",
            "S###K####",
            "X###M####",
            "#########",
            "#########",
            "#########",
        ],
        "words": [
            {"id": "1A", "direction": "across", "row": 1, "col": 1, "answer": "QZJXKV", "clue": "Clue alpha", "topic": "sports", "source": {"title": "SECRET_TITLE_QZJXKV", "url": "https://secret.invalid/QZJXKV", "published_date": "2026-12-30"}},
            {"id": "1D", "direction": "down", "row": 1, "col": 1, "answer": "QAZWSX", "clue": "Clue beta", "topic": "sports", "source": {"title": "SECRET_TITLE_QAZWSX", "url": "https://secret.invalid/QAZWSX", "published_date": "2026-12-30"}},
            {"id": "2D", "direction": "down", "row": 1, "col": 5, "answer": "KPLOKM", "clue": "Clue gamma", "topic": "entertainment", "source": {"title": "SECRET_TITLE_KPLOKM", "url": "https://secret.invalid/KPLOKM", "published_date": "2026-12-30"}},
            {"id": "3A", "direction": "across", "row": 7, "col": 1, "answer": "WPYMNB", "clue": "Clue delta", "topic": "entertainment", "source": {"title": "SECRET_TITLE_WPYMNB", "url": "https://secret.invalid/WPYMNB", "published_date": "2026-12-30"}},
            {"id": "4A", "direction": "across", "row": 8, "col": 1, "answer": "VFRTGB", "clue": "Clue epsilon", "topic": "current_affairs", "source": {"title": "SECRET_TITLE_VFRTGB", "url": "https://secret.invalid/VFRTGB", "published_date": "2026-12-30"}},
            {"id": "5A", "direction": "across", "row": 9, "col": 1, "answer": "XCVBNM", "clue": "Clue zeta", "topic": "current_affairs", "source": {"title": "SECRET_TITLE_XCVBNM", "url": "https://secret.invalid/XCVBNM", "published_date": "2026-12-30"}},
            {"id": "6D", "direction": "down", "row": 3, "col": 9, "answer": "EDCRFV", "clue": "Clue eta", "topic": "sports", "source": {"title": "SECRET_TITLE_EDCRFV", "url": "https://secret.invalid/EDCRFV", "published_date": "2026-12-30"}},
            {"id": "7D", "direction": "down", "row": 4, "col": 7, "answer": "TGBYHN", "clue": "Clue theta", "topic": "entertainment", "source": {"title": "SECRET_TITLE_TGBYHN", "url": "https://secret.invalid/TGBYHN", "published_date": "2026-12-30"}},
        ],
    }
    clean_articles = _sample_articles()

    prompts_seen: list[str] = []
    # Miss 3A first (check 0 leakage), then solve 1A (reveals ONLY Q on 1D and K on 2D), then miss 1D
    seq = [
        {"word": "3A", "guess": ""},
        {"word": "1A", "guess": "QZJXKV"},
        {"word": "1D", "guess": ""},
        {"word": "2D", "guess": ""},
        {"word": "4A", "guess": ""},
    ]

    def fake_llm(**kwargs):
        prompts_seen.append(kwargs["prompt"])
        return seq[len(prompts_seen) - 1]

    with patch("engine.player.llm.generate_json", side_effect=fake_llm):
        play.play_persona(sentinel_puzzle, "sports_fan", clean_articles, verbose=False)

    # Prompt 0 & 1 (before 1A is solved): ZERO sentinel strings, ZERO secret titles/URLs, ZERO crossing letters
    for p in prompts_seen[:2]:
        for s in sentinels:
            assert s not in p
        assert "secret.invalid" not in p
        assert "SECRET_TITLE_" not in p
    assert "1D (down, row 1, col 1, length 6, pattern ______)" in prompts_seen[1]
    assert "2D (down, row 1, col 5, length 6, pattern ______)" in prompts_seen[1]

    # Prompt 2 (after 1A=QZJXKV solved): ONLY the solved crossing letters appear in 1D (Q_____) and 2D (K_____).
    # Uncrossed letters of QZJXKV and all other unsolved answers still NEVER appear in any prompt!
    p2 = prompts_seen[2]
    assert "1D (down, row 1, col 1, length 6, pattern Q_____)" in p2
    assert "2D (down, row 1, col 5, length 6, pattern K_____)" in p2
    # Check full sentinel answers never leak (except 1A in PREVIOUS ATTEMPTS because the player itself guessed it!)
    for s in sentinels[1:]:
        assert s not in p2

    # Structural interface & static AST proof on engine/player.py
    assert {f.name for f in fields(player.PublicWord)} == {
        "id",
        "direction",
        "row",
        "col",
        "length",
        "clue",
    }
    assert {f.name for f in fields(player.PublicPuzzle)} == {
        "puzzle_id",
        "news_date",
        "words",
    }
    tree = ast.parse((PROJECT_ROOT / "engine" / "player.py").read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                imported.add(f"{node.module}.{alias.name}" if node.module else alias.name)
    for forbidden in ("creator", "grid", "check_puzzle"):
        assert not any(forbidden in imp for imp in imported)
