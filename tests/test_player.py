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
    long_tail = " ".join(f"extra{i}" for i in range(700))
    return [
        {
            "headline": "Cricket thriller ends on final delivery",
            "url": "https://secret-source-url.example/sports-1",
            "published_date": "2026-12-30",
            "body": f"FULL_SPORTS_BODY_ONE about a dramatic wicket on the final ball. {long_tail} TAIL_MARKER_SPORTS",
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


def test_schema_order_and_prompt_rules():
    assert list(player.GuessDecision.model_fields.keys()) == ["word", "reasoning", "guess"]

    puzzle = _sample_puzzle()
    pub = play.to_public_puzzle(puzzle)
    articles = play.sanitize_articles_for_player(_sample_articles())
    patterns = {w.id: "_" * w.length for w in pub.words}
    prompt = player.build_attempt_prompt(
        pub,
        "sports_fan",
        articles,
        patterns,
        [w.id for w in pub.words],
        [],
    )
    assert "Start with the clue you are most confident about." in prompt
    assert "pattern: _ _ _ _ _ _ _ (7 letters)" in prompt
    # Player gets FULL article body past 600 words for its own topic
    assert "TAIL_MARKER_SPORTS" in prompt


def test_miss_limits_streak_reset_and_empty_or_wrong_length():
    puzzle = _sample_puzzle()
    articles = _sample_articles()
    answers = {w["id"]: w["answer"] for w in puzzle["words"]}
    order = [w["id"] for w in puzzle["words"]]

    # sports_fan limit = 3: 2 misses -> 1 right (resets streak) -> 2 misses -> 1 wrong-length re-asked & still invalid -> gave_up=True
    scripted = [
        {"word": order[0], "reasoning": "Unsure.", "guess": ""},           # miss 1 (empty)
        {"word": order[1], "reasoning": "Guessing.", "guess": "ZZZZZZ"},   # miss 2 (right length, wrong)
        {"word": order[2], "reasoning": "From text.", "guess": answers[order[2]]},  # right -> streak=0
        {"word": order[3], "reasoning": "Too short.", "guess": "AB"},      # wrong length -> triggers re-ask
        {"word": order[3], "reasoning": "Still short.", "guess": "CD"},    # still invalid -> miss 1
        {"word": order[4], "reasoning": "Unsure.", "guess": ""},           # miss 2 (empty)
        {"word": order[5], "reasoning": "Guessing.", "guess": "QQQQQQ"},   # miss 3 -> hits limit 3, stops!
        {"word": order[6], "reasoning": "Should not run.", "guess": answers[order[6]]},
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
        {"word": order[i], "reasoning": "Unsure.", "guess": ""} for i in range(8)
    ]):
        ent_res = play.play_persona(puzzle, "entertainment_fan", articles, verbose=False)
    assert len(ent_res["attempts"]) == 4
    assert ent_res["gave_up"] is True
    assert ent_res["words_solved"] == 0

    # current_affairs_fan limit = 6: 6 consecutive misses stop at 6; 5 misses + 3 right stops at 8 without giving up
    with patch("engine.player.llm.generate_json", side_effect=[
        {"word": order[i], "reasoning": "Guess.", "guess": "Q" * len(answers[order[i]])} for i in range(8)
    ]):
        ca_giveup = play.play_persona(puzzle, "current_affairs_fan", articles, verbose=False)
    assert len(ca_giveup["attempts"]) == 6
    assert ca_giveup["gave_up"] is True

    mixed = [{"word": order[i], "reasoning": "Unsure.", "guess": ""} for i in range(5)] + [
        {"word": order[i], "reasoning": "Know it.", "guess": answers[order[i]]} for i in range(5, 8)
    ]
    with patch("engine.player.llm.generate_json", side_effect=mixed):
        ca_ok = play.play_persona(puzzle, "current_affairs_fan", articles, verbose=False)
    assert len(ca_ok["attempts"]) == 8
    assert ca_ok["gave_up"] is False
    assert ca_ok["words_solved"] == 3


def test_wrong_length_or_contradicting_guess_reasks_once_for_same_word():
    puzzle = _sample_puzzle()
    articles = _sample_articles()
    captured = []

    # Solve 3A (ALBUM) -> 4D pattern becomes B _ _ _ _ _ (6 letters), 5D becomes M _ _ _ _ (5 letters)
    seq = [
        {"word": "3A", "reasoning": "Album fits.", "guess": "ALBUM"},
        # 4D wrong length ('NO') -> re-ask for 4D -> fixed to 'BUDGET' -> RIGHT!
        {"word": "4D", "reasoning": "Short.", "guess": "NO"},
        {"word": "4D", "reasoning": "Fixed length.", "guess": "BUDGET"},
        # 5D contradicts 'M' ('APPLE') -> re-ask for 5D -> still contradicts ('WRONG') -> miss 1!
        {"word": "5D", "reasoning": "Bad pattern.", "guess": "APPLE"},
        {"word": "5D", "reasoning": "Still bad.", "guess": "WRONG"},
        # 6D wrong length ('TOOSHORT') -> re-ask for 6D -> returns '' -> miss 2!
        {"word": "6D", "reasoning": "Wrong len.", "guess": "TOOSHORT"},
        {"word": "6D", "reasoning": "Unsure.", "guess": ""},
        # 7A wrong -> miss 3 -> sports_fan stops
        {"word": "7A", "reasoning": "Guess.", "guess": "STAGE"},
    ]

    def fake_llm(**kwargs):
        captured.append((kwargs["prompt"], kwargs["sample_id"]))
        return seq[len(captured) - 1]

    with patch("engine.player.llm.generate_json", side_effect=fake_llm):
        res = play.play_persona(puzzle, "sports_fan", articles, verbose=False)

    # Check re-ask prompt for 4D and 5D mention the exact word and conflict
    assert "4D" in captured[2][0] and "-reask" in captured[2][1]
    assert "5D" in captured[4][0] and "contradicts" in captured[4][0]
    assert res["attempts"] == [
        {"word": "3A", "guess": "ALBUM"},
        {"word": "4D", "guess": "BUDGET"},
        {"word": "5D", "guess": "WRONG"},
        {"word": "6D", "guess": ""},
        {"word": "7A", "guess": "STAGE"},
    ]
    assert res["words_solved"] == 2
    assert res["gave_up"] is True


def test_invalid_word_id_gets_one_reask_then_fallback_miss():
    puzzle = _sample_puzzle()
    articles = _sample_articles()
    order = [w["id"] for w in puzzle["words"]]
    captured = []

    responses = [
        # Step 0: invalid word -> triggers 1 re-ask -> valid word solved!
        {"word": "99Z", "reasoning": "Bad id.", "guess": "WICKET"},
        {"word": "2D", "reasoning": "Fixed id.", "guess": "WICKET"},
        # Step 1: already-tried word 2D -> triggers 1 re-ask -> still invalid -> miss on first untried (1D)!
        {"word": "2D", "reasoning": "Repeat.", "guess": "ALBUM"},
        {"word": "BAD", "reasoning": "Still bad.", "guess": "ALBUM"},
        # Step 2..3: two more misses -> sports_fan reaches limit 3 and stops
        {"word": order[2], "reasoning": "Unsure.", "guess": ""},
        {"word": order[3], "reasoning": "Unsure.", "guess": ""},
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

    def make_fake(persona):
        seq = [
            {"word": "1D", "reasoning": "Guess.", "guess": "WRONGXX"},
            {"word": "3A", "reasoning": "Album.", "guess": "ALBUM"},
            {"word": "4D", "reasoning": "Unsure.", "guess": ""},
            {"word": "5D", "reasoning": "Unsure.", "guess": ""},
            {"word": "6D", "reasoning": "Unsure.", "guess": ""},
            {"word": "7A", "reasoning": "Unsure.", "guess": ""},
            {"word": "8A", "reasoning": "Unsure.", "guess": ""},
            {"word": "2D", "reasoning": "Unsure.", "guess": ""},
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

    sp0, sp1, sp2 = captured_prompts["sports_fan"][0], captured_prompts["sports_fan"][1], captured_prompts["sports_fan"][2]
    assert "1D (down, row 1, col 1, pattern: _ _ _ _ _ _ _ (7 letters))" in sp0
    assert "3A (across, row 3, col 1, pattern: _ _ _ _ _ (5 letters))" in sp1
    assert "4D (down, row 3, col 3, pattern: B _ _ _ _ _ (6 letters))" in sp2
    assert "5D (down, row 3, col 5, pattern: M _ _ _ _ (5 letters))" in sp2
    assert "7A (across, row 6, col 5, pattern: _ _ _ _ _ (5 letters))" in sp2

    assert "FULL_SPORTS_BODY_ONE" in sp0
    assert "TAIL_MARKER_SPORTS" in sp0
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
        return {"word": wid, "reasoning": "Reason.", "guess": answers[wid] if step < 5 else ""}

    with patch("engine.player.llm.generate_json", side_effect=fake_llm):
        out = play.play_puzzle(puzzle, articles=articles, verbose=False)

    assert check_puzzle.check(out) == []
    assert out["player_model"] == config.PLAYER_MODEL
    expected_sha = hashlib.sha256((PROJECT_ROOT / "engine" / "player.py").read_bytes()).hexdigest()
    assert out["player_sha256"] == expected_sha
    assert len(out["player_sha256"]) == 64


def test_proof_no_answer_reaches_prompt_except_solved_crossings_or_article_text():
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
    seq = [
        {"word": "3A", "reasoning": "Unsure.", "guess": ""},
        {"word": "1A", "reasoning": "Try 1A.", "guess": "QZJXKV"},
        {"word": "1D", "reasoning": "Unsure.", "guess": ""},
        {"word": "2D", "reasoning": "Unsure.", "guess": ""},
        {"word": "4A", "reasoning": "Unsure.", "guess": ""},
    ]

    def fake_llm(**kwargs):
        prompts_seen.append(kwargs["prompt"])
        return seq[len(prompts_seen) - 1]

    with patch("engine.player.llm.generate_json", side_effect=fake_llm):
        play.play_persona(sentinel_puzzle, "sports_fan", clean_articles, verbose=False)

    for p in prompts_seen[:2]:
        for s in sentinels:
            assert s not in p
        assert "secret.invalid" not in p
        assert "SECRET_TITLE_" not in p
    assert "1D (down, row 1, col 1, pattern: _ _ _ _ _ _ (6 letters))" in prompts_seen[1]
    assert "2D (down, row 1, col 5, pattern: _ _ _ _ _ _ (6 letters))" in prompts_seen[1]

    p2 = prompts_seen[2]
    assert "1D (down, row 1, col 1, pattern: Q _ _ _ _ _ (6 letters))" in p2
    assert "2D (down, row 1, col 5, pattern: K _ _ _ _ _ (6 letters))" in p2
    for s in sentinels[1:]:
        assert s not in p2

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
