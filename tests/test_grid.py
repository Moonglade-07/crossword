"""Tests for crossword grid numbering, adjacency, connectivity, quotas, and built puzzles."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import check_puzzle
from engine import config, grid


def _make_candidate(
    answer: str,
    topic: str = "sports",
    in_headline: bool = False,
    word_type: str = "common",
    difficulty_label: str = "medium",
) -> dict:
    return {
        "answer": answer,
        "clue": f"Clue describing an event from the daily {topic} report",
        "word_type": word_type,
        "difficulty_label": difficulty_label,
        "topic": topic,
        "title": f"Headline for {answer.lower() if not in_headline else answer}",
        "url": f"https://example.com/{topic}/{answer.lower()}",
        "published_date": "2026-12-20",
        "answer_in_headline": in_headline,
    }


def _synthetic_candidate_pool() -> list[dict]:
    sports = ["WICKET", "STRIKER", "DERBY", "MEDAL", "SPRINT", "TROPHY", "RALLY", "GOALIE"]
    ent = ["TRAILER", "ALBUM", "ACTOR", "SINGER", "CINEMA", "STAGE", "DRAMA", "NOVEL"]
    ca = ["BUDGET", "MERGER", "TARIFF", "SENATE", "ENERGY", "MINER", "MARKET", "TRADE"]
    labels = ["easy", "medium", "news_only", "easy", "medium", "news_only", "easy", "news_only"]
    pool = []
    for idx, w in enumerate(sports):
        pool.append(_make_candidate(w, "sports", in_headline=(idx < 3), word_type=("name" if idx == 7 else "common"), difficulty_label=labels[idx]))
    for idx, w in enumerate(ent):
        pool.append(_make_candidate(w, "entertainment", in_headline=(idx < 3), word_type=("name" if idx == 7 else "common"), difficulty_label=labels[idx]))
    for idx, w in enumerate(ca):
        pool.append(_make_candidate(w, "current_affairs", in_headline=(idx < 3), word_type=("name" if idx == 7 else "common"), difficulty_label=labels[idx]))
    return pool


def test_sample_puzzle_valid_numbering_adjacency_and_connectivity():
    sample_path = PROJECT_ROOT / "sample_puzzle.json"
    puzzle = json.loads(sample_path.read_text(encoding="utf-8"))

    assert check_puzzle.check(puzzle) == []
    assert grid.is_connected(puzzle["grid"]) is True

    runs = grid.extract_runs(puzzle["grid"])
    assert len(runs) == 8
    listed = {
        w["id"]: (w["direction"], w["row"], w["col"], w["answer"])
        for w in puzzle["words"]
    }
    assert runs == listed


def test_standard_numbering_with_shared_across_and_down_start():
    rows = [
        "TRAILER##",
        "E###I##B#",
        "N##STAGE#",
        "N###T##D#",
        "I###E##G#",
        "S#ACTOR#E",
        "####S##T#",
        "#MEDAL###",
        "#SINGER##",
    ]
    runs = grid.extract_runs(rows)
    assert runs["1A"] == ("across", 1, 1, "TRAILER")
    assert runs["1D"] == ("down", 1, 1, "TENNIS")


def test_adjacency_rejects_accidental_two_letter_runs():
    board = [["#" for _ in range(grid.GRID_SIZE)] for _ in range(grid.GRID_SIZE)]
    dir_mask = [[0 for _ in range(grid.GRID_SIZE)] for _ in range(grid.GRID_SIZE)]

    assert grid._can_place(board, dir_mask, "TRAILER", "across", 2, 1) == 0
    grid._apply_placement(board, dir_mask, "TRAILER", "across", 2, 1)

    assert grid._can_place(board, dir_mask, "BUDGET", "across", 3, 1) is None
    assert grid._can_place(board, dir_mask, "SUN", "across", 2, 8) is None
    assert grid._can_place(board, dir_mask, "RAIL", "across", 2, 2) is None
    assert grid._can_place(board, dir_mask, "RALLY", "down", 2, 2) == 1


def test_connectivity_detection():
    disconnected = [
        "TRAILER##",
        "#########",
        "#########",
        "WICKET###",
        "#########",
        "#########",
        "#########",
        "#########",
        "#########",
    ]
    assert grid.is_connected(disconnected) is False

    connected = [
        "TRAILER##",
        "#I#######",
        "#C#######",
        "#K#######",
        "#E#######",
        "#T#######",
        "#########",
        "#########",
        "#########",
    ]
    assert grid.is_connected(connected) is True


def test_build_grid_deterministic_and_passes_checker():
    pool = _synthetic_candidate_pool()
    res1 = grid.build_grid(pool, min_per_topic=2, min_headline_answers=2, max_names=3, seed=42)
    res2 = grid.build_grid(pool, min_per_topic=2, min_headline_answers=2, max_names=3, seed=42)

    assert res1["grid"] == res2["grid"]
    assert res1["words"] == res2["words"]
    assert res1["relaxations"] == []
    assert res1["crossings"] >= 7
    assert res1["name_count"] <= 3
    assert res1["difficulty_mix_achieved"] == {"easy": 3, "medium": 2, "news_only": 3}

    puzzle = {
        "puzzle_id": "build-test",
        "news_date": "2026-12-20",
        "grid": res1["grid"],
        "words": res1["words"],
        "plays": [],
    }
    errs = check_puzzle.check(puzzle)
    non_play_errs = [e for e in errs if e != "need one play per persona"]
    assert non_play_errs == []

    topic_counts = {t: sum(1 for w in res1["words"] if w["topic"] == t) for t in grid.TOPICS}
    assert all(count >= 2 for count in topic_counts.values())


def test_build_grid_never_relaxes_max_names():
    # Only 4 common words and 6 names -> cannot place 8 words with max_names=3.
    pool = [
        _make_candidate("WICKET", "sports", word_type="common"),
        _make_candidate("TRAILER", "entertainment", word_type="common"),
        _make_candidate("BUDGET", "current_affairs", word_type="common"),
        _make_candidate("MERGER", "current_affairs", word_type="common"),
        _make_candidate("ALONSO", "sports", word_type="name"),
        _make_candidate("SINATRA", "entertainment", word_type="name"),
        _make_candidate("MARPLE", "entertainment", word_type="name"),
        _make_candidate("OXFORD", "current_affairs", word_type="name"),
        _make_candidate("CHELSEA", "sports", word_type="name"),
        _make_candidate("ALTMAN", "current_affairs", word_type="name"),
    ]
    with pytest.raises(grid.GridBuildError, match="max_names=3"):
        grid.build_grid(pool, min_per_topic=2, min_headline_answers=0, max_names=3, difficulty_mix=None)


def test_difficulty_mix_relaxes_by_smallest_step_keeping_topic_and_name_limits():
    # Pool has only 1 'medium' word, so default mix (3 easy, 2 medium, 3 news_only)
    # is infeasible by 1 word and must relax by exactly 1 swap while keeping >=2 per topic & <=3 names.
    pool = [
        _make_candidate("WICKET", "sports", in_headline=True, difficulty_label="easy"),
        _make_candidate("STRIKER", "sports", in_headline=False, difficulty_label="easy"),
        _make_candidate("DERBY", "sports", in_headline=False, difficulty_label="news_only"),
        _make_candidate("MEDAL", "sports", in_headline=False, difficulty_label="news_only"),
        _make_candidate("TRAILER", "entertainment", in_headline=True, difficulty_label="easy"),
        _make_candidate("ALBUM", "entertainment", in_headline=False, difficulty_label="medium"),
        _make_candidate("ACTOR", "entertainment", in_headline=False, difficulty_label="news_only"),
        _make_candidate("SINGER", "entertainment", in_headline=False, difficulty_label="news_only"),
        _make_candidate("BUDGET", "current_affairs", in_headline=True, difficulty_label="easy"),
        _make_candidate("MERGER", "current_affairs", in_headline=False, difficulty_label="easy"),
        _make_candidate("TARIFF", "current_affairs", in_headline=False, difficulty_label="news_only"),
        _make_candidate("SENATE", "current_affairs", in_headline=False, difficulty_label="news_only"),
    ]

    res = grid.build_grid(
        pool,
        min_per_topic=2,
        min_headline_answers=2,
        max_names=3,
        difficulty_mix={"easy": 3, "medium": 2, "news_only": 3},
        relax_topic_quota=False,
        seed=42,
    )

    achieved = res["difficulty_mix_achieved"]
    swaps = sum(
        max(0, achieved[k] - {"easy": 3, "medium": 2, "news_only": 3}[k])
        for k in ("easy", "medium", "news_only")
    )
    assert swaps == 1
    assert any("Relaxed difficulty mix by 1 word(s)" in note for note in res["relaxations"])
    assert res["name_count"] <= 3
    for t in grid.TOPICS:
        assert sum(1 for w in res["words"] if w["topic"] == t) >= 2


def test_build_grid_relaxes_infeasible_quotas_when_enabled():
    pool = [
        _make_candidate("WICKET", "sports", in_headline=False),
        _make_candidate("TRAILER", "entertainment", in_headline=False),
        _make_candidate("ALBUM", "entertainment", in_headline=False),
        _make_candidate("ACTOR", "entertainment", in_headline=False),
        _make_candidate("SINGER", "entertainment", in_headline=False),
        _make_candidate("BUDGET", "current_affairs", in_headline=False),
        _make_candidate("MERGER", "current_affairs", in_headline=False),
        _make_candidate("TARIFF", "current_affairs", in_headline=False),
        _make_candidate("SENATE", "current_affairs", in_headline=False),
        _make_candidate("ENERGY", "current_affairs", in_headline=False),
        _make_candidate("MARKET", "current_affairs", in_headline=False),
    ]

    res = grid.build_grid(
        pool,
        min_per_topic=2,
        min_headline_answers=2,
        max_names=3,
        relax_topic_quota=True,
        seed=7,
    )
    assert len(res["relaxations"]) >= 2
    assert any("headline-answer quota" in note for note in res["relaxations"])
    assert any("topic quota" in note for note in res["relaxations"])
    assert res["name_count"] <= 3

    puzzle = {
        "puzzle_id": "build-relaxed",
        "news_date": "2026-12-20",
        "grid": res["grid"],
        "words": res["words"],
        "plays": [],
    }
    errs = [e for e in check_puzzle.check(puzzle) if e != "need one play per persona"]
    assert errs == []


def test_built_puzzles_pass_check_puzzle_ignoring_missing_plays():
    if not config.RUNS_BUILD_DIR.exists():
        pytest.skip("No built puzzles in runs/build yet")
    files = sorted(config.RUNS_BUILD_DIR.glob("*.json"))
    if not files:
        pytest.skip("No built puzzles in runs/build yet")

    for path in files:
        puzzle = json.loads(path.read_text(encoding="utf-8"))
        errs = check_puzzle.check(puzzle)
        non_play_errs = [e for e in errs if e != "need one play per persona"]
        assert non_play_errs == [], f"{path.name} failed validation: {non_play_errs}"
