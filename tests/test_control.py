"""Tests for control solver batching, labelling, isolation, and zero answer leakage."""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from engine import config, control


def test_control_batching_and_two_shuffled_runs():
    cands = [
        {
            "answer": f"WORD{chr(65 + i)}{chr(65 + i)}",
            "clue": f"Distinct general clue number {i:02d} about everyday life",
            "topic": "sports",
            "title": f"SECRET_HEADLINE_{i}",
            "url": f"https://example.com/{i}",
        }
        for i in range(25)
    ]

    captured_calls = []

    def fake_llm(**kwargs):
        captured_calls.append(kwargs)
        prompt = kwargs["prompt"]
        lines = [ln for ln in prompt.splitlines() if re.match(r"^\d+\.\s+\(", ln)]
        assert len(lines) <= 10
        assert "SECRET_HEADLINE_" not in prompt
        assert "https://example.com" not in prompt
        assert kwargs["model"] == config.PLAYER_MODEL
        assert kwargs["temperature"] == 0.0
        return {"guesses": [{"index": i, "guess": ""} for i in range(len(lines))]}

    with patch("engine.control.llm.generate_json", side_effect=fake_llm):
        out = control.label_candidates(cands, "2026-12-20", batch_size=10)

    # 25 items in chunks of 10 -> 3 calls per run * 2 runs = 6 calls total
    assert len(captured_calls) == 6
    assert len(out) == 25

    run1_sids = [c["sample_id"] for c in captured_calls[:3]]
    run2_sids = [c["sample_id"] for c in captured_calls[3:]]
    assert len(set(run1_sids) | set(run2_sids)) == 6
    assert all("-r1-" in s for s in run1_sids)
    assert all("-r2-" in s for s in run2_sids)

    # Verify clue ordering differed between run 1 and run 2
    run1_clues = [
        ln.split("): ", 1)[1]
        for c in captured_calls[:3]
        for ln in c["prompt"].splitlines()
        if re.match(r"^\d+\.\s+\(", ln)
    ]
    run2_clues = [
        ln.split("): ", 1)[1]
        for c in captured_calls[3:]
        for ln in c["prompt"].splitlines()
        if re.match(r"^\d+\.\s+\(", ln)
    ]
    assert sorted(run1_clues) == sorted(run2_clues)
    assert run1_clues != run2_clues


def test_control_labelling_easy_medium_news_only_and_no_drops():
    cands = [
        {"answer": "BRIDGE", "clue": "Clue A for span over river"},
        {"answer": "TARIFF", "clue": "Clue B for import duty"},
        {"answer": "GUITAR", "clue": "Clue C for stringed instrument"},
        {"answer": "WICKET", "clue": "Clue D for cricket target"},
    ]
    clue_to_answer = {c["clue"]: c["answer"] for c in cands}

    def fake_llm(**kwargs):
        sid = str(kwargs["sample_id"])
        is_run1 = "-r1-" in sid
        lines = [ln for ln in kwargs["prompt"].splitlines() if re.match(r"^\d+\.\s+\(", ln)]
        guesses = []
        for i, ln in enumerate(lines):
            clue_text = ln.split("): ", 1)[1]
            ans = clue_to_answer[clue_text]
            if ans == "BRIDGE":
                guess = "BRIDGE"  # solved in both -> easy
            elif ans == "TARIFF":
                guess = "TARIFF" if is_run1 else "WRONGX"  # solved run1 only -> medium
            elif ans == "GUITAR":
                guess = "" if is_run1 else "GUITAR"  # solved run2 only -> medium
            else:
                guess = "BAD"  # never solved -> news_only
            guesses.append({"index": i, "guess": guess})
        return {"guesses": guesses}

    with patch("engine.control.llm.generate_json", side_effect=fake_llm):
        labeled = control.label_candidates(cands, "2026-12-20", batch_size=10)

    # Nothing rejected or rewritten
    assert [c["answer"] for c in labeled] == ["BRIDGE", "TARIFF", "GUITAR", "WICKET"]
    assert [c["clue"] for c in labeled] == [c["clue"] for c in cands]
    assert [c["difficulty_label"] for c in labeled] == ["easy", "medium", "medium", "news_only"]


def test_proof_no_answer_appears_in_control_prompt():
    sentinels = ["QZJXKV", "KPLOKM", "WPYMNB", "VFRTGB", "XCVBNM", "EDCRFV"]
    cands = [
        {"answer": s, "clue": f"Neutral description number {idx} without target word"}
        for idx, s in enumerate(sentinels)
    ]

    prompts_seen = []

    def fake_llm(**kwargs):
        prompts_seen.append(kwargs["prompt"])
        lines = [ln for ln in kwargs["prompt"].splitlines() if re.match(r"^\d+\.\s+\(", ln)]
        return {"guesses": [{"index": i, "guess": ""} for i in range(len(lines))]}

    with patch("engine.control.llm.generate_json", side_effect=fake_llm):
        control.label_candidates(cands, "2026-12-20", batch_size=3)

    assert len(prompts_seen) == 4
    for prompt in prompts_seen:
        for s in sentinels:
            assert s not in prompt

    # Verify control.py imports neither player nor play (no shared state with player)
    tree = ast.parse((PROJECT_ROOT / "engine" / "control.py").read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                imported.add(f"{node.module}.{alias.name}" if node.module else alias.name)
    assert not any("player" in imp or "play" in imp for imp in imported)
