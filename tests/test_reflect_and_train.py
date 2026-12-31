"""Tests for reflection loss, per-word table, rollback, and fake-LLM 5-round train/resume."""

from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import check_puzzle
from engine import config, policy, reflect, train


def _sample_puzzle_with_meta() -> dict:
    p = json.loads((PROJECT_ROOT / "sample_puzzle.json").read_text(encoding="utf-8"))
    # sample_puzzle.json solved counts: sports=5 (dist=0), ent=6 (dist=0), ca=5 (dist=0) -> loss=0!
    p["build_info"] = {
        "word_meta": {
            w["id"]: {
                "label": "medium",
                "word_type": "common",
                "answer_in_headline": w["id"] in {"1D", "3A", "5D"},
                "directness": 3,
            }
            for w in p["words"]
        }
    }
    return p


def test_loss_and_per_word_table_accuracy():
    p = _sample_puzzle_with_meta()
    # Check distance function across range 0..8
    assert [reflect.persona_distance(s) for s in range(9)] == [5, 4, 3, 2, 1, 0, 0, 1, 2]

    # Modify plays so loss > 0: sports=4 (dist=1), ent=7 (dist=1), ca=3 (dist=2) -> loss=4
    p["plays"][0]["words_solved"] = 4
    p["plays"][1]["words_solved"] = 7
    p["plays"][2]["words_solved"] = 3
    metrics = reflect.compute_play_metrics(p["plays"])
    assert metrics["loss"] == 4

    # Check per-word table includes attempt position, exact crossing letters shown, and wrong guesses
    p2 = _sample_puzzle_with_meta()
    table = reflect.build_word_table(p2, policy.default_v0_policy())
    by_id = {row["id"]: row for row in table}

    # In sample_puzzle.json, sports_fan solves 2D, 5D, 1D, 3A, 7A, then fails 8A, 4D, 6D.
    # When sports_fan attempts 3A (pos=4, ALBUM), 1D (TRAILER) and 5D (MEDAL) are already solved:
    # 1D[2]='A' at 3A[0], and 5D[0]='M' at 3A[4] -> pattern 'A___M' (2/5)!
    sf_3a = by_id["3A"]["per_persona"]["sports_fan"]
    assert sf_3a["attempt_position"] == 4
    assert sf_3a["crossing_letters_shown"] == "2/5 (A___M)"
    assert sf_3a["outcome"] == "solved"
    assert sf_3a["wrong_guess"] is None

    sf_4d = by_id["4D"]["per_persona"]["sports_fan"]
    assert sf_4d["attempt_position"] == 7
    assert sf_4d["outcome"] == "failed"
    assert sf_4d["wrong_guess"] == ""


def test_reflection_zero_loss_and_regression_rollback():
    p = _sample_puzzle_with_meta()
    v0 = policy.default_v0_policy()

    with tempfile.TemporaryDirectory() as tmp:
        pol_dir = Path(tmp) / "policies"
        with patch("engine.reflect.llm.generate_json") as mock_llm:
            rec = reflect.reflect_round(
                round_num=1,
                date_str="2026-12-20",
                puzzle=p,
                played_policy=v0,
                best_policy=None,
                best_loss=None,
                best_round=None,
                history=[],
                next_version="v1",
                policies_dir=pol_dir,
            )
            assert mock_llm.call_count == 0
            assert rec["policy_diff"] == {}
            assert (pol_dir / "v1.json").exists()

        # Test regression: played v1 had loss=4 > best_loss=1 (from v0) -> must roll base back to v0!
        v1 = policy.Policy(version="v1", headline_answer_count=4, parent_version="v0")
        p_bad = _sample_puzzle_with_meta()
        p_bad["plays"][0]["words_solved"] = 2
        p_bad["plays"][1]["words_solved"] = 4
        p_bad["plays"][2]["words_solved"] = 5  # loss = 3 + 1 + 0 = 4

        seen_prompts = []

        def fake_reflect(**kwargs):
            seen_prompts.append(kwargs["prompt"])
            return {
                "diagnosis": "Headline change hurt sports.",
                "changes": [
                    {
                        "field": "clue_directness",
                        "sports_directness": 4,
                        "reason": "Make sports clues slightly clearer.",
                        "predicted_effect": {
                            "sports_fan": "up",
                            "entertainment_fan": "same",
                            "current_affairs_fan": "same",
                            "summary": "Help sports_fan",
                        },
                    }
                ],
                "overall_predicted_effect": {
                    "sports_fan": "up",
                    "entertainment_fan": "same",
                    "current_affairs_fan": "same",
                    "summary": "Raise sports_fan toward 5-6",
                },
            }

        with patch("engine.reflect.llm.generate_json", side_effect=fake_reflect):
            rec2 = reflect.reflect_round(
                round_num=2,
                date_str="2026-12-21",
                puzzle=p_bad,
                played_policy=v1,
                best_policy=v0,
                best_loss=1,
                best_round=1,
                history=[],
                next_version="v2",
                policies_dir=pol_dir,
            )

        assert rec2["rolled_back_to_best"] is True
        assert rec2["base_policy_version"] == "v0"
        assert "REGRESSION ALERT" in seen_prompts[0]
        assert "Reverting base back to v0" in seen_prompts[0]
        v2_loaded = policy.load_policy(pol_dir / "v2.json")
        # Built on v0 (headline_answer_count=2), NOT v1 (4)!
        assert v2_loaded.headline_answer_count == 2
        assert v2_loaded.clue_directness["sports"] == 4


def test_full_train_loop_with_fake_llm_and_resume():
    dates = ["2026-12-20", "2026-12-21", "2026-12-22", "2026-12-23", "2026-12-28"]

    # Deterministic 8+ words per topic for fake creator so grid always builds fast cleanly.
    word_pools = {
        "sports": ["WICKET", "STRIKER", "DERBY", "MEDAL", "SPRINT", "TROPHY", "RALLY", "GOALIE", "PENALTY", "COACH"],
        "entertainment": ["TRAILER", "ALBUM", "ACTOR", "SINGER", "CINEMA", "STAGE", "DRAMA", "NOVEL", "CONCERT", "POETRY"],
        "current_affairs": ["BUDGET", "MERGER", "TARIFF", "SENATE", "ENERGY", "MINER", "MARKET", "TRADE", "SUMMIT", "REFORM"],
    }

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        data_dir = tmp_path / "data"
        data_dir.mkdir(parents=True)
        for d in dates:
            articles = []
            for topic, words in word_pools.items():
                body_words = " ".join(w.lower() for w in words) + " " + " ".join(f"filler{i}" for i in range(210))
                for idx in range(2):
                    articles.append(
                        {
                            "headline": f"Daily {topic} headline {words[idx].lower()} update",
                            "url": f"https://example.com/{d}/{topic}/{idx}",
                            "published_date": d,
                            "body": body_words,
                            "topic": topic,
                        }
                    )
            (data_dir / f"{d}.json").write_text(json.dumps(articles), encoding="utf-8")

        # Track real fake-LLM calls across creator, control, player, and reflector
        call_log: list[str] = []

        # Script persona solved counts per round so Round 3 (v2) achieves lowest loss=1,
        # Round 4 (v3) regresses to loss=4, Round 5 (v4) gets loss=2, and v5 is NOT played!
        target_solves_by_round = {
            1: {"sports_fan": 3, "entertainment_fan": 4, "current_affairs_fan": 4},  # loss = 2+1+1 = 4
            2: {"sports_fan": 4, "entertainment_fan": 5, "current_affairs_fan": 4},  # loss = 1+0+1 = 2
            3: {"sports_fan": 5, "entertainment_fan": 5, "current_affairs_fan": 4},  # loss = 0+0+1 = 1 (BEST)
            4: {"sports_fan": 3, "entertainment_fan": 4, "current_affairs_fan": 4},  # loss = 2+1+1 = 4 (REGRESSION)
            5: {"sports_fan": 5, "entertainment_fan": 4, "current_affairs_fan": 5},  # loss = 0+1+0 = 1? make 4 -> loss=2 so R3 is uniquely best!
        }
        target_solves_by_round[5] = {"sports_fan": 4, "entertainment_fan": 5, "current_affairs_fan": 4}  # loss = 2

        puzzle_answers_cache: dict[str, dict[str, str]] = {}

        def fake_llm(**kwargs):
            sid = str(kwargs["sample_id"])
            call_log.append(sid)

            if sid.startswith("candidates-"):
                topic = [t for t in word_pools if f"-{t}" in sid][0]
                words = word_pools[topic]
                aid = "A00" if topic == "sports" else ("A02" if topic == "entertainment" else "A04")
                return {
                    "candidates": [
                        {
                            "answer": w,
                            "clue": f"General news clue number {i} for {topic} event",
                            "article_id": aid,
                            "word_type": "common",
                        }
                        for i, w in enumerate(words)
                    ]
                }

            if sid.startswith("editor-"):
                lines = [ln for ln in kwargs["prompt"].splitlines() if re.match(r"^\d+\.\s+article_id=", ln)]
                return {
                    "reviews": [
                        {
                            "index": i,
                            "true_to_article": True,
                            "single_clear_answer": True,
                            "reads_naturally": True,
                            "word_type": "common",
                            "widely_known_name": True,
                            "fairness": 5,
                            "enjoyment": 5,
                            "reason": "Solid clue",
                        }
                        for i in range(len(lines))
                    ]
                }

            if sid.startswith("control-"):
                lines = [ln for ln in kwargs["prompt"].splitlines() if re.match(r"^\d+\.\s+\(", ln)]
                is_run1 = "-r1-" in sid
                guesses = []
                for i, ln in enumerate(lines):
                    # Deterministically make ~1/3 easy, ~1/3 medium, ~1/3 news_only
                    clue_txt = ln.split("): ", 1)[1]
                    num = int(re.search(r"number (\d+)", clue_txt).group(1))
                    if num < 4:
                        # easy (solve both runs) -> find matching word in pool
                        topic = next(t for t in word_pools if f"for {t} " in clue_txt)
                        guess = word_pools[topic][num]
                    elif num < 7:
                        topic = next(t for t in word_pools if f"for {t} " in clue_txt)
                        guess = word_pools[topic][num] if is_run1 else ""
                    else:
                        guess = ""
                    guesses.append({"index": i, "guess": guess})
                return {"guesses": guesses}

            if sid.startswith("play-"):
                # Parse round & date from play-train-r{round}-{date}-{persona}-s{step}
                m = re.match(r"play-(train-r(\d+)-[\d-]+)-(sports_fan|entertainment_fan|current_affairs_fan)-s(\d+)", sid)
                assert m is not None
                pid, r_num, persona, step_idx = m.group(1), int(m.group(2)), m.group(3), int(m.group(4))
                # Read built puzzle on disk to return exact right/wrong guesses matching target_solves_by_round
                date_str = dates[r_num - 1]
                built_p = json.loads((tmp_path / "train" / f"round_{r_num}_{date_str}_built.json").read_text(encoding="utf-8"))
                ans_map = {w["id"]: w["answer"] for w in built_p["words"]}
                untried = []
                for ln in kwargs["prompt"].splitlines():
                    wm = re.match(r"^- ([0-9]+[AD]) \(", ln)
                    if wm:
                        untried.append(wm.group(1))
                chosen = untried[0]
                want_solved = target_solves_by_round[r_num][persona]
                if step_idx < want_solved:
                    return {"word": chosen, "reasoning": "Matches text.", "guess": ans_map[chosen]}
                return {"word": chosen, "reasoning": "Unsure.", "guess": ""}

            if sid.startswith("reflect-"):
                m = re.match(r"reflect-r(\d+)-", sid)
                r_num = int(m.group(1))
                return {
                    "diagnosis": f"Round {r_num} reflection diagnosis.",
                    "changes": [
                        {
                            "field": "clue_directness",
                            "sports_directness": min(5, 3 + (r_num % 2)),
                            "current_affairs_directness": 4 if r_num >= 2 else 3,
                            "reason": f"Adjust directness after round {r_num}.",
                            "predicted_effect": {
                                "sports_fan": "up",
                                "entertainment_fan": "same",
                                "current_affairs_fan": "up",
                                "summary": "Raise hard topics slightly",
                            },
                        }
                    ],
                    "overall_predicted_effect": {
                        "sports_fan": "up",
                        "entertainment_fan": "same",
                        "current_affairs_fan": "up",
                        "summary": "Improve sports and current affairs",
                    },
                }

            raise AssertionError(f"Unexpected sample_id: {sid}")

        train_dir = tmp_path / "train"
        policies_dir = tmp_path / "policies"
        policy_file = tmp_path / "policy.json"
        log_json = tmp_path / "improvement_log.json"
        log_md = tmp_path / "improvement_log.md"

        with (
            patch.object(config, "DATA_DIR", data_dir),
            patch("engine.creator.llm.generate_json", side_effect=fake_llm),
            patch("engine.control.llm.generate_json", side_effect=fake_llm),
            patch("engine.player.llm.generate_json", side_effect=fake_llm),
            patch("engine.reflect.llm.generate_json", side_effect=fake_llm),
        ):
            log_data = train.run_training(
                dates=dates,
                train_dir=train_dir,
                policies_dir=policies_dir,
                policy_file=policy_file,
                log_json_path=log_json,
                log_md_path=log_md,
                verbose=False,
            )

        # Verify v0..v5 policies saved, final policy is lowest-loss PLAYED one (v2 from Round 3, NOT v5!)
        for i in range(6):
            assert (policies_dir / f"v{i}.json").exists()
        assert log_data["final_policy_version"] == "v2"
        assert log_data["final_policy_loss"] == 1
        assert log_data["final_policy_round"] == 3
        assert policy.load_policy(policy_file).version == "v2"

        # Verify Round 4 (played v3, loss=4 > best_loss=1) rolled base back to v2!
        assert log_data["rounds"][3]["rolled_back_to_best"] is True
        assert log_data["rounds"][3]["base_policy_version"] == "v2"

        # Verify logs written with every required field
        md_text = log_md.read_text(encoding="utf-8")
        assert "Final policy is v2" in md_text
        assert "v5 was produced by reflecting after Round 5 and was not played" in md_text
        for r in log_data["rounds"]:
            assert set(r["words_solved"].keys()) == {"sports_fan", "entertainment_fan", "current_affairs_fan"}
            assert "loss" in r and "difficulty_labels" in r and "relaxations" in r and "policy_diff" in r
        assert log_data["rounds"][0]["previous_prediction_came_true"] is None
        assert log_data["rounds"][1]["previous_prediction_came_true"]["status"] in {"true", "partial", "false"}

        # Check every played file passes check_puzzle.py
        for r_num, d in enumerate(dates, start=1):
            played_p = json.loads((train_dir / f"round_{r_num}_{d}_played.json").read_text(encoding="utf-8"))
            assert check_puzzle.check(played_p) == []

        # Test resume from mid-run checkpoint: delete Round 4 & 5 outputs and Round 3 reflection,
        # re-run train, and verify Round 1, 2, and Round 3 build/play make ZERO new LLM calls!
        (train_dir / f"round_3_{dates[2]}_reflection.json").unlink()
        for r_num in (4, 5):
            for stage in ("built", "played", "reflection"):
                (train_dir / f"round_{r_num}_{dates[r_num - 1]}_{stage}.json").unlink()

        call_log.clear()
        with (
            patch.object(config, "DATA_DIR", data_dir),
            patch("engine.creator.llm.generate_json", side_effect=fake_llm),
            patch("engine.control.llm.generate_json", side_effect=fake_llm),
            patch("engine.player.llm.generate_json", side_effect=fake_llm),
            patch("engine.reflect.llm.generate_json", side_effect=fake_llm),
        ):
            resumed = train.run_training(
                dates=dates,
                train_dir=train_dir,
                policies_dir=policies_dir,
                policy_file=policy_file,
                log_json_path=log_json,
                log_md_path=log_md,
                verbose=False,
            )

        assert resumed["final_policy_version"] == "v2"
        # None of Round 1, Round 2, or Round 3 build/play dates should appear in resumed call_log!
        assert not any("2026-12-20" in s for s in call_log)
        assert not any("2026-12-21" in s for s in call_log)
        assert not any("candidates-2026-12-22" in s or "play-train-r3-2026-12-22" in s for s in call_log)
        assert any(s.startswith("reflect-r3-2026-12-22") for s in call_log)
