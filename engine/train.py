"""Self-improving 5-round training orchestrator with stage-level checkpointing and logging."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import check_puzzle
from engine import config, creator, grid, llm, news, play, policy as policy_mod, reflect

TRAIN_DIR = config.RUNS_DIR / "train"
IMPROVEMENT_LOG_JSON = config.PROJECT_ROOT / "improvement_log.json"
IMPROVEMENT_LOG_MD = config.PROJECT_ROOT / "improvement_log.md"


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def estimate_remaining_calls(
    dates: list[str],
    train_dir: Path,
) -> dict[str, dict[str, int]]:
    """Estimate remaining LLM calls per model for unfinished stages."""
    creator_calls = 0
    player_calls = 0

    for idx, date_str in enumerate(dates, start=1):
        built_path = train_dir / f"round_{idx}_{date_str}_built.json"
        played_path = train_dir / f"round_{idx}_{date_str}_played.json"
        refl_path = train_dir / f"round_{idx}_{date_str}_reflection.json"

        if not built_path.exists():
            # 3 per-topic generation calls -> CREATOR_MODEL; 1 editor + ~10 control -> PLAYER_MODEL
            creator_calls += 3
            player_calls += 11
        if not played_path.exists():
            # Up to 3 personas * 8 words (~20 calls typical, 24 upper estimate)
            player_calls += 21
        if not refl_path.exists():
            creator_calls += 1

    est_by_model: dict[str, int] = {}
    est_by_model[config.CREATOR_MODEL] = est_by_model.get(config.CREATOR_MODEL, 0) + creator_calls
    est_by_model[config.PLAYER_MODEL] = est_by_model.get(config.PLAYER_MODEL, 0) + player_calls

    report: dict[str, dict[str, int]] = {}
    for model, est in est_by_model.items():
        limits = config.get_model_limits(model)
        used = int(llm.get_daily_usage(model))
        report[model] = {
            "estimated_calls": est,
            "used_today": used,
            "rpd_limit": limits.rpd,
            "remaining_today": max(0, limits.rpd - used),
        }
    return report


def _render_improvement_markdown(log_data: dict[str, Any]) -> str:
    lines = [
        "# Crossword Self-Improvement Log",
        "",
        f"**Selected Final Policy**: `{log_data['final_policy_version']}` "
        f"(lowest played loss = `{log_data['final_policy_loss']}` in Round {log_data['final_policy_round']} "
        f"on `{log_data['final_policy_date']}`).",
        "",
        f"> {log_data['final_policy_note']}",
        "",
        "## Round-by-Round Summary",
        "",
        "| Round | Date | Policy | Sports | Ent | CA | Loss | Candidate Labels | Achieved Mix | Relaxations |",
        "|---:|---|---|---|---|---|---:|---|---|---|",
    ]
    for r in log_data["rounds"]:
        pp = r["words_solved"]
        lbls = r["difficulty_labels"]
        mix = r["achieved_mix"]
        rel = "; ".join(r["relaxations"]) if r["relaxations"] else "none"
        lines.append(
            f"| {r['round']} | {r['date']} | {r['policy_version']} | "
            f"{pp['sports_fan']}/8{'*' if r['gave_up']['sports_fan'] else ''} | "
            f"{pp['entertainment_fan']}/8{'*' if r['gave_up']['entertainment_fan'] else ''} | "
            f"{pp['current_affairs_fan']}/8{'*' if r['gave_up']['current_affairs_fan'] else ''} | "
            f"{r['loss']} | "
            f"E:{lbls.get('easy', 0)} M:{lbls.get('medium', 0)} N:{lbls.get('news_only', 0)} | "
            f"E:{mix.get('easy', 0)} M:{mix.get('medium', 0)} N:{mix.get('news_only', 0)} | "
            f"{rel} |"
        )

    lines.extend(["", "*`*` indicates persona hit consecutive-miss limit (`gave_up=true`).*", ""])

    for r in log_data["rounds"]:
        lines.append(f"## Round {r['round']} — {r['date']} (`{r['policy_version']}`)")
        lines.append("")
        pp = r["words_solved"]
        lines.append(
            f"- **Words solved**: sports_fan={pp['sports_fan']}/8, "
            f"entertainment_fan={pp['entertainment_fan']}/8, "
            f"current_affairs_fan={pp['current_affairs_fan']}/8 | **Loss**: `{r['loss']}`"
        )
        lines.append(f"- **Candidate difficulty labels**: `{json.dumps(r['difficulty_labels'])}`")
        lines.append(f"- **Puzzle achieved mix**: `{json.dumps(r['achieved_mix'])}`")
        lines.append(
            f"- **Relaxations**: {'; '.join(r['relaxations']) if r['relaxations'] else 'None'}"
        )
        if r["previous_prediction_came_true"] is None:
            lines.append("- **Previous prediction**: N/A (initial round)")
        else:
            lines.append(
                f"- **Previous prediction**: {r['previous_prediction_came_true']['summary']}"
            )
        lines.append(f"- **Diagnosis**: {r['diagnosis']}")
        if r["rolled_back_to_best"]:
            lines.append(
                f"- **Rollback**: Loss increased above best; applied next changes to `{r['base_policy_version']}`"
            )
        lines.append(
            f"- **Exact policy diff (`{r['base_policy_version']}` -> `{r['next_policy_version']}`)**: "
            f"`{json.dumps(r['policy_diff']) if r['policy_diff'] else '{}'}`"
        )
        if r["reasons"]:
            lines.append("- **Reasons**:")
            for rsn in r["reasons"]:
                lines.append(f"  - {rsn}")
        else:
            lines.append("- **Reasons**: No policy changes applied.")
        pred = r["predicted_effect"]
        lines.append(
            f"- **Predicted effect on next round**: sports={pred['sports_fan']}, "
            f"entertainment={pred['entertainment_fan']}, "
            f"current_affairs={pred['current_affairs_fan']} ({pred.get('summary', '')})"
        )
        lines.append("")

    return "\n".join(lines)


def _build_round_puzzle(
    *,
    round_num: int,
    date_str: str,
    pol: policy_mod.Policy,
    articles: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    combined_candidates: list[dict[str, Any]] = []
    seen_answers: set[str] = set()
    grid_result: dict[str, Any] | None = None
    last_stats: dict[str, Any] = {}

    for batch_idx in range(3):
        gen_result = creator.generate_candidates(
            date_str,
            articles=articles,
            batch_index=batch_idx,
            exclude_answers=seen_answers,
            policy=pol,
        )
        last_stats = gen_result["stats"]
        for cand in gen_result["candidates"]:
            if cand["answer"] not in seen_answers:
                seen_answers.add(cand["answer"])
                combined_candidates.append(cand)

        try:
            grid_result = grid.build_grid(
                combined_candidates,
                min_per_topic=2,
                min_headline_answers=pol.headline_answer_count,
                max_names=3,
                topic_quota=pol.topic_quota,
                difficulty_mix=pol.difficulty_mix,
                preferred_length_range=pol.preferred_length_range,
                relax_topic_quota=False,
            )
            break
        except grid.GridBuildError as exc:
            if batch_idx == 2:
                raise
            print(
                f"[Round {round_num}] Grid build attempt {batch_idx + 1} failed ({exc}); "
                "generating additional candidates...",
                flush=True,
            )

    assert grid_result is not None
    cand_by_answer = {c["answer"]: c for c in combined_candidates}
    word_meta = {
        w["id"]: {
            "label": cand_by_answer[w["answer"]].get("difficulty_label", "medium"),
            "word_type": cand_by_answer[w["answer"]].get("word_type", "common"),
            "answer_in_headline": bool(cand_by_answer[w["answer"]].get("answer_in_headline", False)),
            "directness": int(cand_by_answer[w["answer"]].get("directness", pol.clue_directness.get(w["topic"], 3))),
        }
        for w in grid_result["words"]
    }

    diff_counts = {
        lbl: sum(1 for c in combined_candidates if c.get("difficulty_label") == lbl)
        for lbl in policy_mod.DIFFICULTY_LABELS
    }

    puzzle = {
        "puzzle_id": f"train-r{round_num}-{date_str}",
        "news_date": date_str,
        "grid": grid_result["grid"],
        "words": grid_result["words"],
        "plays": [],
        "build_info": {
            "policy_version": pol.version,
            "crossings": grid_result["crossings"],
            "name_count": grid_result["name_count"],
            "common_count": grid_result["common_count"],
            "topic_quota_target": grid_result["topic_quota_target"],
            "topic_quota_achieved": grid_result["topic_quota_achieved"],
            "difficulty_mix_target": grid_result["difficulty_mix_target"],
            "difficulty_mix_achieved": grid_result["difficulty_mix_achieved"],
            "candidate_difficulty_labels": diff_counts,
            "relaxations": grid_result["relaxations"],
            "word_meta": word_meta,
            "stats": last_stats,
        },
    }
    return puzzle, grid_result


def run_training(
    *,
    dates: list[str] | None = None,
    train_dir: Path = TRAIN_DIR,
    policies_dir: Path = policy_mod.POLICIES_DIR,
    policy_file: Path = policy_mod.POLICY_FILE,
    log_json_path: Path = IMPROVEMENT_LOG_JSON,
    log_md_path: Path = IMPROVEMENT_LOG_MD,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run the 5-round self-improvement training loop with per-stage resume."""
    train_dates = list(dates or config.TRAIN_DATES)
    train_dir.mkdir(parents=True, exist_ok=True)
    policies_dir.mkdir(parents=True, exist_ok=True)
    state_path = train_dir / "state.json"

    call_est = estimate_remaining_calls(train_dates, train_dir)
    if verbose:
        print("=== Call Estimate & Remaining Daily Quota ===", flush=True)
        for model, info in call_est.items():
            print(
                f"  {model}: estimated_calls~{info['estimated_calls']}, "
                f"used_today={info['used_today']}/{info['rpd_limit']}, "
                f"remaining_today={info['remaining_today']}",
                flush=True,
            )

    v0 = policy_mod.ensure_v0(policy_path=policy_file, policies_dir=policies_dir)
    policy_mod.save_policy(v0, policy_file)

    best_policy: policy_mod.Policy | None = None
    best_loss: int | None = None
    best_round: int | None = None
    reflection_history: list[dict[str, Any]] = []
    log_rounds: list[dict[str, Any]] = []

    for round_num, date_str in enumerate(train_dates, start=1):
        cur_version = f"v{round_num - 1}"
        next_version = f"v{round_num}"
        cur_policy_path = policy_mod.get_version_path(cur_version, policies_dir)
        cur_policy = policy_mod.load_policy(cur_policy_path)

        built_path = train_dir / f"round_{round_num}_{date_str}_built.json"
        played_path = train_dir / f"round_{round_num}_{date_str}_played.json"
        refl_path = train_dir / f"round_{round_num}_{date_str}_reflection.json"

        # Stage 1: Fetch news if missing
        news_path = news.get_news_path(date_str)
        if news_path.exists():
            articles = news.load_news(date_str)
        else:
            if verbose:
                print(f"\n[Round {round_num}/{len(train_dates)}] Fetching news for {date_str}...", flush=True)
            articles = news.fetch_news(date_str)

        # Stage 2: Build puzzle
        if built_path.exists():
            puzzle = json.loads(built_path.read_text(encoding="utf-8"))
            if verbose:
                print(
                    f"\n[Round {round_num}/{len(train_dates)}] Loaded checkpointed build {built_path.name} "
                    f"(policy={cur_version})",
                    flush=True,
                )
        else:
            if verbose:
                print(
                    f"\n[Round {round_num}/{len(train_dates)}] Building {date_str} under policy {cur_version}...",
                    flush=True,
                )
            puzzle, _ = _build_round_puzzle(
                round_num=round_num,
                date_str=date_str,
                pol=cur_policy,
                articles=articles,
            )
            _atomic_write_json(built_path, puzzle)

        # Stage 3: Play with frozen player
        if played_path.exists():
            played_puzzle = json.loads(played_path.read_text(encoding="utf-8"))
            if verbose:
                print(
                    f"[Round {round_num}/{len(train_dates)}] Loaded checkpointed play {played_path.name}",
                    flush=True,
                )
        else:
            if verbose:
                print(
                    f"[Round {round_num}/{len(train_dates)}] Playing {date_str} ({cur_version})...",
                    flush=True,
                )
            played_puzzle = play.play_puzzle(puzzle, articles=articles, verbose=verbose)
            errs = check_puzzle.check(played_puzzle)
            if errs:
                raise RuntimeError(f"Round {round_num} ({date_str}) failed check_puzzle: {errs}")
            _atomic_write_json(played_path, played_puzzle)

        # Stage 4: Reflect & produce next policy version (including after round 5 -> v5)
        if refl_path.exists():
            refl_record = json.loads(refl_path.read_text(encoding="utf-8"))
            if verbose:
                print(
                    f"[Round {round_num}/{len(train_dates)}] Loaded checkpointed reflection {refl_path.name}",
                    flush=True,
                )
        else:
            if verbose:
                print(
                    f"[Round {round_num}/{len(train_dates)}] Reflecting on {date_str} -> {next_version}...",
                    flush=True,
                )
            refl_record = reflect.reflect_round(
                round_num=round_num,
                date_str=date_str,
                puzzle=played_puzzle,
                played_policy=cur_policy,
                best_policy=best_policy,
                best_loss=best_loss,
                best_round=best_round,
                history=reflection_history,
                next_version=next_version,
                policies_dir=policies_dir,
            )
            _atomic_write_json(refl_path, refl_record)

        # Check prediction against previous round
        prev_pred_outcome = (
            reflect.evaluate_previous_prediction(reflection_history[-1], refl_record["metrics"])
            if reflection_history
            else None
        )

        # Update best played policy tracker (v0..v4 only; v5 is unplayed!)
        round_loss = int(refl_record["metrics"]["loss"])
        if best_loss is None or round_loss < best_loss:
            best_loss = round_loss
            best_policy = cur_policy
            best_round = round_num

        # Keep active policy.json updated to next_version during training loop
        next_pol = policy_mod.load_policy(policy_mod.get_version_path(next_version, policies_dir))
        policy_mod.save_policy(next_pol, policy_file)

        reflection_history.append(
            {
                "round": round_num,
                "date": date_str,
                "policy_version": cur_version,
                "metrics": refl_record["metrics"],
                "policy_diff": refl_record["policy_diff"],
                "predicted_effect": refl_record["predicted_effect"],
            }
        )

        build_info = played_puzzle.get("build_info", {})
        per_p = refl_record["metrics"]["per_persona"]
        log_rounds.append(
            {
                "round": round_num,
                "date": date_str,
                "policy_version": cur_version,
                "base_policy_version": refl_record["base_policy_version"],
                "next_policy_version": next_version,
                "rolled_back_to_best": refl_record["rolled_back_to_best"],
                "words_solved": {p: per_p[p]["words_solved"] for p in reflect.PERSONAS},
                "gave_up": {p: per_p[p]["gave_up"] for p in reflect.PERSONAS},
                "distances": {p: per_p[p]["distance"] for p in reflect.PERSONAS},
                "loss": round_loss,
                "difficulty_labels": build_info.get("candidate_difficulty_labels", {}),
                "achieved_mix": build_info.get("difficulty_mix_achieved", {}),
                "relaxations": build_info.get("relaxations", []),
                "diagnosis": refl_record["diagnosis"],
                "policy_diff": refl_record["policy_diff"],
                "reasons": [c["reason"] for c in refl_record["applied_changes"]],
                "applied_changes": refl_record["applied_changes"],
                "skipped_notes": refl_record["skipped_notes"],
                "predicted_effect": refl_record["predicted_effect"],
                "previous_prediction_came_true": prev_pred_outcome,
            }
        )

        _atomic_write_json(
            state_path,
            {
                "completed_rounds": round_num,
                "best_round": best_round,
                "best_loss": best_loss,
                "best_policy_version": best_policy.version if best_policy else "v0",
                "last_produced_version": next_version,
            },
        )

    assert best_policy is not None and best_loss is not None and best_round is not None
    # Final policy is the lowest-loss one that was actually played (tie-breaking on earliest round).
    policy_mod.save_policy(best_policy, policy_file)
    best_date = train_dates[best_round - 1]
    unplayed_last = f"v{len(train_dates)}"

    final_note = (
        f"Final policy is {best_policy.version} (lowest loss={best_loss} in Round {best_round} on {best_date}), "
        f"selected strictly from policies that were actually played (v0..v{len(train_dates) - 1}). "
        f"{unplayed_last} was produced by reflecting after Round {len(train_dates)} and was not played."
    )

    log_data = {
        "final_policy_version": best_policy.version,
        "final_policy_loss": best_loss,
        "final_policy_round": best_round,
        "final_policy_date": best_date,
        "final_policy": best_policy.model_dump(),
        "final_policy_note": final_note,
        "unplayed_post_final_version": unplayed_last,
        "rounds": log_rounds,
    }
    _atomic_write_json(log_json_path, log_data)
    _atomic_write_text(log_md_path, _render_improvement_markdown(log_data))

    if verbose:
        print(f"\n=== Training Complete ===\n{final_note}", flush=True)
        print(f"Saved {log_md_path}, {log_json_path}, and active {policy_file}", flush=True)
        print(f"Call counter summary: {llm.get_call_counts()}", flush=True)

    return log_data
