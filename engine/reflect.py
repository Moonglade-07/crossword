"""Self-improvement reflector: computes loss, builds per-word tables, and updates policy."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field

from engine import config, llm, policy as policy_mod
from engine.policy import Policy, PredictedEffect, ProposedChange

PERSONAS = ("sports_fan", "entertainment_fan", "current_affairs_fan")
GRID_SIZE = 9
_CAP_WORD_RE = re.compile(r"\b[A-Z][A-Za-z]{2,}\b")
_WORD_STOPWORDS = frozenset(
    {
        "The", "And", "For", "With", "From", "Into", "Over", "After", "Before",
        "Under", "About", "Who", "What", "When", "Where", "Why", "How", "This",
        "That", "New", "Old", "First", "Last", "Best", "Worst", "More", "Most",
        "Premier", "League", "World", "Cup", "Test", "Boxing", "Day", "News",
        "English", "British", "American", "French", "Spanish", "Italian", "Irish",
        "Australian", "Russian", "Chinese", "Indian", "Japanese", "German",
    }
)


class ReflectionResponse(BaseModel):
    """Structured reflection output from CREATOR_MODEL."""

    diagnosis: str = Field(description="Concise diagnosis of round performance (<= 40 words)")
    changes: list[ProposedChange] = Field(
        description="At most 2 small changes to address the diagnosis (empty if no change needed)"
    )
    overall_predicted_effect: PredictedEffect = Field(
        description="Overall predicted direction of change on next round per persona"
    )


def persona_distance(words_solved: int) -> int:
    """Distance from the target range of 5 or 6 solved words."""
    if words_solved < 5:
        return 5 - words_solved
    if words_solved > 6:
        return words_solved - 6
    return 0


def compute_play_metrics(plays: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute per-persona solved counts, gave_up, target distances, and total loss."""
    by_persona: dict[str, dict[str, Any]] = {}
    total_loss = 0
    for entry in plays:
        who = str(entry["persona"])
        solved = int(entry["words_solved"])
        gave_up = bool(entry["gave_up"])
        dist = persona_distance(solved)
        total_loss += dist
        by_persona[who] = {
            "words_solved": solved,
            "gave_up": gave_up,
            "distance": dist,
        }
    return {
        "per_persona": by_persona,
        "loss": total_loss,
    }


def _reconstruct_persona_traces(
    puzzle: dict[str, Any],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Replay recorded attempts to determine exact attempt order and crossing letters shown."""
    word_by_id = {str(w["id"]): w for w in puzzle["words"]}
    traces: dict[str, dict[str, dict[str, Any]]] = {}

    for play_entry in puzzle["plays"]:
        who = str(play_entry["persona"])
        board = [["#" for _ in range(GRID_SIZE)] for _ in range(GRID_SIZE)]
        per_word: dict[str, dict[str, Any]] = {}

        for pos, att in enumerate(play_entry["attempts"], start=1):
            wid = str(att["word"])
            guess = str(att["guess"])
            w = word_by_id[wid]
            ans = str(w["answer"]).upper()
            dr, dc = (0, 1) if w["direction"] == "across" else (1, 0)
            r0, c0 = int(w["row"]) - 1, int(w["col"]) - 1

            pattern_chars = []
            revealed_count = 0
            for i in range(len(ans)):
                ch = board[r0 + i * dr][c0 + i * dc]
                if ch == "#":
                    pattern_chars.append("_")
                else:
                    pattern_chars.append(ch)
                    revealed_count += 1
            pattern_str = "".join(pattern_chars)

            solved_now = guess == ans
            per_word[wid] = {
                "attempt_position": pos,
                "crossing_letters_shown": f"{revealed_count}/{len(ans)} ({pattern_str})",
                "outcome": "solved" if solved_now else "failed",
                "wrong_guess": None if solved_now else guess,
            }
            if solved_now:
                for i, ch in enumerate(ans):
                    board[r0 + i * dr][c0 + i * dc] = ch

        traces[who] = per_word
    return traces


def build_word_table(
    puzzle: dict[str, Any],
    policy: Policy,
) -> list[dict[str, Any]]:
    """Build per-word diagnostic table across all 8 words and 3 personas."""
    word_meta = puzzle.get("build_info", {}).get("word_meta", {})
    traces = _reconstruct_persona_traces(puzzle)
    rows: list[dict[str, Any]] = []

    for w in puzzle["words"]:
        wid = str(w["id"])
        topic = str(w["topic"])
        meta = word_meta.get(wid, {})
        label = str(meta.get("label", "unknown"))
        in_headline = bool(meta.get("answer_in_headline", False))
        word_type = str(meta.get("word_type", "unknown"))
        directness = int(meta.get("directness", policy.clue_directness.get(topic, 3)))

        solved_by: list[str] = []
        failed_by: list[str] = []
        not_attempted_by: list[str] = []
        per_persona: dict[str, dict[str, Any]] = {}

        for who in PERSONAS:
            trace = traces.get(who, {}).get(wid)
            if trace is None:
                not_attempted_by.append(who)
                per_persona[who] = {
                    "attempt_position": None,
                    "crossing_letters_shown": None,
                    "outcome": "not_attempted",
                    "wrong_guess": None,
                }
            else:
                per_persona[who] = trace
                if trace["outcome"] == "solved":
                    solved_by.append(who)
                else:
                    failed_by.append(who)

        rows.append(
            {
                "id": wid,
                "answer_length": len(str(w["answer"])),
                "topic": topic,
                "label": label,
                "word_type": word_type,
                "source_location": "headline" if in_headline else "body",
                "directness": directness,
                "clue": str(w["clue"]),
                "solved_by": solved_by,
                "failed_by": failed_by,
                "not_attempted_by": not_attempted_by,
                "per_persona": per_persona,
            }
        )
    return rows


def _collect_forbidden_rule_terms(puzzle: dict[str, Any]) -> set[str]:
    terms: set[str] = set()
    for w in puzzle["words"]:
        ans = str(w.get("answer", "")).strip()
        if len(ans) >= 3:
            terms.add(ans)
        for text in (str(w.get("clue", "")), str(w.get("source", {}).get("title", ""))):
            for tok in _CAP_WORD_RE.findall(text):
                if tok not in _WORD_STOPWORDS:
                    terms.add(tok)
    for play_entry in puzzle.get("plays", []):
        for att in play_entry.get("attempts", []):
            g = str(att.get("guess", "")).strip()
            if len(g) >= 3:
                terms.add(g)
    return terms


def _format_word_table_for_prompt(rows: list[dict[str, Any]]) -> str:
    lines = [
        "id | topic | label | type | src | dir | len | solved_by | failed_details"
    ]
    for r in rows:
        fail_bits = []
        for who in PERSONAS:
            info = r["per_persona"][who]
            if info["outcome"] == "failed":
                wg = info["wrong_guess"] or '""'
                fail_bits.append(
                    f"{who}@pos{info['attempt_position']}[{info['crossing_letters_shown']}]={wg}"
                )
            elif info["outcome"] == "not_attempted":
                fail_bits.append(f"{who}=gave_up_before")
        solved_str = ",".join(r["solved_by"]) if r["solved_by"] else "none"
        fail_str = "; ".join(fail_bits) if fail_bits else "none"
        lines.append(
            f"{r['id']} | {r['topic']} | {r['label']} | {r['word_type']} | "
            f"{r['source_location']} | d={r['directness']} | len={r['length'] if 'length' in r else r['answer_length']} | "
            f"solved=[{solved_str}] | {fail_str}"
        )
    return "\n".join(lines)


def _build_reflection_prompt(
    *,
    round_num: int,
    date_str: str,
    played_policy: Policy,
    base_policy: Policy,
    metrics: dict[str, Any],
    word_table: list[dict[str, Any]],
    history: list[dict[str, Any]],
    regression_note: str | None,
) -> str:
    history_lines = []
    for h in history:
        scores = ", ".join(
            f"{p}={h['metrics']['per_persona'][p]['words_solved']}"
            for p in PERSONAS
        )
        history_lines.append(
            f"- Round {h['round']} ({h['date']}, policy={h['policy_version']}): "
            f"loss={h['metrics']['loss']} ({scores}) | diff={json.dumps(h['policy_diff'])}"
        )
    history_block = "\n".join(history_lines) if history_lines else "(none — first round)"

    regression_block = (
        f"\nREGRESSION ALERT:\n{regression_note}\n"
        if regression_note
        else ""
    )

    score_lines = [
        f"- {p}: solved={metrics['per_persona'][p]['words_solved']}/8, "
        f"gave_up={metrics['per_persona'][p]['gave_up']}, "
        f"distance_from_5_6={metrics['per_persona'][p]['distance']}"
        for p in PERSONAS
    ]

    return (
        "You are tuning the policy of an automated daily news crossword creator.\n"
        "Target for EVERY persona on an 8-word puzzle: solve 5 or 6 words (distance 0).\n"
        "Fewer than 5 means too hard for that persona; more than 6 means too easy.\n\n"
        f"ROUND {round_num} ({date_str}) RESULTS (played under {played_policy.version}):\n"
        + "\n".join(score_lines)
        + f"\nTotal Loss: {metrics['loss']}\n"
        + regression_block
        + "\nPRIOR ROUND HISTORY:\n"
        + history_block
        + f"\n\nBASE POLICY TO UPDATE ({base_policy.version}):\n"
        + json.dumps(base_policy.model_dump(), indent=2)
        + "\n\nPER-WORD TABLE:\n"
        + _format_word_table_for_prompt(word_table)
        + "\n\nTUNABLE POLICY FIELDS:\n"
        "- topic_quota: counts for sports, entertainment, current_affairs (each >= 2, sum == 8)\n"
        "- difficulty_mix: counts for easy, medium, news_only (sum == 8)\n"
        "- headline_answer_count: integer 0..8 (how many words must come from article headlines)\n"
        "- clue_directness: per-topic 1..5 (1=indirect, 3=balanced, 5=near paraphrase)\n"
        "- preferred_length_range: [min_length, max_length] within 3..9\n"
        "- clue_rules: add or remove concise general clue-writing rules (max 8 rules total)\n\n"
        "GUIDELINES:\n"
        "1. One puzzle is a noisy sample — make at most 2 SMALL, targeted changes to "
        f"{base_policy.version} (for example +/-1 directness on one topic, +/-1 or 2 on a mix/headline count, or 1 general rule).\n"
        "2. NEVER add clue_rules naming specific people, teams, countries, stories, or answers from this puzzle.\n"
        "3. Provide a clear reason and a predicted effect ('up', 'same', or 'down') per persona for each change.\n"
    )


def evaluate_previous_prediction(
    prev_round: dict[str, Any],
    cur_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Compare previous round's predicted effect against actual persona score changes."""
    prev_pred = prev_round.get("predicted_effect") or {}
    prev_scores = prev_round["metrics"]["per_persona"]
    cur_scores = cur_metrics["per_persona"]

    if not prev_round.get("policy_diff"):
        return {
            "status": "no_changes",
            "summary": "No policy changes were made after the previous round.",
            "per_persona": {
                p: {
                    "predicted": "same",
                    "delta": cur_scores[p]["words_solved"] - prev_scores[p]["words_solved"],
                    "matched": True,
                }
                for p in PERSONAS
            },
        }

    per_persona: dict[str, dict[str, Any]] = {}
    matched_count = 0
    for p in PERSONAS:
        pred = str(prev_pred.get(p, "same"))
        delta = int(cur_scores[p]["words_solved"]) - int(prev_scores[p]["words_solved"])
        if pred == "up":
            matched = delta > 0
        elif pred == "down":
            matched = delta < 0
        else:
            matched = abs(delta) <= 1
        if matched:
            matched_count += 1
        per_persona[p] = {"predicted": pred, "delta": delta, "matched": matched}

    if matched_count == len(PERSONAS):
        status = "true"
    elif matched_count == 0:
        status = "false"
    else:
        status = "partial"

    details = ", ".join(
        f"{p}: pred={v['predicted']} actual_delta={v['delta']:+d} ({'hit' if v['matched'] else 'miss'})"
        for p, v in per_persona.items()
    )
    return {
        "status": status,
        "matched_personas": matched_count,
        "summary": f"{status} ({matched_count}/3): {details}",
        "per_persona": per_persona,
    }


def reflect_round(
    *,
    round_num: int,
    date_str: str,
    puzzle: dict[str, Any],
    played_policy: Policy,
    best_policy: Policy | None,
    best_loss: int | None,
    best_round: int | None,
    history: list[dict[str, Any]],
    next_version: str,
    policies_dir=policy_mod.POLICIES_DIR,
) -> dict[str, Any]:
    """Run Step 1-5 of reflection for a completed round and save `policies/vN.json`."""
    metrics = compute_play_metrics(puzzle["plays"])
    loss = int(metrics["loss"])
    word_table = build_word_table(puzzle, played_policy)

    if loss == 0:
        unchanged = played_policy.model_copy(deep=True)
        unchanged.version = next_version
        unchanged.parent_version = played_policy.version
        out_path = policy_mod.save_policy(
            unchanged, policy_mod.get_version_path(next_version, policies_dir)
        )
        return {
            "round": round_num,
            "date": date_str,
            "played_policy_version": played_policy.version,
            "base_policy_version": played_policy.version,
            "next_policy_version": next_version,
            "next_policy_path": str(out_path),
            "rolled_back_to_best": False,
            "metrics": metrics,
            "word_table": word_table,
            "diagnosis": "Perfect score: loss is 0 (all personas solved 5 or 6 words).",
            "applied_changes": [],
            "skipped_notes": [],
            "policy_diff": {},
            "predicted_effect": {
                "sports_fan": "same",
                "entertainment_fan": "same",
                "current_affairs_fan": "same",
                "summary": "Loss is 0; no changes applied.",
            },
            "next_policy": unchanged.model_dump(),
        }

    regressed = best_loss is not None and loss > best_loss and best_policy is not None
    if regressed:
        base_policy = best_policy
        best_diff = policy_mod.compute_policy_diff(best_policy, played_policy)
        regression_note = (
            f"Policy {played_policy.version} increased loss to {loss} "
            f"(worse than best_loss={best_loss} achieved in Round {best_round} under {best_policy.version}). "
            f"Changes that failed: {json.dumps(best_diff)}. "
            f"Reverting base back to {best_policy.version}; propose new small changes from {best_policy.version}."
        )
    else:
        base_policy = played_policy
        regression_note = None

    prompt = _build_reflection_prompt(
        round_num=round_num,
        date_str=date_str,
        played_policy=played_policy,
        base_policy=base_policy,
        metrics=metrics,
        word_table=word_table,
        history=history,
        regression_note=regression_note,
    )
    resp_dict = llm.generate_json(
        prompt=prompt,
        schema=ReflectionResponse,
        model=config.CREATOR_MODEL,
        temperature=0.2,
        sample_id=f"reflect-r{round_num}-{date_str}-{played_policy.version}",
    )
    parsed = ReflectionResponse.model_validate(resp_dict)

    forbidden_terms = _collect_forbidden_rule_terms(puzzle)
    next_policy, applied_changes, skipped_notes = policy_mod.apply_changes(
        base_policy,
        parsed.changes,
        new_version=next_version,
        forbidden_rule_terms=forbidden_terms,
    )
    out_path = policy_mod.save_policy(
        next_policy, policy_mod.get_version_path(next_version, policies_dir)
    )
    diff = policy_mod.compute_policy_diff(base_policy, next_policy)

    return {
        "round": round_num,
        "date": date_str,
        "played_policy_version": played_policy.version,
        "base_policy_version": base_policy.version,
        "next_policy_version": next_version,
        "next_policy_path": str(out_path),
        "rolled_back_to_best": regressed,
        "regression_note": regression_note,
        "metrics": metrics,
        "word_table": word_table,
        "diagnosis": parsed.diagnosis,
        "applied_changes": applied_changes,
        "skipped_notes": skipped_notes,
        "policy_diff": diff,
        "predicted_effect": parsed.overall_predicted_effect.model_dump(),
        "next_policy": next_policy.model_dump(),
    }
