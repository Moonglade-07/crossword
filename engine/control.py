"""Control solver for candidate difficulty labelling (clue + letter count only, no articles)."""

from __future__ import annotations

import random
import unicodedata
from collections import Counter
from typing import Any

from pydantic import BaseModel, Field

from engine import config, llm

BATCH_SIZE = 10
DIFFICULTY_LABELS = ("easy", "medium", "news_only")


class ControlGuessItem(BaseModel):
    """Single clue guess returned by the control solver."""

    index: int = Field(description="Exact 0-based clue index from this batch")
    guess: str = Field(
        description="Single uppercase A-Z word matching the exact letter count, or '' if unsure"
    )


class ControlGuessBatch(BaseModel):
    """Batched guesses from the control solver."""

    guesses: list[ControlGuessItem]


def _normalize_guess(raw_guess: str) -> str:
    folded = unicodedata.normalize("NFKD", raw_guess)
    ascii_only = "".join(ch for ch in folded if not unicodedata.combining(ch))
    return ascii_only.strip().upper()


def _build_control_prompt(batch: list[tuple[int, dict[str, Any]]]) -> str:
    lines = [
        f"{batch_idx}. ({len(cand['answer'])} letters): {cand['clue']}"
        for batch_idx, (_, cand) in enumerate(batch)
    ]
    return (
        "Solve each crossword clue below using ONLY general knowledge and the exact letter count.\n"
        "You have NO news articles or headlines.\n"
        "For each item index 0..N-1, return your best single-word uppercase A-Z guess of the exact "
        "letter count, or '' if you are unsure.\n\n"
        "CLUES:\n" + "\n".join(lines)
    )


def _run_control_pass(
    candidates: list[dict[str, Any]],
    *,
    date_str: str,
    run_num: int,
    seed: int,
    batch_index: int = 0,
    batch_size: int = BATCH_SIZE,
) -> set[int]:
    """Run one shuffled pass of the control solver and return indices of solved candidates."""
    indices = list(range(len(candidates)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    solved_indices: set[int] = set()
    suffix = f"-b{batch_index}" if batch_index > 0 else ""

    for chunk_num, start in enumerate(range(0, len(indices), batch_size)):
        chunk_indices = indices[start : start + batch_size]
        batch = [(orig_idx, candidates[orig_idx]) for orig_idx in chunk_indices]
        prompt = _build_control_prompt(batch)
        sample_id = f"control-{date_str}{suffix}-r{run_num}-c{chunk_num}"

        resp = llm.generate_json(
            prompt=prompt,
            schema=ControlGuessBatch,
            model=config.PLAYER_MODEL,
            temperature=0.0,
            sample_id=sample_id,
        )
        items = resp.get("guesses", []) if isinstance(resp, dict) else []
        guess_by_local_idx: dict[int, str] = {}
        for item in items:
            if isinstance(item, dict) and "index" in item:
                guess_by_local_idx[int(item["index"])] = _normalize_guess(
                    str(item.get("guess", ""))
                )

        for local_idx, (orig_idx, cand) in enumerate(batch):
            guess = guess_by_local_idx.get(local_idx, "")
            if guess and guess == cand["answer"]:
                solved_indices.add(orig_idx)

    return solved_indices


def label_candidates(
    candidates: list[dict[str, Any]],
    date_str: str,
    *,
    batch_index: int = 0,
    batch_size: int = BATCH_SIZE,
) -> list[dict[str, Any]]:
    """Label candidates as easy, medium, or news_only using two shuffled no-news control runs.

    Does not reject or rewrite any candidate.
    """
    if not candidates:
        return []

    solved_run1 = _run_control_pass(
        candidates,
        date_str=date_str,
        run_num=1,
        seed=101 + batch_index * 17,
        batch_index=batch_index,
        batch_size=batch_size,
    )
    solved_run2 = _run_control_pass(
        candidates,
        date_str=date_str,
        run_num=2,
        seed=202 + batch_index * 31,
        batch_index=batch_index,
        batch_size=batch_size,
    )

    labeled: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    for idx, cand in enumerate(candidates):
        solves = int(idx in solved_run1) + int(idx in solved_run2)
        if solves == 2:
            label = "easy"
        elif solves == 1:
            label = "medium"
        else:
            label = "news_only"
        counts[label] += 1
        updated = dict(cand)
        updated["difficulty_label"] = label
        updated["control_solves"] = solves
        labeled.append(updated)

    print(
        f"[{date_str}] Control difficulty labels (2 runs, batch_size={batch_size}): "
        f"easy={counts['easy']}, medium={counts['medium']}, news_only={counts['news_only']}"
    )
    return labeled
