"""Deterministic 9x9 crossword grid builder with seeded random restarts and quota relaxation."""

from __future__ import annotations

import random
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any

GRID_SIZE = 9
TARGET_WORDS = 8
TOPICS = ("sports", "entertainment", "current_affairs")


class GridBuildError(RuntimeError):
    """Raised when no valid 8-word 9x9 grid can be constructed from candidates."""


@dataclass(frozen=True)
class _Placement:
    cand_idx: int
    direction: str  # "across" or "down"
    row: int        # 0-indexed
    col: int        # 0-indexed
    crossings: int


def extract_runs(grid_rows: list[str]) -> dict[str, tuple[str, int, int, str]]:
    """Extract standard crossword numbered runs from a 9x9 grid."""
    at = lambda r, c: grid_rows[r][c] if 0 <= r < GRID_SIZE and 0 <= c < GRID_SIZE else "#"
    runs: dict[str, tuple[str, int, int, str]] = {}
    num = 0
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            if at(r, c) == "#":
                continue
            starts: list[tuple[str, str]] = []
            for direction, dr, dc in (("across", 0, 1), ("down", 1, 0)):
                if at(r - dr, c - dc) == "#" and at(r + dr, c + dc) != "#":
                    word = ""
                    y, x = r, c
                    while at(y, x) != "#":
                        word += at(y, x)
                        y += dr
                        x += dc
                    starts.append((direction, word))
            if starts:
                num += 1
                for direction, word in starts:
                    runs[f"{num}{direction[0].upper()}"] = (direction, r + 1, c + 1, word)
    return runs


def is_connected(grid_rows: list[str]) -> bool:
    """Return True if all non-# cells form a single 4-connected component."""
    cells = {
        (r, c)
        for r in range(GRID_SIZE)
        for c in range(GRID_SIZE)
        if grid_rows[r][c] != "#"
    }
    if not cells:
        return False
    seen: set[tuple[int, int]] = set()
    stack = [next(iter(cells))]
    while stack:
        r, c = stack.pop()
        if (r, c) in seen or (r, c) not in cells:
            continue
        seen.add((r, c))
        stack.extend(((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)))
    return seen == cells


def _can_place(
    board: list[list[str]],
    dir_mask: list[list[int]],
    word: str,
    direction: str,
    r0: int,
    c0: int,
) -> int | None:
    """Return crossing count if `word` can be placed legally, else None."""
    length = len(word)
    dr, dc = (0, 1) if direction == "across" else (1, 0)
    bit = 1 if direction == "across" else 2

    if r0 < 0 or c0 < 0:
        return None
    end_r = r0 + (length - 1) * dr
    end_c = c0 + (length - 1) * dc
    if end_r >= GRID_SIZE or end_c >= GRID_SIZE:
        return None

    # End-caps along placement direction must be empty or out of bounds.
    before_r, before_c = r0 - dr, c0 - dc
    if 0 <= before_r < GRID_SIZE and 0 <= before_c < GRID_SIZE:
        if board[before_r][before_c] != "#":
            return None
    after_r, after_c = r0 + length * dr, c0 + length * dc
    if 0 <= after_r < GRID_SIZE and 0 <= after_c < GRID_SIZE:
        if board[after_r][after_c] != "#":
            return None

    crossings = 0
    for i, ch in enumerate(word):
        r = r0 + i * dr
        c = c0 + i * dc
        if dir_mask[r][c] & bit:
            return None

        cur = board[r][c]
        if cur != "#":
            if cur != ch:
                return None
            crossings += 1
        else:
            # Empty cell must have empty orthogonal neighbors to prevent accidental 2+ runs.
            for nr, nc in ((r - dc, c - dr), (r + dc, c + dr)):
                if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE:
                    if board[nr][nc] != "#":
                        return None

    return crossings


def _apply_placement(
    board: list[list[str]],
    dir_mask: list[list[int]],
    word: str,
    direction: str,
    r0: int,
    c0: int,
) -> list[tuple[int, int, str, int]]:
    dr, dc = (0, 1) if direction == "across" else (1, 0)
    bit = 1 if direction == "across" else 2
    undo: list[tuple[int, int, str, int]] = []
    for i, ch in enumerate(word):
        r = r0 + i * dr
        c = c0 + i * dc
        undo.append((r, c, board[r][c], dir_mask[r][c]))
        board[r][c] = ch
        dir_mask[r][c] |= bit
    return undo


def _revert_placement(
    board: list[list[str]],
    dir_mask: list[list[int]],
    undo: list[tuple[int, int, str, int]],
) -> None:
    for r, c, prev_ch, prev_mask in reversed(undo):
        board[r][c] = prev_ch
        dir_mask[r][c] = prev_mask


def _quota_feasible(
    candidates: list[dict[str, Any]],
    used: list[bool],
    placed_count: int,
    topic_counts: dict[str, int],
    headline_count: int,
    min_per_topic: int,
    min_headline_answers: int,
) -> bool:
    remaining_slots = TARGET_WORDS - placed_count
    needed_topic = sum(max(0, min_per_topic - topic_counts.get(t, 0)) for t in TOPICS)
    if needed_topic > remaining_slots:
        return False

    needed_headline = max(0, min_headline_answers - headline_count)
    if needed_headline > remaining_slots:
        return False

    avail_by_topic: dict[str, int] = {t: 0 for t in TOPICS}
    avail_headline = 0
    for idx, cand in enumerate(candidates):
        if used[idx]:
            continue
        topic = cand["topic"]
        if topic in avail_by_topic:
            avail_by_topic[topic] += 1
        if cand.get("answer_in_headline", False):
            avail_headline += 1

    for t in TOPICS:
        if max(0, min_per_topic - topic_counts.get(t, 0)) > avail_by_topic[t]:
            return False
    if needed_headline > avail_headline:
        return False
    return True


def _build_quota_levels(
    min_per_topic: int,
    min_headline_answers: int,
) -> list[tuple[int, int, str | None]]:
    """Build ordered (min_per_topic, min_headline_answers, relaxation_note) attempts."""
    candidates: list[tuple[int, int, str | None]] = [
        (min_per_topic, min_headline_answers, None),
    ]
    if min_headline_answers > 1:
        candidates.append(
            (
                min_per_topic,
                min_headline_answers - 1,
                f"Relaxed headline-answer quota from {min_headline_answers} to {min_headline_answers - 1}",
            )
        )
    if min_headline_answers > 0:
        candidates.append(
            (
                min_per_topic,
                0,
                f"Relaxed headline-answer quota from {min_headline_answers} to 0",
            )
        )
    if min_per_topic > 1:
        hl_target = min(1, min_headline_answers)
        candidates.append(
            (
                min_per_topic - 1,
                hl_target,
                f"Relaxed topic quota from {min_per_topic} to {min_per_topic - 1} per topic"
                + (f" and headline-answer quota to {hl_target}" if hl_target != min_headline_answers else ""),
            )
        )
        if hl_target > 0:
            candidates.append(
                (
                    min_per_topic - 1,
                    0,
                    f"Relaxed topic quota from {min_per_topic} to {min_per_topic - 1} per topic and headline-answer quota to 0",
                )
            )
    if min_per_topic > 0 or min_headline_answers > 0:
        candidates.append(
            (
                0,
                0,
                "Relaxed both topic quota and headline-answer quota to 0",
            )
        )

    deduped: list[tuple[int, int, str | None]] = []
    seen: set[tuple[int, int]] = set()
    for t_min, h_min, note in candidates:
        key = (t_min, h_min)
        if key not in seen:
            seen.add(key)
            deduped.append((t_min, h_min, note))
    return deduped


def _solve_for_quota(
    candidates: list[dict[str, Any]],
    letter_positions: list[dict[str, list[int]]],
    min_per_topic: int,
    min_headline_answers: int,
    rng: random.Random,
    deadline: float,
    restarts: int = 36,
    max_nodes_per_restart: int = 2500,
) -> tuple[list[str], list[_Placement], int] | None:
    n_cands = len(candidates)
    best_solution: tuple[list[str], list[_Placement], int] | None = None

    for restart_idx in range(restarts):
        if time.monotonic() >= deadline:
            break

        board = [["#" for _ in range(GRID_SIZE)] for _ in range(GRID_SIZE)]
        dir_mask = [[0 for _ in range(GRID_SIZE)] for _ in range(GRID_SIZE)]
        used = [False] * n_cands
        placed: list[_Placement] = []
        topic_counts: dict[str, int] = {t: 0 for t in TOPICS}
        headline_count = 0
        nodes = 0
        found_in_restart = False

        # Seed initial word choices near grid center for strong crossing opportunities.
        first_options: list[tuple[float, _Placement]] = []
        for idx, cand in enumerate(candidates):
            word = cand["answer"]
            w_len = len(word)
            for direction in ("across", "down"):
                max_r = GRID_SIZE - (w_len if direction == "down" else 1)
                max_c = GRID_SIZE - (w_len if direction == "across" else 1)
                for r0 in range(max_r + 1):
                    for c0 in range(max_c + 1):
                        center_r = r0 + (w_len - 1) / 2.0 if direction == "down" else float(r0)
                        center_c = c0 + (w_len - 1) / 2.0 if direction == "across" else float(c0)
                        dist = abs(center_r - 4.0) + abs(center_c - 4.0)
                        if dist > 4.5:
                            continue
                        score = (
                            (2.0 if 4 <= w_len <= 7 else 0.5)
                            - 0.35 * dist
                            + rng.random() * 1.5
                        )
                        first_options.append((score, _Placement(idx, direction, r0, c0, 0)))

        first_options.sort(key=lambda item: item[0], reverse=True)
        # Try a small set of randomized starting placements per restart.
        start_slice = first_options[:12]

        def dfs(hl_count: int) -> None:
            nonlocal nodes, best_solution, found_in_restart
            if found_in_restart or time.monotonic() >= deadline or nodes >= max_nodes_per_restart:
                return
            nodes += 1

            depth = len(placed)
            if depth == TARGET_WORDS:
                if any(topic_counts.get(t, 0) < min_per_topic for t in TOPICS):
                    return
                if hl_count < min_headline_answers:
                    return
                grid_rows = ["".join(row) for row in board]
                if not is_connected(grid_rows):
                    return
                runs = extract_runs(grid_rows)
                if len(runs) != TARGET_WORDS:
                    return
                total_letters = sum(len(candidates[p.cand_idx]["answer"]) for p in placed)
                occupied = sum(1 for r in range(GRID_SIZE) for c in range(GRID_SIZE) if board[r][c] != "#")
                total_crossings = total_letters - occupied
                found_in_restart = True
                if best_solution is None or total_crossings > best_solution[2]:
                    best_solution = (grid_rows, list(placed), total_crossings)
                return

            if not _quota_feasible(
                candidates,
                used,
                depth,
                topic_counts,
                hl_count,
                min_per_topic,
                min_headline_answers,
            ):
                return

            # Generate all placements crossing existing letters on the board.
            seen_keys: set[tuple[int, str, int, int]] = set()
            scored_moves: list[tuple[float, _Placement]] = []

            for r in range(GRID_SIZE):
                for c in range(GRID_SIZE):
                    ch = board[r][c]
                    if ch == "#":
                        continue
                    mask = dir_mask[r][c]
                    if mask == 3:
                        continue
                    direction = "down" if mask == 1 else "across"
                    dr, dc = (1, 0) if direction == "down" else (0, 1)

                    for idx in range(n_cands):
                        if used[idx]:
                            continue
                        positions = letter_positions[idx].get(ch)
                        if not positions:
                            continue
                        word = candidates[idx]["answer"]
                        for pos in positions:
                            r0 = r - pos * dr
                            c0 = c - pos * dc
                            key = (idx, direction, r0, c0)
                            if key in seen_keys:
                                continue
                            seen_keys.add(key)

                            crossings = _can_place(board, dir_mask, word, direction, r0, c0)
                            if crossings is None or crossings < 1:
                                continue

                            topic = candidates[idx]["topic"]
                            topic_deficit = max(0, min_per_topic - topic_counts.get(topic, 0))
                            hl_deficit = (
                                1
                                if (candidates[idx].get("answer_in_headline", False) and hl_count < min_headline_answers)
                                else 0
                            )
                            score = (
                                crossings * 6.0
                                + topic_deficit * 3.5
                                + hl_deficit * 2.5
                                + (0.6 if 4 <= len(word) <= 7 else 0.0)
                                + rng.random() * 0.6
                            )
                            scored_moves.append(
                                (score, _Placement(idx, direction, r0, c0, crossings))
                            )

            scored_moves.sort(key=lambda item: item[0], reverse=True)
            for _, move in scored_moves[:20]:
                cand = candidates[move.cand_idx]
                used[move.cand_idx] = True
                topic_counts[cand["topic"]] = topic_counts.get(cand["topic"], 0) + 1
                placed.append(move)
                undo = _apply_placement(
                    board,
                    dir_mask,
                    cand["answer"],
                    move.direction,
                    move.row,
                    move.col,
                )
                dfs(hl_count + (1 if cand.get("answer_in_headline", False) else 0))
                _revert_placement(board, dir_mask, undo)
                placed.pop()
                topic_counts[cand["topic"]] -= 1
                used[move.cand_idx] = False
                if found_in_restart or time.monotonic() >= deadline or nodes >= max_nodes_per_restart:
                    break

        for _, first_move in start_slice:
            if time.monotonic() >= deadline or nodes >= max_nodes_per_restart:
                break
            cand = candidates[first_move.cand_idx]
            used[first_move.cand_idx] = True
            topic_counts[cand["topic"]] = topic_counts.get(cand["topic"], 0) + 1
            placed.append(first_move)
            undo = _apply_placement(
                board,
                dir_mask,
                cand["answer"],
                first_move.direction,
                first_move.row,
                first_move.col,
            )
            dfs(1 if cand.get("answer_in_headline", False) else 0)
            _revert_placement(board, dir_mask, undo)
            placed.pop()
            topic_counts[cand["topic"]] -= 1
            used[first_move.cand_idx] = False
            if found_in_restart:
                break

        # Stop early once we have a well-connected high-crossing grid after sampling multiple restarts.
        if best_solution is not None and restart_idx >= 12 and best_solution[2] >= 10:
            break

    return best_solution


def _format_words(
    grid_rows: list[str],
    placements: list[_Placement],
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    placed_lookup: dict[tuple[str, int, int, str], dict[str, Any]] = {}
    for p in placements:
        cand = candidates[p.cand_idx]
        placed_lookup[(p.direction, p.row + 1, p.col + 1, cand["answer"])] = cand

    runs = extract_runs(grid_rows)
    if len(runs) != TARGET_WORDS:
        raise GridBuildError(f"Expected {TARGET_WORDS} runs in grid, found {len(runs)}.")

    words: list[dict[str, Any]] = []
    for word_id, run_tuple in runs.items():
        cand = placed_lookup.get(run_tuple)
        if cand is None:
            raise GridBuildError(f"Run {word_id} ({run_tuple}) does not match placed words.")
        direction, row_1, col_1, answer = run_tuple
        words.append(
            {
                "id": word_id,
                "direction": direction,
                "row": row_1,
                "col": col_1,
                "answer": answer,
                "clue": cand["clue"],
                "topic": cand["topic"],
                "source": {
                    "title": cand["title"],
                    "url": cand["url"],
                    "published_date": cand["published_date"],
                },
            }
        )
    return words


def build_grid(
    candidates: list[dict[str, Any]],
    *,
    min_per_topic: int = 2,
    min_headline_answers: int = 2,
    seed: int = 42,
    time_limit: float = 12.0,
) -> dict[str, Any]:
    """Build a valid connected 8-word 9x9 crossword grid from `candidates`."""
    if len(candidates) < TARGET_WORDS:
        raise GridBuildError(
            f"Need at least {TARGET_WORDS} candidates to build grid, got {len(candidates)}."
        )

    # Sort deterministically by answer before indexing so input order doesn't vary seeded runs.
    ordered_cands = sorted(candidates, key=lambda c: (c["answer"], c["topic"]))
    letter_positions: list[dict[str, list[int]]] = []
    for cand in ordered_cands:
        pos_map: dict[str, list[int]] = {}
        for idx, ch in enumerate(cand["answer"]):
            pos_map.setdefault(ch, []).append(idx)
        letter_positions.append(pos_map)

    pool_topics = Counter(c["topic"] for c in ordered_cands)
    pool_headlines = sum(1 for c in ordered_cands if c.get("answer_in_headline", False))

    levels = _build_quota_levels(min_per_topic, min_headline_answers)
    relaxations: list[str] = []
    overall_start = time.monotonic()

    for idx, (t_min, h_min, note) in enumerate(levels):
        if note is not None:
            relaxations.append(note)

        # Skip levels that are impossible in the pool without wasting search budget.
        if any(pool_topics.get(t, 0) < t_min for t in TOPICS) or pool_headlines < h_min:
            continue

        remaining_time = max(0.5, time_limit - (time.monotonic() - overall_start))
        remaining_levels = max(1, len(levels) - idx)
        level_budget = remaining_time / remaining_levels if idx < len(levels) - 1 else remaining_time
        level_deadline = time.monotonic() + max(1.0, level_budget)

        rng = random.Random(seed + idx * 1009)
        solved = _solve_for_quota(
            ordered_cands,
            letter_positions,
            min_per_topic=t_min,
            min_headline_answers=h_min,
            rng=rng,
            deadline=level_deadline,
        )
        if solved is not None:
            grid_rows, placements, crossings = solved
            words = _format_words(grid_rows, placements, ordered_cands)
            return {
                "grid": grid_rows,
                "words": words,
                "crossings": crossings,
                "relaxations": relaxations,
            }

    raise GridBuildError("Failed to find an 8-word connected 9x9 crossword layout within time limit.")
