"""Deterministic 9x9 crossword grid builder with seeded random restarts and quota enforcement."""

from __future__ import annotations

import random
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any

GRID_SIZE = 9
TARGET_WORDS = 8
TOPICS = ("sports", "entertainment", "current_affairs")
DIFFICULTY_LABELS = ("easy", "medium", "news_only")
DEFAULT_DIFFICULTY_MIX: dict[str, int] = {"easy": 3, "medium": 2, "news_only": 3}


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


def _is_name_cand(cand: dict[str, Any]) -> bool:
    return cand.get("word_type", "common") == "name"


def _cand_diff(cand: dict[str, Any]) -> str:
    label = str(cand.get("difficulty_label", "medium"))
    return label if label in DIFFICULTY_LABELS else "medium"


def _count_swaps(counts: dict[str, int], target: dict[str, int], keys: tuple[str, ...]) -> int:
    return sum(max(0, counts.get(k, 0) - target.get(k, 0)) for k in keys)


def _quota_feasible(
    candidates: list[dict[str, Any]],
    used: list[bool],
    placed_count: int,
    topic_counts: dict[str, int],
    headline_count: int,
    name_count: int,
    diff_counts: dict[str, int],
    min_per_topic: int,
    min_headline_answers: int,
    max_names: int | None,
    target_topics: dict[str, int] | None,
    max_topic_swaps: int | None,
    target_mix: dict[str, int] | None,
    max_mix_swaps: int | None,
) -> bool:
    if max_names is not None and name_count > max_names:
        return False

    remaining_slots = TARGET_WORDS - placed_count
    needed_topic = sum(max(0, min_per_topic - topic_counts.get(t, 0)) for t in TOPICS)
    if needed_topic > remaining_slots:
        return False

    needed_headline = max(0, min_headline_answers - headline_count)
    if needed_headline > remaining_slots:
        return False

    topic_overshoot = 0
    if target_topics is not None and max_topic_swaps is not None:
        topic_overshoot = _count_swaps(topic_counts, target_topics, TOPICS)
        if topic_overshoot > max_topic_swaps:
            return False

    mix_overshoot = 0
    if target_mix is not None and max_mix_swaps is not None:
        mix_overshoot = _count_swaps(diff_counts, target_mix, DIFFICULTY_LABELS)
        if mix_overshoot > max_mix_swaps:
            return False

    avail_by_topic: dict[str, int] = {t: 0 for t in TOPICS}
    avail_by_diff: dict[str, int] = {lbl: 0 for lbl in DIFFICULTY_LABELS}
    avail_headline = 0
    avail_non_name = 0
    for idx, cand in enumerate(candidates):
        if used[idx]:
            continue
        is_name = _is_name_cand(cand)
        if max_names is not None and is_name and name_count >= max_names:
            continue
        topic = cand["topic"]
        if topic in avail_by_topic:
            avail_by_topic[topic] += 1
        avail_by_diff[_cand_diff(cand)] += 1
        if cand.get("answer_in_headline", False):
            avail_headline += 1
        if not is_name:
            avail_non_name += 1

    if max_names is not None:
        max_more_names = max_names - name_count
        if avail_non_name + max_more_names < remaining_slots:
            return False

    for t in TOPICS:
        if max(0, min_per_topic - topic_counts.get(t, 0)) > avail_by_topic[t]:
            return False
    if needed_headline > avail_headline:
        return False

    if target_topics is not None and max_topic_swaps is not None:
        topic_deficit = sum(
            max(0, target_topics[t] - (topic_counts.get(t, 0) + avail_by_topic[t]))
            for t in TOPICS
        )
        if max(topic_overshoot, topic_deficit) > max_topic_swaps:
            return False

    if target_mix is not None and max_mix_swaps is not None:
        mix_deficit = sum(
            max(0, target_mix[lbl] - (diff_counts.get(lbl, 0) + avail_by_diff[lbl]))
            for lbl in DIFFICULTY_LABELS
        )
        if max(mix_overshoot, mix_deficit) > max_mix_swaps:
            return False

    return True


def _normalize_target_dict(
    raw: dict[str, int] | None,
    keys: tuple[str, ...],
    min_val: int,
    name: str,
) -> dict[str, int] | None:
    if raw is None:
        return None
    norm = {k: int(raw.get(k, 0)) for k in keys}
    if any(v < min_val for v in norm.values()) or sum(norm.values()) != TARGET_WORDS:
        raise ValueError(
            f"{name} must have values >= {min_val} summing to {TARGET_WORDS}, got {raw}"
        )
    return norm


def _build_quota_levels(
    min_per_topic: int,
    min_headline_answers: int,
    target_topics: dict[str, int] | None,
    target_mix: dict[str, int] | None,
    *,
    relax_topic_quota: bool = False,
) -> list[tuple[int, int, int | None, int | None, str | None]]:
    """Build ordered (min_per_topic, min_headline, max_topic_swaps, max_mix_swaps, note) levels."""
    levels: list[tuple[int, int, int | None, int | None, str | None]] = []
    t_cap = 0 if target_topics is not None else None
    t_relaxed = TARGET_WORDS if target_topics is not None else None

    if target_mix is None:
        levels.append((min_per_topic, min_headline_answers, t_cap, None, None))
        if t_cap is not None:
            levels.append((min_per_topic, min_headline_answers, 1, None, "Relaxed topic_quota by 1 word"))
            levels.append((min_per_topic, min_headline_answers, t_relaxed, None, "Relaxed topic_quota to >=2 per topic"))
        if min_headline_answers > 1:
            levels.append(
                (
                    min_per_topic,
                    min_headline_answers - 1,
                    t_relaxed,
                    None,
                    f"Relaxed headline-answer quota from {min_headline_answers} to {min_headline_answers - 1}",
                )
            )
        if min_headline_answers > 0:
            levels.append(
                (
                    min_per_topic,
                    0,
                    t_relaxed,
                    None,
                    f"Relaxed headline-answer quota from {min_headline_answers} to 0",
                )
            )
    else:
        # Strictest target first (0 topic swaps, 0 mix swaps), then small steps.
        levels.append((min_per_topic, min_headline_answers, t_cap, 0, None))
        if t_cap is not None:
            levels.append((min_per_topic, min_headline_answers, 1, 0, "Relaxed topic_quota by 1 word"))
        for swaps in range(1, TARGET_WORDS + 1):
            levels.append(
                (
                    min_per_topic,
                    min_headline_answers,
                    t_cap,
                    swaps,
                    f"Relaxed difficulty mix by {swaps} word(s) from {target_mix}",
                )
            )
            if t_cap is not None:
                levels.append(
                    (
                        min_per_topic,
                        min_headline_answers,
                        t_relaxed,
                        swaps,
                        f"Relaxed topic_quota to >=2 per topic and difficulty mix by {swaps} word(s)",
                    )
                )
            if swaps == 1 and min_headline_answers > 0:
                for h_min in range(min_headline_answers - 1, -1, -1):
                    levels.append(
                        (
                            min_per_topic,
                            h_min,
                            t_relaxed,
                            1,
                            f"Relaxed difficulty mix by 1 word and headline-answer quota from {min_headline_answers} to {h_min}",
                        )
                    )
        if min_headline_answers > 0:
            levels.append(
                (
                    min_per_topic,
                    0,
                    t_relaxed,
                    TARGET_WORDS,
                    f"Relaxed difficulty mix and headline-answer quota from {min_headline_answers} to 0",
                )
            )

    if relax_topic_quota:
        mix_cap = TARGET_WORDS if target_mix is not None else None
        if min_per_topic > 1:
            hl_target = min(1, min_headline_answers)
            levels.append(
                (
                    min_per_topic - 1,
                    hl_target,
                    t_relaxed,
                    mix_cap,
                    f"Relaxed topic quota from {min_per_topic} to {min_per_topic - 1} per topic",
                )
            )
            if hl_target > 0:
                levels.append(
                    (
                        min_per_topic - 1,
                        0,
                        t_relaxed,
                        mix_cap,
                        f"Relaxed topic quota from {min_per_topic} to {min_per_topic - 1} per topic and headline-answer quota to 0",
                    )
                )
        if min_per_topic > 0 or min_headline_answers > 0:
            levels.append(
                (
                    0,
                    0,
                    t_relaxed,
                    mix_cap,
                    "Relaxed topic quota and headline-answer quota to 0",
                )
            )

    deduped: list[tuple[int, int, int | None, int | None, str | None]] = []
    seen: set[tuple[int, int, int | None, int | None]] = set()
    for t_min, h_min, t_swaps, m_swaps, note in levels:
        key = (t_min, h_min, t_swaps, m_swaps)
        if key not in seen:
            seen.add(key)
            deduped.append((t_min, h_min, t_swaps, m_swaps, note))
    return deduped


def _length_score(length: int, preferred_range: tuple[int, int]) -> float:
    lo, hi = preferred_range
    if lo <= length <= hi:
        mid = (lo + hi) / 2.0
        return 2.0 + max(0.0, 0.5 - 0.1 * abs(length - mid))
    return 0.0


def _solve_for_quota(
    candidates: list[dict[str, Any]],
    letter_positions: list[dict[str, list[int]]],
    min_per_topic: int,
    min_headline_answers: int,
    max_names: int | None,
    target_topics: dict[str, int] | None,
    max_topic_swaps: int | None,
    target_mix: dict[str, int] | None,
    max_mix_swaps: int | None,
    preferred_range: tuple[int, int],
    rng: random.Random,
    deadline: float,
    restarts: int = 120,
    max_nodes_per_restart: int = 450,
) -> tuple[list[str], list[_Placement], int] | None:
    n_cands = len(candidates)
    best_solution: tuple[list[str], list[_Placement], int, tuple[int, int, int, int]] | None = None
    first_solution_restart: int | None = None
    effective_deadline = deadline

    all_starts: list[tuple[float, _Placement]] = []
    for idx, cand in enumerate(candidates):
        word = cand["answer"]
        w_len = len(word)
        common_bonus = 2.5 if not _is_name_cand(cand) else 0.0
        mix_bonus = 1.5 if (target_mix is not None and target_mix.get(_cand_diff(cand), 0) > 0) else 0.0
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
                        _length_score(w_len, preferred_range)
                        + common_bonus
                        + mix_bonus
                        - 0.35 * dist
                        + rng.random() * 2.0
                    )
                    all_starts.append((score, _Placement(idx, direction, r0, c0, 0)))

    if not all_starts:
        return None
    all_starts.sort(key=lambda item: item[0], reverse=True)

    starts_by_cand: dict[int, list[_Placement]] = {}
    for _, placement in all_starts:
        starts_by_cand.setdefault(placement.cand_idx, []).append(placement)
    cand_order = sorted(
        starts_by_cand.keys(),
        key=lambda cid: (0 if not _is_name_cand(candidates[cid]) else 1, rng.random()),
    )

    ordered_starts: list[_Placement] = []
    depth_idx = 0
    while len(ordered_starts) < restarts:
        added = False
        for cid in cand_order:
            lst = starts_by_cand[cid]
            if depth_idx < len(lst):
                ordered_starts.append(lst[depth_idx])
                added = True
                if len(ordered_starts) >= restarts:
                    break
        if not added:
            break
        depth_idx += 1

    for restart_idx, first_move in enumerate(ordered_starts):
        if time.monotonic() >= effective_deadline:
            break
        if first_solution_restart is not None and (restart_idx - first_solution_restart) >= 16:
            break

        board = [["#" for _ in range(GRID_SIZE)] for _ in range(GRID_SIZE)]
        dir_mask = [[0 for _ in range(GRID_SIZE)] for _ in range(GRID_SIZE)]
        used = [False] * n_cands
        placed: list[_Placement] = []
        topic_counts: dict[str, int] = {t: 0 for t in TOPICS}
        diff_counts: dict[str, int] = {lbl: 0 for lbl in DIFFICULTY_LABELS}
        nodes = 0
        found_in_restart = False

        def dfs(hl_count: int, name_count: int) -> None:
            nonlocal nodes, best_solution, found_in_restart, first_solution_restart, effective_deadline
            if found_in_restart or time.monotonic() >= effective_deadline or nodes >= max_nodes_per_restart:
                return
            nodes += 1

            depth = len(placed)
            if depth == TARGET_WORDS:
                if max_names is not None and name_count > max_names:
                    return
                if any(topic_counts.get(t, 0) < min_per_topic for t in TOPICS):
                    return
                if hl_count < min_headline_answers:
                    return
                t_swaps = _count_swaps(topic_counts, target_topics, TOPICS) if target_topics is not None else 0
                if target_topics is not None and max_topic_swaps is not None and t_swaps > max_topic_swaps:
                    return
                swaps_used = _count_swaps(diff_counts, target_mix, DIFFICULTY_LABELS) if target_mix is not None else 0
                if target_mix is not None and max_mix_swaps is not None and swaps_used > max_mix_swaps:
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
                common_count = TARGET_WORDS - name_count
                endpoint_dev = (
                    abs(diff_counts["easy"] - target_mix["easy"])
                    + abs(diff_counts["news_only"] - target_mix["news_only"])
                    if target_mix is not None
                    else 0
                )
                in_pref_len = sum(
                    1
                    for p in placed
                    if preferred_range[0] <= len(candidates[p.cand_idx]["answer"]) <= preferred_range[1]
                )
                found_in_restart = True
                rank_key = (
                    -swaps_used,
                    -t_swaps,
                    -endpoint_dev,
                    total_crossings * 10 + common_count * 4 + in_pref_len * 3,
                )
                if best_solution is None or rank_key > best_solution[3]:
                    best_solution = (grid_rows, list(placed), total_crossings, rank_key)
                if first_solution_restart is None:
                    first_solution_restart = restart_idx
                    effective_deadline = min(effective_deadline, time.monotonic() + 1.5)
                return

            if not _quota_feasible(
                candidates,
                used,
                depth,
                topic_counts,
                hl_count,
                name_count,
                diff_counts,
                min_per_topic,
                min_headline_answers,
                max_names,
                target_topics,
                max_topic_swaps,
                target_mix,
                max_mix_swaps,
            ):
                return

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
                        is_name = _is_name_cand(candidates[idx])
                        if max_names is not None and is_name and name_count >= max_names:
                            continue
                        topic = candidates[idx]["topic"]
                        if (
                            target_topics is not None
                            and max_topic_swaps == 0
                            and topic_counts.get(topic, 0) >= target_topics.get(topic, 0)
                        ):
                            continue
                        lbl = _cand_diff(candidates[idx])
                        if (
                            target_mix is not None
                            and max_mix_swaps == 0
                            and diff_counts[lbl] >= target_mix[lbl]
                        ):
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

                            topic_target = target_topics[topic] if target_topics is not None else min_per_topic
                            topic_deficit = max(0, topic_target - topic_counts.get(topic, 0))
                            diff_deficit = (
                                max(0, target_mix[lbl] - diff_counts[lbl])
                                if target_mix is not None
                                else 0
                            )
                            hl_deficit = (
                                1
                                if (candidates[idx].get("answer_in_headline", False) and hl_count < min_headline_answers)
                                else 0
                            )
                            common_bonus = 3.0 if not is_name else 0.0
                            score = (
                                crossings * 6.0
                                + common_bonus
                                + diff_deficit * 4.0
                                + topic_deficit * 3.5
                                + hl_deficit * 2.5
                                + _length_score(len(word), preferred_range)
                                + rng.random() * 0.7
                            )
                            scored_moves.append(
                                (score, _Placement(idx, direction, r0, c0, crossings))
                            )

            scored_moves.sort(key=lambda item: item[0], reverse=True)
            diversified: list[_Placement] = []
            per_cand_count: dict[int, int] = {}
            for _, move in scored_moves:
                cnt = per_cand_count.get(move.cand_idx, 0)
                if cnt >= 2:
                    continue
                per_cand_count[move.cand_idx] = cnt + 1
                diversified.append(move)
                if len(diversified) >= 14:
                    break

            for move in diversified:
                cand = candidates[move.cand_idx]
                lbl = _cand_diff(cand)
                used[move.cand_idx] = True
                topic_counts[cand["topic"]] = topic_counts.get(cand["topic"], 0) + 1
                diff_counts[lbl] += 1
                placed.append(move)
                undo = _apply_placement(
                    board,
                    dir_mask,
                    cand["answer"],
                    move.direction,
                    move.row,
                    move.col,
                )
                dfs(
                    hl_count + (1 if cand.get("answer_in_headline", False) else 0),
                    name_count + (1 if _is_name_cand(cand) else 0),
                )
                _revert_placement(board, dir_mask, undo)
                placed.pop()
                diff_counts[lbl] -= 1
                topic_counts[cand["topic"]] -= 1
                used[move.cand_idx] = False
                if found_in_restart or time.monotonic() >= effective_deadline or nodes >= max_nodes_per_restart:
                    break

        cand = candidates[first_move.cand_idx]
        lbl = _cand_diff(cand)
        used[first_move.cand_idx] = True
        topic_counts[cand["topic"]] = topic_counts.get(cand["topic"], 0) + 1
        diff_counts[lbl] += 1
        placed.append(first_move)
        undo = _apply_placement(
            board,
            dir_mask,
            cand["answer"],
            first_move.direction,
            first_move.row,
            first_move.col,
        )
        dfs(
            1 if cand.get("answer_in_headline", False) else 0,
            1 if _is_name_cand(cand) else 0,
        )
        _revert_placement(board, dir_mask, undo)

        if best_solution is not None and best_solution[2] >= 10 and (restart_idx - (first_solution_restart or 0)) >= 4:
            break

    if best_solution is None:
        return None
    return best_solution[0], best_solution[1], best_solution[2]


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
    max_names: int | None = 3,
    topic_quota: dict[str, int] | None = None,
    difficulty_mix: dict[str, int] | None = DEFAULT_DIFFICULTY_MIX,
    preferred_length_range: tuple[int, int] | list[int] = (4, 8),
    relax_topic_quota: bool = False,
    seed: int = 42,
    time_limit: float = 15.0,
) -> dict[str, Any]:
    """Build a valid connected 8-word 9x9 crossword grid from `candidates`."""
    if len(candidates) < TARGET_WORDS:
        raise GridBuildError(
            f"Need at least {TARGET_WORDS} candidates to build grid, got {len(candidates)}."
        )

    target_topics = _normalize_target_dict(topic_quota, TOPICS, min_per_topic, "topic_quota")
    target_mix = _normalize_target_dict(difficulty_mix, DIFFICULTY_LABELS, 0, "difficulty_mix")
    pref_range = (int(preferred_length_range[0]), int(preferred_length_range[1]))

    ordered_cands = sorted(candidates, key=lambda c: (c["answer"], c["topic"]))
    letter_positions: list[dict[str, list[int]]] = []
    for cand in ordered_cands:
        pos_map: dict[str, list[int]] = {}
        for idx, ch in enumerate(cand["answer"]):
            pos_map.setdefault(ch, []).append(idx)
        letter_positions.append(pos_map)

    pool_topics = Counter(c["topic"] for c in ordered_cands)
    pool_diff = Counter(_cand_diff(c) for c in ordered_cands)
    pool_headlines = sum(1 for c in ordered_cands if c.get("answer_in_headline", False))
    pool_common = sum(1 for c in ordered_cands if not _is_name_cand(c))
    if max_names is not None and pool_common + max_names < TARGET_WORDS:
        raise GridBuildError(
            f"Cannot satisfy max_names={max_names}: only {pool_common} common words available."
        )

    levels = _build_quota_levels(
        min_per_topic,
        min_headline_answers,
        target_topics,
        target_mix,
        relax_topic_quota=relax_topic_quota,
    )
    overall_start = time.monotonic()

    def _level_possible(
        t_min: int,
        h_min: int,
        t_swaps: int | None,
        m_swaps: int | None,
    ) -> bool:
        if any(pool_topics.get(t, 0) < t_min for t in TOPICS) or pool_headlines < h_min:
            return False
        if max_names is not None:
            non_name_by_topic = Counter(c["topic"] for c in ordered_cands if not _is_name_cand(c))
            required_names_for_topics = sum(max(0, t_min - non_name_by_topic.get(t, 0)) for t in TOPICS)
            if required_names_for_topics > max_names:
                return False
        if target_topics is not None and t_swaps is not None:
            topic_deficit = sum(
                max(0, target_topics[t] - pool_topics.get(t, 0))
                for t in TOPICS
            )
            if topic_deficit > t_swaps:
                return False
        if target_mix is not None and m_swaps is not None:
            forced_deficit = sum(
                max(0, target_mix[lbl] - pool_diff.get(lbl, 0))
                for lbl in DIFFICULTY_LABELS
            )
            if forced_deficit > m_swaps:
                return False
        return True

    feasible_levels = [
        (idx, lvl) for idx, lvl in enumerate(levels) if _level_possible(lvl[0], lvl[1], lvl[2], lvl[3])
    ]
    feasible_total = max(1, len(feasible_levels))
    feasible_seen = 0

    for idx, (t_min, h_min, t_swaps, m_swaps, note) in enumerate(levels):
        if not _level_possible(t_min, h_min, t_swaps, m_swaps):
            continue

        remaining_time = max(0.5, time_limit - (time.monotonic() - overall_start))
        remaining_feasible = max(1, feasible_total - feasible_seen)
        if feasible_seen == 0 and remaining_feasible > 1:
            level_budget = max(2.5, remaining_time * 0.45)
        else:
            level_budget = remaining_time / remaining_feasible
        feasible_seen += 1
        level_deadline = time.monotonic() + max(1.0, level_budget)

        rng = random.Random(seed + idx * 1009)
        solved = _solve_for_quota(
            ordered_cands,
            letter_positions,
            min_per_topic=t_min,
            min_headline_answers=h_min,
            max_names=max_names,
            target_topics=target_topics,
            max_topic_swaps=t_swaps,
            target_mix=target_mix,
            max_mix_swaps=m_swaps,
            preferred_range=pref_range,
            rng=rng,
            deadline=level_deadline,
        )
        if solved is not None:
            grid_rows, placements, crossings = solved
            words = _format_words(grid_rows, placements, ordered_cands)
            name_count = sum(1 for p in placements if _is_name_cand(ordered_cands[p.cand_idx]))
            achieved_topics_counter = Counter(ordered_cands[p.cand_idx]["topic"] for p in placements)
            achieved_topics = {t: achieved_topics_counter.get(t, 0) for t in TOPICS}
            achieved_mix_counter = Counter(_cand_diff(ordered_cands[p.cand_idx]) for p in placements)
            achieved_mix = {lbl: achieved_mix_counter.get(lbl, 0) for lbl in DIFFICULTY_LABELS}

            relaxations: list[str] = []
            if target_topics is not None and achieved_topics != target_topics:
                swaps_t = _count_swaps(achieved_topics, target_topics, TOPICS)
                relaxations.append(
                    f"Relaxed topic quota by {swaps_t} word(s) from {target_topics} to {achieved_topics}"
                )
            if target_mix is not None and achieved_mix != target_mix:
                swaps_m = _count_swaps(achieved_mix, target_mix, DIFFICULTY_LABELS)
                relaxations.append(
                    f"Relaxed difficulty mix by {swaps_m} word(s) from {target_mix} to {achieved_mix}"
                )
            if h_min < min_headline_answers:
                relaxations.append(
                    f"Relaxed headline-answer quota from {min_headline_answers} to {h_min}"
                )
            if t_min < min_per_topic:
                relaxations.append(
                    f"Relaxed topic quota from {min_per_topic} to {t_min} per topic"
                )
            elif note and not relaxations:
                relaxations.append(note)

            return {
                "grid": grid_rows,
                "words": words,
                "crossings": crossings,
                "name_count": name_count,
                "common_count": TARGET_WORDS - name_count,
                "topic_quota_target": target_topics,
                "topic_quota_achieved": achieved_topics,
                "difficulty_mix_target": target_mix,
                "difficulty_mix_achieved": achieved_mix,
                "relaxations": relaxations,
            }

    raise GridBuildError(
        "Failed to find an 8-word connected 9x9 crossword layout respecting topic and name quotas."
    )
