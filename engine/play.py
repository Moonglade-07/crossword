"""External referee/harness that runs personas against a puzzle without exposing answers."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from engine import config, news, player
from engine.player import PERSONA_LIMITS, PublicPuzzle, PublicWord, format_pattern_with_length

GRID_SIZE = 9
PERSONA_ORDER = ("sports_fan", "entertainment_fan", "current_affairs_fan")
_ALPHA_UPPER_RE = re.compile(r"^[A-Z]+$")


def to_public_puzzle(puzzle: dict[str, Any]) -> PublicPuzzle:
    """Strip answers, grid letters, topics, and source links into a PublicPuzzle."""
    public_words = tuple(
        PublicWord(
            id=str(w["id"]),
            direction=str(w["direction"]),
            row=int(w["row"]),
            col=int(w["col"]),
            length=len(str(w["answer"])),
            clue=str(w["clue"]),
        )
        for w in puzzle["words"]
    )
    return PublicPuzzle(
        puzzle_id=str(puzzle["puzzle_id"]),
        news_date=str(puzzle["news_date"]),
        words=public_words,
    )


def sanitize_articles_for_player(articles: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Strip URLs and unused fields before passing articles to the player."""
    return [
        {
            "headline": str(art.get("headline", "")),
            "body": str(art.get("body", "")),
            "topic": str(art.get("topic", "")),
        }
        for art in articles
    ]


def compute_patterns(
    public_words: tuple[PublicWord, ...],
    solved_board: list[list[str]],
) -> dict[str, str]:
    """Build underscore/letter patterns strictly from already-solved cells."""
    patterns: dict[str, str] = {}
    for w in public_words:
        dr, dc = (0, 1) if w.direction == "across" else (1, 0)
        r0, c0 = w.row - 1, w.col - 1
        chars = []
        for i in range(w.length):
            ch = solved_board[r0 + i * dr][c0 + i * dc]
            chars.append("_" if ch == "#" else ch)
        patterns[w.id] = "".join(chars)
    return patterns


def _reveal_word_on_board(
    word: PublicWord,
    answer: str,
    solved_board: list[list[str]],
) -> None:
    dr, dc = (0, 1) if word.direction == "across" else (1, 0)
    r0, c0 = word.row - 1, word.col - 1
    for i, ch in enumerate(answer):
        solved_board[r0 + i * dr][c0 + i * dc] = ch


def _normalize_guess(raw_guess: str) -> str:
    folded = unicodedata.normalize("NFKD", raw_guess)
    ascii_only = "".join(ch for ch in folded if not unicodedata.combining(ch))
    return ascii_only.strip().upper()


def _validate_guess_against_pattern(guess: str, pattern: str) -> str | None:
    """Return an error reason if non-empty `guess` has wrong length or contradicts `pattern`."""
    if not guess:
        return None
    if not _ALPHA_UPPER_RE.fullmatch(guess):
        return f"guess {guess!r} must contain uppercase A-Z letters only"
    if len(guess) != len(pattern):
        return f"guess {guess!r} has {len(guess)} letters, expected {len(pattern)}"
    for ch_g, ch_p in zip(guess, pattern):
        if ch_p != "_" and ch_g != ch_p:
            return f"guess {guess!r} contradicts known pattern {format_pattern_with_length(pattern, len(pattern))}"
    return None


def play_persona(
    puzzle: dict[str, Any],
    persona: str,
    articles: list[dict[str, Any]],
    *,
    verbose: bool = True,
) -> dict[str, Any]:
    """Play `puzzle` once as `persona` with independent stateless state."""
    if persona not in PERSONA_LIMITS:
        raise ValueError(f"Unknown persona: {persona!r}")

    limit = PERSONA_LIMITS[persona]
    public_puzzle = to_public_puzzle(puzzle)
    player_articles = sanitize_articles_for_player(articles)

    word_by_id: dict[str, PublicWord] = {w.id: w for w in public_puzzle.words}
    answer_by_id: dict[str, str] = {str(w["id"]): str(w["answer"]).upper() for w in puzzle["words"]}

    untried_ids: list[str] = [w.id for w in public_puzzle.words]
    untried_set: set[str] = set(untried_ids)
    solved_board: list[list[str]] = [["#" for _ in range(GRID_SIZE)] for _ in range(GRID_SIZE)]

    attempts: list[dict[str, str]] = []
    attempt_history: list[dict[str, Any]] = []
    solved: set[str] = set()
    streak = 0
    step_idx = 0

    while untried_ids and streak < limit:
        patterns = compute_patterns(public_puzzle.words, solved_board)
        raw_word, raw_guess = player.choose_attempt(
            puzzle=public_puzzle,
            persona=persona,
            articles=player_articles,
            patterns=patterns,
            untried_ids=list(untried_ids),
            attempt_history=list(attempt_history),
            step_index=step_idx,
            is_reask=False,
        )
        chosen_id = raw_word.strip().upper()
        force_miss = False

        if chosen_id not in untried_set:
            reask_msg = (
                f"Your previous word ID {raw_word!r} is invalid or already tried. "
                f"Choose strictly from untried word IDs: {', '.join(untried_ids)}."
            )
            raw_word2, raw_guess2 = player.choose_attempt(
                puzzle=public_puzzle,
                persona=persona,
                articles=player_articles,
                patterns=patterns,
                untried_ids=list(untried_ids),
                attempt_history=list(attempt_history),
                step_index=step_idx,
                is_reask=True,
                extra_instruction=reask_msg,
            )
            chosen_id2 = raw_word2.strip().upper()
            if chosen_id2 in untried_set:
                chosen_id = chosen_id2
                guess = _normalize_guess(raw_guess2)
                if _validate_guess_against_pattern(guess, patterns[chosen_id]) is not None:
                    force_miss = True
            else:
                chosen_id = untried_ids[0]
                guess = ""
                force_miss = True
        else:
            guess = _normalize_guess(raw_guess)
            conflict = _validate_guess_against_pattern(guess, patterns[chosen_id])
            if conflict is not None:
                display_pat = format_pattern_with_length(patterns[chosen_id], len(patterns[chosen_id]))
                reask_msg = (
                    f"Your guess {guess!r} for word {chosen_id} is invalid ({conflict}). "
                    f"Try word {chosen_id} again: match pattern {display_pat} with uppercase A-Z letters, "
                    "or return '' if unsure."
                )
                raw_word2, raw_guess2 = player.choose_attempt(
                    puzzle=public_puzzle,
                    persona=persona,
                    articles=player_articles,
                    patterns=patterns,
                    untried_ids=list(untried_ids),
                    attempt_history=list(attempt_history),
                    step_index=step_idx,
                    is_reask=True,
                    extra_instruction=reask_msg,
                )
                chosen_id2 = raw_word2.strip().upper()
                guess2 = _normalize_guess(raw_guess2)
                if chosen_id2 != chosen_id:
                    guess = ""
                    force_miss = True
                else:
                    guess = guess2
                    if _validate_guess_against_pattern(guess, patterns[chosen_id]) is not None:
                        force_miss = True

        untried_set.remove(chosen_id)
        untried_ids.remove(chosen_id)

        target_answer = answer_by_id[chosen_id]
        is_right = (not force_miss) and (guess == target_answer)
        if is_right:
            solved.add(chosen_id)
            _reveal_word_on_board(word_by_id[chosen_id], target_answer, solved_board)
            streak = 0
        else:
            streak += 1

        attempts.append({"word": chosen_id, "guess": guess})
        attempt_history.append({"word": chosen_id, "guess": guess, "correct": is_right})

        if verbose:
            verdict = "RIGHT" if is_right else "WRONG"
            display_guess = guess if guess else '""'
            print(f"  {persona:<19} | {chosen_id:>3} | {display_guess:<10} | {verdict}", flush=True)

        step_idx += 1

    return {
        "persona": persona,
        "attempts": attempts,
        "gave_up": streak >= limit,
        "words_solved": len(solved),
    }


def play_puzzle(
    puzzle: dict[str, Any],
    articles: list[dict[str, Any]] | None = None,
    *,
    verbose: bool = True,
) -> dict[str, Any]:
    """Play `puzzle` across all three personas and return a complete puzzle-format dict."""
    news_date = str(puzzle["news_date"])
    if articles is None:
        articles = news.load_news(news_date)

    plays: list[dict[str, Any]] = []
    for persona in PERSONA_ORDER:
        if verbose:
            print(f"\nPlaying as {persona} (miss limit={PERSONA_LIMITS[persona]}):", flush=True)
        play_entry = play_persona(puzzle, persona, articles, verbose=verbose)
        if verbose:
            print(
                f"  -> solved={play_entry['words_solved']}/8, gave_up={play_entry['gave_up']}",
                flush=True,
            )
        plays.append(play_entry)

    result: dict[str, Any] = {
        "puzzle_id": puzzle["puzzle_id"],
        "news_date": puzzle["news_date"],
        "grid": puzzle["grid"],
        "words": puzzle["words"],
        "plays": plays,
        "player_model": config.PLAYER_MODEL,
        "player_sha256": player.get_player_sha256(),
    }
    if "build_info" in puzzle:
        result["build_info"] = puzzle["build_info"]
    return result
