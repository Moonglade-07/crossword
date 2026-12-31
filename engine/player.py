"""Frozen crossword player agent receiving only PublicPuzzle and topic-scoped news."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from engine import config, llm

PERSONA_LIMITS: dict[str, int] = {
    "sports_fan": 3,
    "entertainment_fan": 4,
    "current_affairs_fan": 6,
}

PERSONA_TOPICS: dict[str, str] = {
    "sports_fan": "sports",
    "entertainment_fan": "entertainment",
    "current_affairs_fan": "current_affairs",
}

PERSONA_DESCRIPTIONS: dict[str, str] = {
    "sports_fan": (
        "You are a sports fan who reads full articles on sports (cricket, football, "
        "darts, rugby, and other sports) and only skims headlines for other topics."
    ),
    "entertainment_fan": (
        "You are an entertainment fan who reads full articles on film, music, TV, "
        "books, and celebrities, and only skims headlines for other topics."
    ),
    "current_affairs_fan": (
        "You are a current affairs reader who reads full articles on politics, "
        "business, technology, and world news, and only skims headlines for other topics."
    ),
}


@dataclass(frozen=True)
class PublicWord:
    """Public crossword slot exposed to the player (never includes answers or sources)."""

    id: str
    direction: str
    row: int
    col: int
    length: int
    clue: str


@dataclass(frozen=True)
class PublicPuzzle:
    """Public crossword puzzle exposed to the player."""

    puzzle_id: str
    news_date: str
    words: tuple[PublicWord, ...]


class GuessDecision(BaseModel):
    """Structured single-attempt response from the player model."""

    word: str = Field(description="One untried word ID from the puzzle, such as 1A or 3D")
    guess: str = Field(
        description="Uppercase A-Z guess matching word length and known letters, or '' if unsure"
    )


def get_player_sha256() -> str:
    """Return SHA-256 hex digest of this player.py source file (including prompts)."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def _format_news_for_persona(persona: str, articles: list[dict[str, Any]]) -> str:
    own_topic = PERSONA_TOPICS[persona]
    full_sections: list[str] = []
    headline_sections: list[str] = []

    for art in articles:
        topic = str(art.get("topic", "other"))
        headline = str(art.get("headline", "")).strip()
        if topic == own_topic:
            body = str(art.get("body", "")).strip()
            full_sections.append(f"HEADLINE: {headline}\nBODY: {body}")
        else:
            headline_sections.append(f"- [{topic}] {headline}")

    parts = [
        f"FULL ARTICLES ON YOUR TOPIC ({own_topic}):\n"
        + ("\n\n---\n\n".join(full_sections) if full_sections else "(none)"),
        "HEADLINES ONLY FOR OTHER TOPICS:\n"
        + ("\n".join(headline_sections) if headline_sections else "(none)"),
    ]
    return "\n\n".join(parts)


def build_attempt_prompt(
    puzzle: PublicPuzzle,
    persona: str,
    articles: list[dict[str, Any]],
    patterns: dict[str, str],
    untried_ids: list[str],
    attempt_history: list[dict[str, Any]],
    *,
    extra_instruction: str | None = None,
) -> str:
    """Build the stateless prompt for one persona attempt."""
    if persona not in PERSONA_LIMITS:
        raise ValueError(f"Unknown persona: {persona!r}")

    limit = PERSONA_LIMITS[persona]
    untried_set = set(untried_ids)
    untried_lines = []
    for word in puzzle.words:
        if word.id not in untried_set:
            continue
        pattern = patterns.get(word.id, "_" * word.length)
        untried_lines.append(
            f"- {word.id} ({word.direction}, row {word.row}, col {word.col}, "
            f"length {word.length}, pattern {pattern}): {word.clue}"
        )

    history_lines = [
        f"- {item['word']}: {item['guess'] or '<empty>'} -> "
        f"{'RIGHT' if item['correct'] else 'WRONG'}"
        for item in attempt_history
    ]
    history_block = "\n".join(history_lines) if history_lines else "(none yet)"

    news_block = _format_news_for_persona(persona, articles)
    extra_block = f"\nIMPORTANT CORRECTION:\n{extra_instruction}\n" if extra_instruction else ""

    return (
        f"{PERSONA_DESCRIPTIONS[persona]}\n"
        f"You are playing a 9x9 news crossword for {puzzle.news_date}. "
        f"You give up if you miss {limit} times in a row (each wrong or empty guess adds 1 miss; "
        f"a right guess resets consecutive misses to 0).\n\n"
        "RULES:\n"
        "1. Choose ONE untried word ID from UNTRIED CLUES below. Pick the clue you are most "
        "confident you can solve first so its crossing letters help with the remaining words.\n"
        "2. Your guess must be uppercase letters A-Z only (no spaces or punctuation), matching "
        "the word's exact length and every already-revealed letter in its pattern.\n"
        "3. Use the supplied text and everyday knowledge; return \"\" if unsure instead of inventing.\n"
        "4. If no remaining clue looks solvable with confidence, choose any untried word ID and return \"\".\n"
        f"{extra_block}\n"
        "PREVIOUS ATTEMPTS IN THIS PUZZLE:\n"
        f"{history_block}\n\n"
        "UNTRIED CLUES:\n"
        + "\n".join(untried_lines)
        + "\n\nNEWS READING MATERIAL:\n\n"
        + news_block
    )


def choose_attempt(
    puzzle: PublicPuzzle,
    persona: str,
    articles: list[dict[str, Any]],
    patterns: dict[str, str],
    untried_ids: list[str],
    attempt_history: list[dict[str, Any]],
    *,
    step_index: int = 0,
    is_reask: bool = False,
    extra_instruction: str | None = None,
) -> tuple[str, str]:
    """Make one stateless LLM call as `persona` to pick {word, guess}."""
    prompt = build_attempt_prompt(
        puzzle=puzzle,
        persona=persona,
        articles=articles,
        patterns=patterns,
        untried_ids=untried_ids,
        attempt_history=attempt_history,
        extra_instruction=extra_instruction,
    )
    suffix = "-reask" if is_reask else ""
    sample_id = f"play-{puzzle.puzzle_id}-{persona}-s{step_index}{suffix}"
    response = llm.generate_json(
        prompt=prompt,
        schema=GuessDecision,
        model=config.PLAYER_MODEL,
        temperature=0.0,
        sample_id=sample_id,
    )
    if not isinstance(response, dict):
        return "", ""
    return str(response.get("word", "")), str(response.get("guess", ""))
