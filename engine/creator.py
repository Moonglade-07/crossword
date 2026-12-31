"""Crossword candidate generation, deterministic validation, and batched fact-checking."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Any

from pydantic import BaseModel, Field

from engine import config, llm, news

TARGET_CANDIDATES = 45
TOPICS = ("sports", "entertainment", "current_affairs")

_ALPHA_WORD_RE = re.compile(r"[A-Za-z]+")
_ANSWER_FORMAT_RE = re.compile(r"^[A-Za-z]{3,9}$")
_VOWELS = frozenset("AEIOUY")

_KNOWN_ACRONYMS = frozenset(
    {
        "FIFA",
        "UEFA",
        "NATO",
        "NASA",
        "BAFTA",
        "OPEC",
        "UNESCO",
        "OFCOM",
        "OFGEM",
        "HMRC",
        "UNICEF",
        "BRICS",
        "ASEAN",
        "COVID",
        "INTERPOL",
        "EUROPOL",
        "POTUS",
        "FLOTUS",
        "LGBTQ",
        "SAG",
        "WGA",
        "NFL",
        "NBA",
        "NHL",
        "MLB",
        "UFC",
        "ATP",
        "WTA",
        "VAR",
        "BBC",
        "NHS",
        "ITV",
        "HBO",
        "CNN",
        "CBS",
        "ABC",
        "NBC",
        "GDP",
        "IMF",
        "WTO",
        "WHO",
        "CEO",
        "CFO",
        "CTO",
        "COO",
        "USA",
        "SNP",
        "DUP",
        "PSG",
        "PSV",
        "ECB",
        "BOE",
    }
)

_IRREGULAR_ROOTS = {
    "sing": "sing",
    "sings": "sing",
    "sang": "sing",
    "sung": "sing",
    "singing": "sing",
    "singer": "sing",
    "singers": "sing",
    "win": "win",
    "wins": "win",
    "won": "win",
    "winning": "win",
    "winner": "win",
    "winners": "win",
    "run": "run",
    "runs": "run",
    "ran": "run",
    "running": "run",
    "runner": "run",
    "runners": "run",
    "sell": "sell",
    "sells": "sell",
    "sold": "sell",
    "selling": "sell",
    "seller": "sell",
    "sellers": "sell",
    "buy": "buy",
    "buys": "buy",
    "bought": "buy",
    "buying": "buy",
    "buyer": "buy",
    "buyers": "buy",
    "break": "break",
    "breaks": "break",
    "broke": "break",
    "broken": "break",
    "breaking": "break",
    "write": "write",
    "writes": "write",
    "wrote": "write",
    "written": "write",
    "writing": "write",
    "writer": "write",
    "writers": "write",
    "speak": "speak",
    "speaks": "speak",
    "spoke": "speak",
    "spoken": "speak",
    "speaking": "speak",
    "speaker": "speak",
    "speakers": "speak",
    "drive": "drive",
    "drives": "drive",
    "drove": "drive",
    "driven": "drive",
    "driving": "drive",
    "driver": "drive",
    "drivers": "drive",
    "lead": "lead",
    "leads": "lead",
    "led": "lead",
    "leading": "lead",
    "leader": "lead",
    "leaders": "lead",
    "grow": "grow",
    "grows": "grow",
    "grew": "grow",
    "grown": "grow",
    "growing": "grow",
    "growth": "grow",
    "fall": "fall",
    "falls": "fall",
    "fell": "fall",
    "fallen": "fall",
    "falling": "fall",
    "choose": "choose",
    "chooses": "choose",
    "chose": "choose",
    "chosen": "choose",
    "choice": "choose",
    "steal": "steal",
    "steals": "steal",
    "stole": "steal",
    "stolen": "steal",
    "stealing": "steal",
    "fight": "fight",
    "fights": "fight",
    "fought": "fight",
    "fighting": "fight",
    "fighter": "fight",
    "teach": "teach",
    "teaches": "teach",
    "taught": "teach",
    "teaching": "teach",
    "teacher": "teach",
    "catch": "catch",
    "catches": "catch",
    "caught": "catch",
    "catching": "catch",
    "build": "build",
    "builds": "build",
    "built": "build",
    "building": "build",
    "builder": "build",
    "hold": "hold",
    "holds": "hold",
    "held": "hold",
    "holding": "hold",
    "holder": "hold",
    "lose": "lose",
    "loses": "lose",
    "lost": "lose",
    "losing": "lose",
    "loser": "lose",
    "strike": "strike",
    "strikes": "strike",
    "struck": "strike",
    "striking": "strike",
    "striker": "strike",
    "strikers": "strike",
    "spend": "spend",
    "spends": "spend",
    "spent": "spend",
    "spending": "spend",
    "send": "send",
    "sends": "send",
    "sent": "send",
    "sending": "send",
    "meet": "meet",
    "meets": "meet",
    "met": "meet",
    "meeting": "meet",
    "make": "make",
    "makes": "make",
    "made": "make",
    "making": "make",
    "maker": "make",
    "makers": "make",
    "pay": "pay",
    "pays": "pay",
    "paid": "pay",
    "paying": "pay",
    "payment": "pay",
    "rise": "rise",
    "rises": "rise",
    "rose": "rise",
    "risen": "rise",
    "rising": "rise",
}


class RawCandidate(BaseModel):
    answer: str = Field(description="Single word or surname, A-Z only, 3-9 uppercase letters")
    clue: str = Field(description="Crossword clue grounded in the referenced article")
    article_id: str = Field(description="Exact article_id from the provided articles")


class CandidateBatch(BaseModel):
    candidates: list[RawCandidate]


class FactCheckItem(BaseModel):
    index: int
    supported: bool
    unambiguous: bool
    valid_single_word_or_surname: bool
    reason: str


class FactCheckBatch(BaseModel):
    results: list[FactCheckItem]


def _fold_ascii(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _find_whole_word_matches(text: str, word_upper: str) -> list[str]:
    folded = _fold_ascii(text)
    pattern = re.compile(
        rf"(?<![A-Za-z0-9]){re.escape(word_upper)}(?![A-Za-z0-9])",
        re.IGNORECASE,
    )
    return [m.group(0) for m in pattern.finditer(folded)]


def _contains_whole_word(text: str, word_upper: str) -> bool:
    return bool(_find_whole_word_matches(text, word_upper))


def _stem_word(word: str) -> str:
    w = word.lower()
    if w in _IRREGULAR_ROOTS:
        return _IRREGULAR_ROOTS[w]

    if w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith("ied") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith("ier") and len(w) > 4:
        w = w[:-3] + "y"
    else:
        for suffix in (
            "ation",
            "ments",
            "ment",
            "ness",
            "ings",
            "ing",
            "ers",
            "est",
            "er",
            "ed",
            "es",
            "ly",
            "s",
        ):
            if w.endswith(suffix) and len(w) - len(suffix) >= 3:
                w = w[: -len(suffix)]
                break

    if len(w) >= 4 and w[-1] == w[-2] and w[-1] not in ("s", "l", "f", "z"):
        w = w[:-1]
    if w.endswith("e") and len(w) >= 4:
        w = w[:-1]
    return w


def _clue_contains_answer_or_form(clue: str, answer_upper: str) -> bool:
    answer_lower = answer_upper.lower()
    letters_only = re.sub(r"[^a-z]", "", _fold_ascii(clue).lower())
    if answer_lower in letters_only:
        return True

    answer_stem = _stem_word(answer_lower)
    for token in _ALPHA_WORD_RE.findall(_fold_ascii(clue)):
        token_lower = token.lower()
        if len(token_lower) < 3:
            continue
        if token_lower == answer_lower:
            return True
        if _stem_word(token_lower) == answer_stem:
            return True
    return False


def _is_acronym_or_non_word(answer_upper: str, raw_matches: list[str]) -> bool:
    if not any(ch in _VOWELS for ch in answer_upper):
        return True
    if answer_upper in _KNOWN_ACRONYMS:
        return True
    if raw_matches and all(tok.isupper() for tok in raw_matches):
        return True
    return False


def _build_generation_prompt(articles_by_id: dict[str, dict[str, str]]) -> str:
    article_blocks: list[str] = []
    for aid, art in articles_by_id.items():
        article_blocks.append(
            f"[ID: {aid}] (topic: {art['topic']})\n"
            f"HEADLINE: {art['headline']}\n"
            f"BODY: {art['body']}"
        )
    joined = "\n\n---\n\n".join(article_blocks)
    return (
        f"You are creating candidate entries for a 9x9 daily news crossword puzzle.\n"
        f"Using ONLY the articles below, propose {TARGET_CANDIDATES} crossword candidates "
        f"(about 15 for 'sports', 15 for 'entertainment', and 15 for 'current_affairs'), "
        f"spread across as many different articles as possible.\n\n"
        "STRICT RULES FOR EVERY CANDIDATE:\n"
        "1. answer: 3 to 9 uppercase letters A-Z ONLY. Most answers should be 4 to 7 letters "
        "to make grid intersections easy, with a mix of lengths.\n"
        "2. answer MUST be ONE real English word or a person's/place's proper name/surname "
        "(NO joined multi-word phrases like HOUSELORDS or WORLDCUP, NO acronyms/initialisms "
        "like BBC, NHS, UEFA, FIFA, GDP, CEO, EV, NO codes or abbreviations).\n"
        "3. The exact answer MUST appear as a standalone whole word in the cited article's "
        "HEADLINE or BODY (match exact spelling/plurality, e.g., use BUDGETS if only 'budgets' appears).\n"
        "4. clue: concise, natural, unambiguous crossword clue (5 to 14 words) grounded strictly "
        "in facts from that article. Do NOT include the answer, any substring of it, or any "
        "inflected/root form (e.g., for SINGER, never use 'sing', 'sings', 'singing', or 'singer').\n"
        "5. Every answer in the entire list must be unique.\n"
        "6. article_id MUST match one of the exact IDs like A00, A01, ... shown below.\n\n"
        "ARTICLES:\n\n"
        f"{joined}"
    )


def _build_factcheck_prompt(
    candidates: list[dict[str, Any]],
    articles_by_id: dict[str, dict[str, str]],
) -> str:
    used_ids = sorted({c["article_id"] for c in candidates})
    article_blocks = [
        f"[ID: {aid}] (topic: {articles_by_id[aid]['topic']})\n"
        f"HEADLINE: {articles_by_id[aid]['headline']}\n"
        f"BODY: {articles_by_id[aid]['body']}"
        for aid in used_ids
    ]
    cand_lines = [
        f"{idx}. article_id={c['article_id']} | answer={c['answer']} | clue={c['clue']}"
        for idx, c in enumerate(candidates)
    ]
    return (
        "You are fact-checking crossword clue/answer pairs against their source news articles.\n"
        "Evaluate every candidate index 0..N-1 strictly against ONLY its cited article_id:\n"
        "- supported: true ONLY if the article explicitly supports every detail in the clue "
        "and the answer accurately matches that clue in context.\n"
        "- unambiguous: true ONLY if the clue gives a clear, specific description pointing to "
        "this answer rather than being vague or fitting multiple different words in the article.\n"
        "- valid_single_word_or_surname: true ONLY if answer is one real English word or proper "
        "name/surname (false if it is an acronym, initialism, code, or joined multi-word phrase).\n"
        "- reason: short explanation (<= 12 words).\n\n"
        "ARTICLES:\n\n"
        + "\n\n---\n\n".join(article_blocks)
        + "\n\nCANDIDATES TO CHECK:\n"
        + "\n".join(cand_lines)
    )


def _validate_candidates_in_code(
    raw_candidates: list[dict[str, Any]],
    articles_by_id: dict[str, dict[str, str]],
) -> tuple[list[dict[str, Any]], Counter[str]]:
    valid: list[dict[str, Any]] = []
    rejections: Counter[str] = Counter()
    seen_answers: set[str] = set()

    for item in raw_candidates:
        article_id = str(item.get("article_id", "")).strip()
        article = articles_by_id.get(article_id)
        if article is None:
            rejections["unknown_article_id"] += 1
            continue

        raw_answer = str(item.get("answer", "")).strip()
        if not _ANSWER_FORMAT_RE.fullmatch(raw_answer):
            rejections["invalid_format_or_length"] += 1
            continue
        answer = raw_answer.upper()

        if answer in seen_answers:
            rejections["duplicate_answer"] += 1
            continue

        headline = article["headline"]
        body = article["body"]
        headline_matches = _find_whole_word_matches(headline, answer)
        body_matches = _find_whole_word_matches(body, answer)
        all_matches = headline_matches + body_matches
        if not all_matches:
            rejections["not_whole_word_in_article"] += 1
            continue

        if _is_acronym_or_non_word(answer, all_matches):
            rejections["acronym_or_non_word"] += 1
            continue

        clue = str(item.get("clue", "")).strip()
        if len(clue.split()) < 3:
            rejections["clue_too_short"] += 1
            continue
        if _clue_contains_answer_or_form(clue, answer):
            rejections["clue_contains_answer_or_form"] += 1
            continue

        seen_answers.add(answer)
        valid.append(
            {
                "answer": answer,
                "clue": clue,
                "article_id": article_id,
                "topic": article["topic"],
                "title": article["headline"],
                "url": article["url"],
                "published_date": article["published_date"],
                "answer_in_headline": bool(headline_matches),
            }
        )

    return valid, rejections


def generate_candidates(
    date_str: str,
    articles: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Generate, validate, and fact-check crossword candidates for `date_str`."""
    if articles is None:
        articles = news.load_news(date_str)
    if not articles:
        raise ValueError(f"No articles available for {date_str}.")

    articles_by_id = {f"A{idx:02d}": art for idx, art in enumerate(articles)}

    # Call 1: generate candidates using CREATOR_MODEL (gemini-3.8-flash)
    gen_prompt = _build_generation_prompt(articles_by_id)
    raw_resp = llm.generate_json(
        prompt=gen_prompt,
        schema=CandidateBatch,
        model=config.CREATOR_MODEL,
        temperature=0.3,
        sample_id=f"candidates-{date_str}",
    )
    raw_candidates = raw_resp.get("candidates", []) if isinstance(raw_resp, dict) else []

    code_valid, code_rejections = _validate_candidates_in_code(raw_candidates, articles_by_id)
    code_rejected_total = sum(code_rejections.values())

    # Call 2: batched fact-check using PLAYER_MODEL (gemini-3.5-flash-lite)
    fact_rejections: Counter[str] = Counter()
    final_candidates: list[dict[str, Any]] = []

    if code_valid:
        fc_prompt = _build_factcheck_prompt(code_valid, articles_by_id)
        fc_resp = llm.generate_json(
            prompt=fc_prompt,
            schema=FactCheckBatch,
            model=config.PLAYER_MODEL,
            temperature=0.0,
            sample_id=f"factcheck-{date_str}",
        )
        fc_items = fc_resp.get("results", []) if isinstance(fc_resp, dict) else []
        by_index = {
            int(item["index"]): item
            for item in fc_items
            if isinstance(item, dict) and "index" in item
        }

        for idx, cand in enumerate(code_valid):
            verdict = by_index.get(idx)
            if verdict is None:
                fact_rejections["missing_factcheck_verdict"] += 1
                continue
            reasons = []
            if not verdict.get("supported", False):
                reasons.append("unsupported")
            if not verdict.get("unambiguous", False):
                reasons.append("ambiguous")
            if not verdict.get("valid_single_word_or_surname", False):
                reasons.append("not_single_word_or_surname")
            if reasons:
                fact_rejections["+".join(reasons)] += 1
                continue
            final_candidates.append(cand)

    fact_rejected_total = sum(fact_rejections.values())
    topic_counts = Counter(c["topic"] for c in final_candidates)
    headline_count = sum(1 for c in final_candidates if c["answer_in_headline"])

    print(
        f"[{date_str}] Candidates generated: {len(raw_candidates)} | "
        f"Code-rejected: {code_rejected_total} ({dict(code_rejections)}) | "
        f"Fact-check rejected: {fact_rejected_total} ({dict(fact_rejections)}) | "
        f"Final valid: {len(final_candidates)} "
        f"(topics={ {t: topic_counts.get(t, 0) for t in TOPICS} }, "
        f"in_headline={headline_count})"
    )

    return {
        "candidates": final_candidates,
        "stats": {
            "raw_count": len(raw_candidates),
            "code_rejected": code_rejected_total,
            "code_rejection_reasons": dict(code_rejections),
            "factcheck_rejected": fact_rejected_total,
            "factcheck_rejection_reasons": dict(fact_rejections),
            "final_count": len(final_candidates),
            "topics": {t: topic_counts.get(t, 0) for t in TOPICS},
            "headline_answers": headline_count,
        },
    }
