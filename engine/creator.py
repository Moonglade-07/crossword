"""Crossword candidate generation, deterministic validation, and strict editor pass."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Any, Literal

from pydantic import BaseModel, Field

from engine import config, control, llm, news, policy as policy_mod

CANDIDATES_PER_TOPIC = 20
TOPICS = ("sports", "entertainment", "current_affairs")
MAX_CLUE_WORDS = 12
MIN_EDITOR_SCORE = 4
CREATOR_BODY_WORD_LIMIT = 600

_ALPHA_WORD_RE = re.compile(r"[A-Za-z]+")
_RAW_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z'-]*")
_ANSWER_FORMAT_RE = re.compile(r"^[A-Za-z]{3,9}$")
_VOWELS = frozenset("AEIOUY")

_PARTNER_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "in",
        "on",
        "at",
        "by",
        "of",
        "to",
        "for",
        "with",
        "from",
        "and",
        "but",
        "or",
        "as",
        "is",
        "was",
        "are",
        "were",
        "has",
        "have",
        "had",
        "his",
        "her",
        "its",
        "their",
        "this",
        "that",
        "these",
        "those",
        "after",
        "before",
        "when",
        "while",
        "during",
        "says",
        "said",
        "will",
        "would",
        "could",
        "should",
        "new",
        "old",
        "former",
        "first",
        "last",
        "sir",
        "lord",
        "lady",
        "mr",
        "mrs",
        "ms",
        "dr",
    }
)

_TRAILING_BAD_WORDS = frozenset(
    {"a", "an", "the", "of", "in", "to", "for", "with", "by", "on", "at", "from", "and", "or"}
)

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
    answer: str = Field(description="Single word or widely known name, A-Z only, prefer 4-8 uppercase letters")
    clue: str = Field(
        description="Self-contained grammatical crossword clue of at most 12 words defining the answer and tying it to the news"
    )
    article_id: str = Field(description="Exact article_id like A00 from the provided articles")
    word_type: Literal["common", "name"] = Field(
        description="'common' for ordinary English words (objects, events, actions, roles); 'name' for proper names of people or places"
    )


class CandidateBatch(BaseModel):
    candidates: list[RawCandidate]


class EditorReviewItem(BaseModel):
    index: int
    true_to_article: bool = Field(
        description="True only if every claim in the clue is factually accurate per the cited article"
    )
    single_clear_answer: bool = Field(
        description="True only if the clue points unambiguously to this answer without multiple equally valid answers"
    )
    reads_naturally: bool = Field(
        description="True only if the clue is a complete, grammatical crossword definition (never a headline or person's name missing a word)"
    )
    word_type: Literal["common", "name"] = Field(
        description="Verified word_type: 'common' for ordinary English word, 'name' for proper person/place/team/brand name"
    )
    widely_known_name: bool = Field(
        description="If word_type is 'name', true ONLY for widely known people or places (false for obscure/minor people); always true for 'common'"
    )
    fairness: int = Field(ge=1, le=5, description="Fairness score 1-5")
    enjoyment: int = Field(ge=1, le=5, description="Crossword clue enjoyment/craft score 1-5")
    reason: str = Field(description="Brief explanation (<= 15 words)")


class EditorReviewBatch(BaseModel):
    reviews: list[EditorReviewItem]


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


def _is_split_name_clue(answer_upper: str, clue: str, article_text: str) -> bool:
    """Detect clues that continue an adjacent proper-noun pair (e.g. 'Barry in talks...' for ANTHONY)."""
    folded_text = _fold_ascii(article_text)
    tokens = list(_RAW_TOKEN_RE.finditer(folded_text))
    answer_lower = answer_upper.lower()

    partners: set[str] = set()
    for idx, match in enumerate(tokens):
        if match.group(0).lower() != answer_lower:
            continue
        for neighbor_idx in (idx - 1, idx + 1):
            if 0 <= neighbor_idx < len(tokens):
                neighbor_tok = tokens[neighbor_idx].group(0)
                if (
                    len(neighbor_tok) >= 2
                    and neighbor_tok[0].isupper()
                    and neighbor_tok.lower() not in _PARTNER_STOPWORDS
                ):
                    partners.add(neighbor_tok.lower())

    if not partners:
        return False

    clue_words = _ALPHA_WORD_RE.findall(_fold_ascii(clue))
    if not clue_words:
        return False
    return clue_words[0].lower() in partners


def _looks_like_headline_with_blank(clue: str, headline: str, answer_upper: str) -> bool:
    clean_clue = re.sub(r"[^a-z]", "", _fold_ascii(clue).lower())
    headline_without_ans = re.sub(
        rf"(?<![A-Za-z0-9]){re.escape(answer_upper)}(?![A-Za-z0-9])",
        "",
        _fold_ascii(headline),
        flags=re.IGNORECASE,
    )
    clean_headline = re.sub(r"[^a-z]", "", headline_without_ans.lower())
    return bool(clean_clue) and clean_clue == clean_headline


def _infer_body_proper_name(answer_upper: str, body: str, llm_word_type: str) -> str:
    if llm_word_type == "name":
        return "name"
    body_matches = _find_whole_word_matches(body, answer_upper)
    if body_matches and all(tok[0].isupper() for tok in body_matches):
        return "name"
    return "common"


_DIRECTNESS_GUIDANCE: dict[int, str] = {
    1: "Clue directness = 1/5 (INDIRECT): Use clever, lateral, or conceptual crossword definitions without obvious keywords from the story sentence.",
    2: "Clue directness = 2/5 (MODERATELY INDIRECT): Paraphrase conceptually rather than lifting wording from the article.",
    3: "Clue directness = 3/5 (BALANCED): Standard crisp crossword clues tying definition to the news.",
    4: "Clue directness = 4/5 (DIRECT): Use clear, straightforward descriptive phrasing closely tied to the story's concrete details.",
    5: "Clue directness = 5/5 (NEAR PARAPHRASE): Make clues very clear and accessible, closely paraphrasing the article's description while never leaking the answer or its forms.",
}


def _build_topic_generation_prompt(
    topic: str,
    topic_articles: dict[str, dict[str, str]],
    exclude_answers: set[str] | None = None,
    *,
    policy: policy_mod.Policy | None = None,
) -> str:
    pol = policy or policy_mod.default_v0_policy()
    directness = int(pol.clue_directness.get(topic, 3))
    min_len, max_len = pol.preferred_length_range
    headline_target = int(pol.headline_answer_count)
    clue_rules = list(pol.clue_rules)

    article_blocks = [
        f"[ID: {aid}]\nHEADLINE: {art['headline']}\nBODY: {art['body']}"
        for aid, art in topic_articles.items()
    ]
    exclude_clause = ""
    if exclude_answers:
        exclude_clause = (
            "\nDo NOT reuse any of these already-generated answers: "
            + ", ".join(sorted(exclude_answers))
            + ".\n"
        )

    length_pref = f"{min_len}-{max_len}"
    extra_directives: list[str] = []
    if directness != 3:
        extra_directives.append(_DIRECTNESS_GUIDANCE.get(directness, _DIRECTNESS_GUIDANCE[3]))
    if headline_target > 2:
        extra_directives.append(
            f"HEADLINE EMPHASIS: Include at least {min(12, max(6, headline_target * 2))} candidates whose exact answer appears in an article HEADLINE."
        )
    if clue_rules:
        extra_directives.append(
            "ADDITIONAL CLUE RULES:\n" + "\n".join(f"- {rule}" for rule in clue_rules)
        )
    extra_block = ("\n" + "\n".join(extra_directives) + "\n") if extra_directives else ""

    return (
        f"You are writing entries for a high-quality 9x9 daily news crossword puzzle.\n"
        f"Using ONLY the '{topic}' articles below, propose {CANDIDATES_PER_TOPIC} crossword "
        f"candidates spread evenly across the provided articles.\n\n"
        "WORD SELECTION RULES (VERY IMPORTANT):\n"
        "1. STRONGLY PREFER ordinary English words from the story (objects, events, actions, roles, "
        "nouns, concepts like STADIUM, DERBY, CONCERT, MERGER, TARIFF, BRIDGE, ALBUM, RESCUE). "
        "At least 14 of the 20 candidates should have word_type='common'.\n"
        "2. At most 4-6 candidates may have word_type='name', and ONLY for widely known people or "
        "well-known places (never obscure local names, minor reporters, or unknown individuals).\n"
        f"3. answer: A-Z uppercase ONLY, 3-9 letters, STRONGLY PREFER {length_pref} letters. Must be ONE single "
        "word or surname (NO joined phrases like HOUSELORDS, NO acronyms like BBC/NHS/UEFA/CEO).\n"
        "4. The exact answer MUST appear as a standalone whole word in the cited article's HEADLINE or BODY.\n\n"
        "CLUE QUALITY RULES (VERY IMPORTANT):\n"
        "5. Every clue must be a self-contained crossword clue of AT MOST 12 WORDS that clearly defines "
        "what the answer IS and ties it to the news story.\n"
        "6. NEVER write a split-name or fill-in-the-blank clue where the clue continues a person's or "
        "place's name (BAD: 'Barry in talks to become manager' for ANTHONY, or 'Chris did not blow "
        "for a penalty' for KAVANAGH). A name clue must describe who or what it is (GOOD: 'English "
        "football club beaten 2-0 at home by Aston Villa' for CHELSEA).\n"
        "7. NEVER write a headline with one word removed, and NEVER leave a clue grammatically incomplete "
        "or dependent on another clue/article.\n"
        "8. NEVER include the answer, any substring of it, or any inflected/root form of it in the clue.\n"
        "9. All 20 answers in your list must be unique.\n"
        f"{extra_block}"
        f"{exclude_clause}\n"
        f"{topic.upper()} ARTICLES:\n\n"
        + "\n\n---\n\n".join(article_blocks)
    )


def _build_editor_prompt(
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
        f"{idx}. article_id={c['article_id']} | word_type={c['word_type']} | "
        f"answer={c['answer']} | clue={c['clue']}"
        for idx, c in enumerate(candidates)
    ]
    return (
        "You are a strict newspaper crossword editor reviewing candidates 0..N-1 against their cited articles.\n"
        "Be unforgiving. Drop anything weak, obscure, ungrammatical, or unfair.\n\n"
        "For EVERY candidate index 0..N-1, evaluate:\n"
        "- true_to_article: true ONLY if every detail in the clue is factually true according to the cited article.\n"
        "- single_clear_answer: true ONLY if the clue defines this one clear answer rather than being vague or fitting multiple words.\n"
        "- reads_naturally: true ONLY if the clue is a complete, grammatical, self-contained crossword definition (<=12 words). "
        "Set false if it reads like a headline with a word removed, continues a person's/company's first/last name "
        "(e.g. 'Barry in talks...' for ANTHONY or 'Water faces prosecution...' for WESSEX), or feels awkward.\n"
        "- word_type: 'common' for an ordinary English word; 'name' for any proper name of a person, place, team, or brand.\n"
        "- widely_known_name: if word_type is 'name', set false if the person/place is minor or obscure; set true for 'common'.\n"
        "- fairness (1-5): 5 = crisp fair definition solvable from clue + article; <=3 if obscure, clunky, or requires guessing.\n"
        "- enjoyment (1-5): 5 = clever, engaging, idiomatic crossword clue; <=3 if dry headline fragment, trivial, or dull.\n"
        "- reason: short concrete explanation (<=15 words).\n\n"
        "ARTICLES:\n\n"
        + "\n\n---\n\n".join(article_blocks)
        + "\n\nCANDIDATES TO EDIT:\n"
        + "\n".join(cand_lines)
    )


def _validate_candidates_in_code(
    raw_candidates: list[dict[str, Any]],
    articles_by_id: dict[str, dict[str, str]],
    seen_answers: set[str],
) -> tuple[list[dict[str, Any]], Counter[str], list[dict[str, str]]]:
    valid: list[dict[str, Any]] = []
    rejections: Counter[str] = Counter()
    rejection_examples: list[dict[str, str]] = []

    def _reject(reason: str, item: dict[str, Any], topic_hint: str = "") -> None:
        rejections[reason] += 1
        rejection_examples.append(
            {
                "answer": str(item.get("answer", "")).strip() or "<empty>",
                "topic": topic_hint,
                "stage": "code",
                "reason": reason,
                "clue": str(item.get("clue", "")).strip(),
            }
        )

    for item in raw_candidates:
        article_id = str(item.get("article_id", "")).strip()
        article = articles_by_id.get(article_id)
        if article is None:
            _reject("unknown_article_id", item)
            continue

        topic = article["topic"]
        word_type = str(item.get("word_type", "")).strip().lower()
        if word_type not in ("common", "name"):
            _reject("invalid_word_type", item, topic)
            continue

        raw_answer = str(item.get("answer", "")).strip()
        if not _ANSWER_FORMAT_RE.fullmatch(raw_answer):
            _reject("invalid_format_or_length", item, topic)
            continue
        answer = raw_answer.upper()

        if answer in seen_answers:
            _reject("duplicate_answer", item, topic)
            continue

        headline = article["headline"]
        body = article["body"]
        headline_matches = _find_whole_word_matches(headline, answer)
        body_matches = _find_whole_word_matches(body, answer)
        all_matches = headline_matches + body_matches
        if not all_matches:
            _reject("not_whole_word_in_article", item, topic)
            continue

        if _is_acronym_or_non_word(answer, all_matches):
            _reject("acronym_or_non_word", item, topic)
            continue

        clue = " ".join(str(item.get("clue", "")).strip().split())
        clue_words = clue.split()
        if len(clue_words) < 3:
            _reject("clue_too_short", item, topic)
            continue
        if len(clue_words) > MAX_CLUE_WORDS:
            _reject("clue_over_12_words", item, topic)
            continue
        if "___" in clue or "..." in clue or "[blank]" in clue.lower():
            _reject("clue_has_blank", item, topic)
            continue
        last_word = clue_words[-1].rstrip(".!?,;:").lower()
        if last_word in _TRAILING_BAD_WORDS:
            _reject("incomplete_trailing_word", item, topic)
            continue
        if _clue_contains_answer_or_form(clue, answer):
            _reject("clue_contains_answer_or_form", item, topic)
            continue
        if _is_split_name_clue(answer, clue, f"{headline}. {body}"):
            _reject("split_name_or_phrase_clue", item, topic)
            continue
        if _looks_like_headline_with_blank(clue, headline, answer):
            _reject("headline_with_word_removed", item, topic)
            continue

        inferred_type = _infer_body_proper_name(answer, body, word_type)
        seen_answers.add(answer)
        valid.append(
            {
                "answer": answer,
                "clue": clue,
                "article_id": article_id,
                "word_type": inferred_type,
                "topic": topic,
                "title": headline,
                "url": article["url"],
                "published_date": article["published_date"],
                "answer_in_headline": bool(headline_matches),
            }
        )

    return valid, rejections, rejection_examples


def generate_candidates(
    date_str: str,
    articles: list[dict[str, str]] | None = None,
    *,
    batch_index: int = 0,
    exclude_answers: set[str] | None = None,
    policy: policy_mod.Policy | None = None,
) -> dict[str, Any]:
    """Generate per-topic candidates (20 each), validate in code, edit, and control-label."""
    pol = policy_mod.normalize_policy(policy) if policy is not None else policy_mod.default_v0_policy()
    if articles is None:
        articles = news.load_news(date_str)
    if not articles:
        raise ValueError(f"No articles available for {date_str}.")

    # Truncate bodies to first 600 words for creator/editor prompts to save tokens
    # while data/YYYY-MM-DD.json keeps the full body for the player.
    articles_by_id = {
        f"A{idx:02d}": {
            **art,
            "body": " ".join(str(art.get("body", "")).split()[:CREATOR_BODY_WORD_LIMIT]),
        }
        for idx, art in enumerate(articles)
    }
    seen_answers = {ans.upper() for ans in (exclude_answers or set())}

    raw_by_topic: dict[str, int] = {t: 0 for t in TOPICS}
    code_valid_by_topic: dict[str, int] = {t: 0 for t in TOPICS}
    code_valid_all: list[dict[str, Any]] = []
    code_rejections: Counter[str] = Counter()
    all_rejection_examples: list[dict[str, str]] = []

    # Step 1: One call per topic (20 candidates each) using CREATOR_MODEL
    for topic in TOPICS:
        topic_articles = {
            aid: art for aid, art in articles_by_id.items() if art["topic"] == topic
        }
        if not topic_articles:
            continue
        prompt = _build_topic_generation_prompt(
            topic,
            topic_articles,
            exclude_answers=seen_answers if batch_index > 0 else None,
            policy=pol,
        )
        suffix = f"-b{batch_index}" if batch_index > 0 else ""
        resp = llm.generate_json(
            prompt=prompt,
            schema=CandidateBatch,
            model=config.CREATOR_MODEL,
            temperature=0.3 + 0.1 * min(batch_index, 3),
            sample_id=f"candidates-{date_str}-{topic}{suffix}",
        )
        raw_list = resp.get("candidates", []) if isinstance(resp, dict) else []
        raw_by_topic[topic] = len(raw_list)

        valid_topic, rej_counts, rej_examples = _validate_candidates_in_code(
            raw_list, topic_articles, seen_answers
        )
        code_valid_by_topic[topic] = len(valid_topic)
        code_valid_all.extend(valid_topic)
        code_rejections.update(rej_counts)
        all_rejection_examples.extend(rej_examples)

    # Step 2: Single batched strict editor pass using PLAYER_MODEL
    editor_rejections: Counter[str] = Counter()
    final_candidates: list[dict[str, Any]] = []

    if code_valid_all:
        editor_prompt = _build_editor_prompt(code_valid_all, articles_by_id)
        suffix = f"-b{batch_index}" if batch_index > 0 else ""
        ed_resp = llm.generate_json(
            prompt=editor_prompt,
            schema=EditorReviewBatch,
            model=config.PLAYER_MODEL,
            temperature=0.0,
            sample_id=f"editor-{date_str}{suffix}",
        )
        ed_items = ed_resp.get("reviews", []) if isinstance(ed_resp, dict) else []
        by_index = {
            int(item["index"]): item
            for item in ed_items
            if isinstance(item, dict) and "index" in item
        }

        for idx, cand in enumerate(code_valid_all):
            review = by_index.get(idx)
            if review is None:
                editor_rejections["missing_editor_review"] += 1
                all_rejection_examples.append(
                    {
                        "answer": cand["answer"],
                        "topic": cand["topic"],
                        "stage": "editor",
                        "reason": "missing_editor_review",
                        "clue": cand["clue"],
                    }
                )
                continue

            eff_word_type = (
                "name"
                if (cand["word_type"] == "name" or review.get("word_type") == "name")
                else "common"
            )
            fairness = int(review.get("fairness", 0))
            enjoyment = int(review.get("enjoyment", 0))
            editor_note = str(review.get("reason", "")).strip()

            fail_tags: list[str] = []
            if not review.get("true_to_article", False):
                fail_tags.append("false_to_article")
            if not review.get("single_clear_answer", False):
                fail_tags.append("ambiguous")
            if not review.get("reads_naturally", False):
                fail_tags.append("unnatural_clue")
            if eff_word_type == "name" and not review.get("widely_known_name", False):
                fail_tags.append("obscure_name")
            if fairness < MIN_EDITOR_SCORE:
                fail_tags.append(f"fairness={fairness}<{MIN_EDITOR_SCORE}")
            if enjoyment < MIN_EDITOR_SCORE:
                fail_tags.append(f"enjoyment={enjoyment}<{MIN_EDITOR_SCORE}")

            if fail_tags:
                tag_key = "+".join(fail_tags)
                editor_rejections[tag_key] += 1
                detail = f"{tag_key} ({editor_note})" if editor_note else tag_key
                all_rejection_examples.append(
                    {
                        "answer": cand["answer"],
                        "topic": cand["topic"],
                        "stage": "editor",
                        "reason": detail,
                        "clue": cand["clue"],
                    }
                )
                continue

            final_cand = dict(cand)
            final_cand["word_type"] = eff_word_type
            final_cand["fairness"] = fairness
            final_cand["enjoyment"] = enjoyment
            final_cand["directness"] = int(pol.clue_directness.get(cand["topic"], 3))
            final_candidates.append(final_cand)

    final_candidates = control.label_candidates(
        final_candidates,
        date_str=date_str,
        batch_index=batch_index,
    )

    final_by_topic = Counter(c["topic"] for c in final_candidates)
    names_by_topic = Counter(c["topic"] for c in final_candidates if c["word_type"] == "name")
    common_by_topic = Counter(c["topic"] for c in final_candidates if c["word_type"] == "common")
    difficulty_counts = Counter(c.get("difficulty_label", "medium") for c in final_candidates)
    headline_count = sum(1 for c in final_candidates if c["answer_in_headline"])

    code_rej_total = sum(code_rejections.values())
    editor_rej_total = sum(editor_rejections.values())

    print(f"\n[{date_str}] Candidate summary (batch {batch_index}):")
    for topic in TOPICS:
        print(
            f"  - {topic:<15}: generated={raw_by_topic[topic]:>2} -> "
            f"code_valid={code_valid_by_topic[topic]:>2} -> "
            f"editor_approved={final_by_topic.get(topic, 0):>2} "
            f"(common={common_by_topic.get(topic, 0)}, name={names_by_topic.get(topic, 0)})"
        )
    print(
        f"  Totals: {sum(raw_by_topic.values())} generated | "
        f"code-rejected={code_rej_total} {dict(code_rejections)} | "
        f"editor-rejected={editor_rej_total} {dict(editor_rejections)} | "
        f"final={len(final_candidates)} (in_headline={headline_count})"
    )
    if all_rejection_examples:
        print("  Sample rejections (up to 5):")
        for ex in all_rejection_examples[:5]:
            print(
                f"    - {ex['answer']} ({ex['topic'] or 'n/a'}) [{ex['stage']}]: "
                f"{ex['reason']} | clue: {ex['clue']}"
            )

    return {
        "candidates": final_candidates,
        "stats": {
            "raw_by_topic": raw_by_topic,
            "code_valid_by_topic": code_valid_by_topic,
            "final_by_topic": {t: final_by_topic.get(t, 0) for t in TOPICS},
            "common_by_topic": {t: common_by_topic.get(t, 0) for t in TOPICS},
            "names_by_topic": {t: names_by_topic.get(t, 0) for t in TOPICS},
            "raw_count": sum(raw_by_topic.values()),
            "code_rejected": code_rej_total,
            "code_rejection_reasons": dict(code_rejections),
            "editor_rejected": editor_rej_total,
            "editor_rejection_reasons": dict(editor_rejections),
            "rejection_examples": all_rejection_examples,
            "final_count": len(final_candidates),
            "difficulty_labels": {
                lbl: difficulty_counts.get(lbl, 0) for lbl in control.DIFFICULTY_LABELS
            },
            "headline_answers": headline_count,
        },
    }
