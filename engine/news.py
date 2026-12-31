"""Guardian Content API news fetcher for daily crossword source articles."""

from __future__ import annotations

import html
import json
import re
from datetime import date
from pathlib import Path
from typing import Any

import requests

from engine import config

GUARDIAN_SEARCH_URL = "https://content.guardianapis.com/search"

TOPIC_SECTIONS: dict[str, tuple[str, ...]] = {
    "sports": ("sport", "football"),
    "entertainment": ("film", "music", "culture", "tv-and-radio"),
    "current_affairs": ("politics", "business", "technology", "world"),
}

MAX_ARTICLES_PER_TOPIC = 8
MIN_BODY_WORDS = 200
MAX_BODY_WORDS = 600

_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")
_API_KEY_PARAM_RE = re.compile(r"(api-key=)[^&\s]+", re.IGNORECASE)
_EXCLUDED_TYPES = {"liveblog", "gallery", "video", "audio", "interactive", "crossword", "picture"}
_EXCLUDED_TAG_IDS = {"tone/minutebyminute", "type/liveblog", "type/gallery"}


class NewsFetchError(RuntimeError):
    """Raised when fetching articles from the Guardian API fails."""


def _sanitize_error(text: str) -> str:
    return _API_KEY_PARAM_RE.sub(r"\1***", text)


def _strip_html_to_plain_text(raw: str) -> str:
    without_tags = _TAG_RE.sub(" ", raw)
    unescaped = html.unescape(without_tags)
    return _WHITESPACE_RE.sub(" ", unescaped).strip()


def _is_excluded_item(item: dict[str, Any], url: str) -> bool:
    item_type = (item.get("type") or "").strip().lower()
    if item_type and item_type != "article":
        return True
    if item_type in _EXCLUDED_TYPES:
        return True

    item_id = (item.get("id") or "").lower()
    url_lower = url.lower()
    if "/live/" in item_id or "/live/" in url_lower:
        return True
    if "/gallery/" in item_id or "/gallery/" in url_lower:
        return True

    for tag in item.get("tags") or []:
        tag_id = (tag.get("id") or "").lower()
        if tag_id in _EXCLUDED_TAG_IDS or tag_id.endswith("/liveblog") or tag_id.endswith("/gallery"):
            return True
    return False


def _parse_article(item: dict[str, Any], requested_date: str, topic: str) -> dict[str, str] | None:
    url = (item.get("webUrl") or "").strip()
    if not url or _is_excluded_item(item, url):
        return None

    published_date = (item.get("webPublicationDate") or "")[:10]
    if published_date != requested_date:
        return None

    fields = item.get("fields") or {}
    headline = (fields.get("headline") or item.get("webTitle") or "").strip()
    headline = _WHITESPACE_RE.sub(" ", html.unescape(headline)).strip()
    if not headline:
        return None

    raw_body_text = fields.get("bodyText") or ""
    if raw_body_text.strip():
        plain_body = _WHITESPACE_RE.sub(" ", html.unescape(raw_body_text)).strip()
    else:
        raw_html = fields.get("body") or ""
        plain_body = _strip_html_to_plain_text(raw_html)

    words = plain_body.split()
    if len(words) < MIN_BODY_WORDS:
        return None

    return {
        "headline": headline,
        "url": url,
        "published_date": published_date,
        "body": " ".join(words[:MAX_BODY_WORDS]),
        "topic": topic,
    }


def _fetch_section_candidates(
    session: requests.Session,
    section: str,
    requested_date: str,
    topic: str,
    max_pages: int = 2,
) -> list[dict[str, str]]:
    candidates: list[dict[str, str]] = []
    for page in range(1, max_pages + 1):
        params = {
            "api-key": config.GUARDIAN_API_KEY,
            "section": section,
            "from-date": requested_date,
            "to-date": requested_date,
            "use-date": "published",
            "type": "article",
            "order-by": "newest",
            "page": page,
            "page-size": 50,
            "show-fields": "headline,bodyText,body",
            "show-tags": "tone,type",
        }
        try:
            resp = session.get(GUARDIAN_SEARCH_URL, params=params, timeout=30)
        except requests.RequestException as exc:
            raise NewsFetchError(
                f"Network error fetching Guardian section '{section}' for {requested_date}: "
                f"{_sanitize_error(str(exc))}"
            ) from exc

        if resp.status_code != 200:
            raise NewsFetchError(
                f"Guardian API returned HTTP {resp.status_code} for section '{section}' "
                f"({requested_date}): {_sanitize_error(resp.text[:300])}"
            )

        try:
            payload = resp.json().get("response", {})
        except ValueError as exc:
            raise NewsFetchError(
                f"Invalid JSON from Guardian API for section '{section}': {exc}"
            ) from exc

        if payload.get("status") != "ok":
            raise NewsFetchError(
                f"Guardian API error for section '{section}': {payload.get('message', payload)}"
            )

        for item in payload.get("results") or []:
            parsed = _parse_article(item, requested_date, topic)
            if parsed is not None:
                candidates.append(parsed)

        total_pages = int(payload.get("pages") or 1)
        if len(candidates) >= MAX_ARTICLES_PER_TOPIC or page >= total_pages:
            break

    return candidates


def _select_spread_across_sections(
    section_lists: list[list[dict[str, str]]],
    limit: int,
    seen_urls: set[str],
) -> list[dict[str, str]]:
    """Round-robin select up to `limit` unique articles across sections."""
    selected: list[dict[str, str]] = []
    indices = [0] * len(section_lists)

    while len(selected) < limit:
        added_any = False
        for idx, items in enumerate(section_lists):
            while indices[idx] < len(items):
                candidate = items[indices[idx]]
                indices[idx] += 1
                url = candidate["url"]
                if url in seen_urls:
                    continue
                seen_urls.add(url)
                selected.append(candidate)
                added_any = True
                break
            if len(selected) >= limit:
                break
        if not added_any:
            break

    return selected


def fetch_news(date_str: str) -> list[dict[str, str]]:
    """Fetch up to 8 Guardian articles per topic for `date_str` and save to data/YYYY-MM-DD.json."""
    # Validate ISO date format
    parsed_date = date.fromisoformat(date_str)
    normalized_date = parsed_date.isoformat()

    if not config.GUARDIAN_API_KEY:
        raise NewsFetchError(
            "GUARDIAN_API_KEY is not set. Add it to .env or your environment before fetching news."
        )

    all_articles: list[dict[str, str]] = []
    seen_urls: set[str] = set()

    with requests.Session() as session:
        for topic, sections in TOPIC_SECTIONS.items():
            section_lists = [
                _fetch_section_candidates(session, section, normalized_date, topic)
                for section in sections
            ]
            chosen = _select_spread_across_sections(
                section_lists,
                limit=MAX_ARTICLES_PER_TOPIC,
                seen_urls=seen_urls,
            )
            all_articles.extend(chosen)

    output_path = get_news_path(normalized_date)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.tmp")
    tmp_path.write_text(
        json.dumps(all_articles, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    tmp_path.replace(output_path)
    return all_articles


def get_news_path(date_str: str) -> Path:
    """Return path to data/YYYY-MM-DD.json."""
    return config.DATA_DIR / f"{date_str}.json"


def load_news(date_str: str) -> list[dict[str, str]]:
    """Load saved articles for `date_str` from data/YYYY-MM-DD.json."""
    path = get_news_path(date_str)
    return json.loads(path.read_text(encoding="utf-8"))
