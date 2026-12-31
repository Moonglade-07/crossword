"""CLI entrypoint for the crossword engine."""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from datetime import date

from pydantic import BaseModel

from engine import config, llm, news


class CheckResponse(BaseModel):
    """Schema for the CLI connectivity test call."""

    ok: bool
    model_reply: str


def _cmd_check() -> int:
    print("Listing available Gemini models (supporting generateContent)...", flush=True)
    available = llm.list_models()
    for model_id in available:
        print(f"  - {model_id}")

    configured = [
        ("CREATOR_MODEL", config.CREATOR_MODEL),
        ("PLAYER_MODEL", config.PLAYER_MODEL),
    ]

    print("\nChecking configured models:")
    available_set = set(available)
    missing = False
    for label, model_id in configured:
        exists = model_id in available_set
        status = "FOUND" if exists else "MISSING"
        limits = config.get_model_limits(model_id)
        print(f"  - {label}: {model_id} [{status}] (rpm={limits.rpm}, rpd={limits.rpd})")
        if not exists:
            missing = True

    if missing:
        print("\nERROR: One or more configured models were not found in available Gemini models.")
        return 1

    print("\nRunning small JSON test call on each configured model...", flush=True)
    had_error = False
    for label, model_id in configured:
        try:
            result = llm.generate_json(
                prompt='Reply with JSON setting ok=true and model_reply="ready".',
                schema=CheckResponse,
                model=model_id,
                temperature=0.0,
                sample_id="cli-check",
                use_cache=False,
            )
            print(f"  - {label} ({model_id}): {result}", flush=True)
        except llm.LLMError as exc:
            had_error = True
            print(f"  - {label} ({model_id}): ERROR: {exc}", flush=True)

    print(f"\nCall counter summary: {llm.get_call_counts()}")
    return 1 if had_error else 0


def _cmd_fetch(date_str: str) -> int:
    try:
        normalized_date = date.fromisoformat(date_str).isoformat()
    except ValueError:
        print(f"ERROR: Invalid date '{date_str}'. Expected YYYY-MM-DD.", file=sys.stderr)
        return 1

    articles = news.fetch_news(normalized_date)
    output_path = news.get_news_path(normalized_date)

    by_topic: dict[str, list[dict[str, str]]] = defaultdict(list)
    for article in articles:
        by_topic[article["topic"]].append(article)

    print(f"Saved {len(articles)} articles for {normalized_date} to {output_path}")
    for topic in news.TOPIC_SECTIONS:
        items = by_topic.get(topic, [])
        print(f"\n{topic}: {len(items)} articles")
        for idx, item in enumerate(items[:2], start=1):
            print(f"  {idx}. {item['headline']}")

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="News Crossword Engine CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("check", help="List Gemini models, confirm config, and test JSON calls")

    fetch_parser = subparsers.add_parser("fetch", help="Fetch Guardian articles for YYYY-MM-DD")
    fetch_parser.add_argument("date", help="Date to fetch in YYYY-MM-DD format")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "check":
            return _cmd_check()
        if args.command == "fetch":
            return _cmd_fetch(args.date)
    except (llm.LLMError, news.NewsFetchError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
