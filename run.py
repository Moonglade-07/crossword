"""CLI entrypoint for the crossword engine."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import date

from pydantic import BaseModel

import check_puzzle
from engine import config, creator, grid, llm, news, play, policy, train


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
        print(
            f"  - {label}: {model_id} [{status}] "
            f"(rpm={limits.rpm}, rpd={limits.rpd}, tpm={limits.tpm})"
        )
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


def _cmd_build(date_str: str) -> int:
    try:
        normalized_date = date.fromisoformat(date_str).isoformat()
    except ValueError:
        print(f"ERROR: Invalid date '{date_str}'. Expected YYYY-MM-DD.", file=sys.stderr)
        return 1

    news_path = news.get_news_path(normalized_date)
    if news_path.exists():
        articles = news.load_news(normalized_date)
        print(f"Loaded {len(articles)} cached articles from {news_path}", flush=True)
    else:
        print(f"News file missing for {normalized_date}; fetching from Guardian...", flush=True)
        articles = news.fetch_news(normalized_date)
        print(f"Fetched {len(articles)} articles to {news_path}", flush=True)

    combined_candidates: list[dict] = []
    seen_answers: set[str] = set()
    grid_result: dict | None = None

    for batch_idx in range(3):
        gen_result = creator.generate_candidates(
            normalized_date,
            articles=articles,
            batch_index=batch_idx,
            exclude_answers=seen_answers,
        )
        for cand in gen_result["candidates"]:
            if cand["answer"] not in seen_answers:
                seen_answers.add(cand["answer"])
                combined_candidates.append(cand)

        try:
            grid_result = grid.build_grid(
                combined_candidates,
                min_per_topic=2,
                min_headline_answers=2,
                max_names=3,
                difficulty_mix=grid.DEFAULT_DIFFICULTY_MIX,
                relax_topic_quota=False,
            )
            break
        except grid.GridBuildError as exc:
            if batch_idx == 2:
                raise
            print(
                f"Grid build attempt {batch_idx + 1} failed ({exc}); generating additional candidates...",
                flush=True,
            )

    assert grid_result is not None
    cand_by_answer = {c["answer"]: c for c in combined_candidates}
    word_meta = {
        w["id"]: {
            "label": cand_by_answer[w["answer"]].get("difficulty_label", "medium"),
            "word_type": cand_by_answer[w["answer"]].get("word_type", "common"),
            "answer_in_headline": bool(cand_by_answer[w["answer"]].get("answer_in_headline", False)),
        }
        for w in grid_result["words"]
    }

    puzzle = {
        "puzzle_id": f"build-{normalized_date}",
        "news_date": normalized_date,
        "grid": grid_result["grid"],
        "words": grid_result["words"],
        "plays": [],
        "build_info": {
            "crossings": grid_result["crossings"],
            "name_count": grid_result["name_count"],
            "common_count": grid_result["common_count"],
            "difficulty_mix_target": grid_result["difficulty_mix_target"],
            "difficulty_mix_achieved": grid_result["difficulty_mix_achieved"],
            "relaxations": grid_result["relaxations"],
            "word_meta": word_meta,
        },
    }

    output_path = config.RUNS_BUILD_DIR / f"{normalized_date}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.tmp")
    tmp_path.write_text(json.dumps(puzzle, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(output_path)

    print(
        f"\nSaved puzzle to {output_path} "
        f"(crossings={grid_result['crossings']}, common={grid_result['common_count']}, "
        f"names={grid_result['name_count']}/3, mix={grid_result['difficulty_mix_achieved']})"
    )
    if grid_result["relaxations"]:
        print("Quota relaxations applied:")
        for note in grid_result["relaxations"]:
            print(f"  - {note}")

    print("\nGrid:")
    for row in puzzle["grid"]:
        print("  " + " ".join(row))

    print("\nWords and Clues:")
    for word in puzzle["words"]:
        meta = word_meta[word["id"]]
        hl_tag = "headline" if meta["answer_in_headline"] else "body"
        print(
            f"  {word['id']:>3} | {word['answer']:<9} | {meta['label']:<9} | "
            f"{meta['word_type']:<6} | {hl_tag:<8} | {word['topic']:<15} | "
            f"{word['clue']} [source: {word['source']['title']}]"
        )

    print(f"\nCall counter summary: {llm.get_call_counts()}")
    return 0


def _cmd_play(date_str: str) -> int:
    try:
        normalized_date = date.fromisoformat(date_str).isoformat()
    except ValueError:
        print(f"ERROR: Invalid date '{date_str}'. Expected YYYY-MM-DD.", file=sys.stderr)
        return 1

    build_path = config.RUNS_BUILD_DIR / f"{normalized_date}.json"
    if not build_path.exists():
        print(
            f"ERROR: Built puzzle not found at {build_path}. Run 'python run.py build {normalized_date}' first.",
            file=sys.stderr,
        )
        return 1

    puzzle = json.loads(build_path.read_text(encoding="utf-8"))
    news_path = news.get_news_path(normalized_date)
    if news_path.exists():
        articles = news.load_news(normalized_date)
    else:
        print(f"News file missing for {normalized_date}; fetching from Guardian...", flush=True)
        articles = news.fetch_news(normalized_date)

    played = play.play_puzzle(puzzle, articles=articles, verbose=True)

    output_path = config.RUNS_PLAY_DIR / f"{normalized_date}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.tmp")
    tmp_path.write_text(json.dumps(played, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(output_path)

    counts = llm.get_call_counts()
    print(
        f"\nSaved play results to {output_path}\n"
        f"  player_model     : {played['player_model']}\n"
        f"  player_sha256    : {played['player_sha256']}\n"
        f"  avg_prompt_tokens: {counts['avg_prompt_tokens']}"
    )
    print(f"Call counter summary: {counts}")

    errs = check_puzzle.check(played)
    print(f"\ncheck_puzzle: {'FAIL' if errs else 'PASS'} {output_path}")
    for err in errs:
        print(f"  - {err}")
    return 1 if errs else 0


def _cmd_train() -> int:
    train.run_training(verbose=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="News Crossword Engine CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("check", help="List Gemini models, confirm config, and test JSON calls")

    fetch_parser = subparsers.add_parser("fetch", help="Fetch Guardian articles for YYYY-MM-DD")
    fetch_parser.add_argument("date", help="Date to fetch in YYYY-MM-DD format")

    build_parser_cmd = subparsers.add_parser("build", help="Build a 9x9 crossword for YYYY-MM-DD")
    build_parser_cmd.add_argument("date", help="Date to build in YYYY-MM-DD format")

    play_parser_cmd = subparsers.add_parser("play", help="Play built puzzle for YYYY-MM-DD with all personas")
    play_parser_cmd.add_argument("date", help="Date to play in YYYY-MM-DD format")

    subparsers.add_parser("train", help="Run 5-round self-improvement loop across TRAIN_DATES")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "check":
            return _cmd_check()
        if args.command == "fetch":
            return _cmd_fetch(args.date)
        if args.command == "build":
            return _cmd_build(args.date)
        if args.command == "play":
            return _cmd_play(args.date)
        if args.command == "train":
            return _cmd_train()
    except (llm.LLMError, news.NewsFetchError, grid.GridBuildError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
