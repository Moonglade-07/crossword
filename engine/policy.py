"""Tunable creator policy schema, validation, clamping, and versioned JSON storage."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from engine import config

TOPICS = ("sports", "entertainment", "current_affairs")
DIFFICULTY_LABELS = ("easy", "medium", "news_only")
TOTAL_WORDS = 8
MIN_PER_TOPIC = 2
MAX_CLUE_RULES = 8

POLICY_FILE = config.PROJECT_ROOT / "policy.json"
POLICIES_DIR = config.PROJECT_ROOT / "policies"

_CAP_ENTITY_RE = re.compile(r"\b[A-Z][a-zA-Z]{2,}\b")


class PredictedEffect(BaseModel):
    """Predicted direction of change in solved count for each persona."""

    sports_fan: Literal["up", "same", "down"]
    entertainment_fan: Literal["up", "same", "down"]
    current_affairs_fan: Literal["up", "same", "down"]
    summary: str = Field(default="", description="Brief expected outcome (<= 20 words)")


class ProposedChange(BaseModel):
    """One small structured policy change proposed by the reflector."""

    field: Literal[
        "topic_quota",
        "difficulty_mix",
        "headline_answer_count",
        "clue_directness",
        "preferred_length_range",
        "clue_rules",
    ]
    sports_quota: int | None = None
    entertainment_quota: int | None = None
    current_affairs_quota: int | None = None
    easy_count: int | None = None
    medium_count: int | None = None
    news_only_count: int | None = None
    headline_answer_count: int | None = None
    sports_directness: int | None = None
    entertainment_directness: int | None = None
    current_affairs_directness: int | None = None
    min_length: int | None = None
    max_length: int | None = None
    rule_action: Literal["add", "remove"] | None = None
    rule_text: str | None = None
    reason: str = Field(description="Why this change helps (<= 30 words)")
    predicted_effect: PredictedEffect


class Policy(BaseModel):
    """All tunable creator behaviour."""

    version: str = "v0"
    topic_quota: dict[str, int] = Field(
        default_factory=lambda: {"sports": 3, "entertainment": 3, "current_affairs": 2}
    )
    difficulty_mix: dict[str, int] = Field(
        default_factory=lambda: {"easy": 3, "medium": 2, "news_only": 3}
    )
    headline_answer_count: int = 2
    clue_directness: dict[str, int] = Field(
        default_factory=lambda: {"sports": 3, "entertainment": 3, "current_affairs": 3}
    )
    preferred_length_range: list[int] = Field(default_factory=lambda: [4, 8])
    clue_rules: list[str] = Field(default_factory=list)
    parent_version: str | None = None


def default_v0_policy() -> Policy:
    """Return the baseline v0 policy matching Step 4 behaviour."""
    return Policy()


def _rebalance_to_sum(
    values: dict[str, int],
    keys: tuple[str, ...],
    target_sum: int,
    min_val: int,
) -> dict[str, int]:
    """Clamp each entry >= `min_val` and adjust counts step-by-step to sum to `target_sum`."""
    out = {k: max(min_val, int(values.get(k, min_val))) for k in keys}
    while sum(out.values()) > target_sum:
        candidates = [k for k in keys if out[k] > min_val]
        if not candidates:
            break
        pick = max(candidates, key=lambda k: out[k])
        out[pick] -= 1
    while sum(out.values()) < target_sum:
        pick = min(keys, key=lambda k: out[k])
        out[pick] += 1
    return out


def normalize_policy(policy: Policy) -> Policy:
    """Validate and clamp every field of `policy` to legal bounds."""
    topic_quota = _rebalance_to_sum(policy.topic_quota, TOPICS, TOTAL_WORDS, MIN_PER_TOPIC)
    difficulty_mix = _rebalance_to_sum(policy.difficulty_mix, DIFFICULTY_LABELS, TOTAL_WORDS, 0)
    headline_count = max(0, min(TOTAL_WORDS, int(policy.headline_answer_count)))
    directness = {
        t: max(1, min(5, int(policy.clue_directness.get(t, 3))))
        for t in TOPICS
    }

    raw_range = list(policy.preferred_length_range or [4, 8])
    if len(raw_range) < 2:
        raw_range = [4, 8]
    min_len = max(3, min(9, int(raw_range[0])))
    max_len = max(3, min(9, int(raw_range[1])))
    if min_len > max_len:
        min_len, max_len = max_len, min_len

    seen_rules: set[str] = set()
    clean_rules: list[str] = []
    for r in policy.clue_rules:
        txt = " ".join(str(r).strip().split())
        if not txt or len(txt) > 140:
            continue
        low = txt.lower()
        if low in seen_rules:
            continue
        seen_rules.add(low)
        clean_rules.append(txt)
        if len(clean_rules) >= MAX_CLUE_RULES:
            break

    return Policy(
        version=policy.version,
        topic_quota=topic_quota,
        difficulty_mix=difficulty_mix,
        headline_answer_count=headline_count,
        clue_directness=directness,
        preferred_length_range=[min_len, max_len],
        clue_rules=clean_rules,
        parent_version=policy.parent_version,
    )


def save_policy(policy: Policy, path: Path) -> Path:
    """Write normalized `policy` JSON atomically to `path`."""
    norm = normalize_policy(policy)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(norm.model_dump(), indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
    return path


def load_policy(path: Path) -> Policy:
    """Load and normalize a Policy from `path`."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return normalize_policy(Policy.model_validate(raw))


def get_version_path(version: str, policies_dir: Path = POLICIES_DIR) -> Path:
    return policies_dir / f"{version}.json"


def ensure_v0(
    policy_path: Path = POLICY_FILE,
    policies_dir: Path = POLICIES_DIR,
) -> Policy:
    """Ensure policies/v0.json exists and return v0 policy."""
    v0_path = get_version_path("v0", policies_dir)
    if v0_path.exists():
        v0 = load_policy(v0_path)
    else:
        v0 = default_v0_policy()
        save_policy(v0, v0_path)
    if not policy_path.exists():
        save_policy(v0, policy_path)
    return v0


def rule_mentions_forbidden_entity(
    rule_text: str,
    forbidden_terms: set[str] | None = None,
) -> str | None:
    """Return offending term if `rule_text` names specific answers, people, or stories."""
    if not forbidden_terms:
        return None
    rule_lower = rule_text.lower()
    rule_tokens = set(re.findall(r"[a-z]{3,}", rule_lower))
    for term in sorted(forbidden_terms):
        t_low = term.strip().lower()
        if len(t_low) < 3:
            continue
        if t_low in rule_tokens or (len(t_low) >= 4 and re.search(rf"\b{re.escape(t_low)}\b", rule_lower)):
            return term
    return None


def _clamp_step(target: int, current: int, max_delta: int, lo: int, hi: int) -> int:
    clamped_target = max(lo, min(hi, int(target)))
    delta = clamped_target - current
    if abs(delta) > max_delta:
        clamped_target = current + (max_delta if delta > 0 else -max_delta)
    return max(lo, min(hi, clamped_target))


def apply_changes(
    base: Policy,
    changes: list[ProposedChange],
    *,
    new_version: str,
    forbidden_rule_terms: set[str] | None = None,
) -> tuple[Policy, list[dict[str, Any]], list[str]]:
    """Apply and clamp up to 2 proposed changes onto `base`.

    Returns `(updated_policy, applied_records, skipped_notes)`.
    """
    working = base.model_copy(deep=True)
    working.version = new_version
    working.parent_version = base.version

    applied: list[dict[str, Any]] = []
    skipped: list[str] = []

    for change in changes[:2]:
        field = change.field
        before_val = getattr(working, field)
        before_copy = dict(before_val) if isinstance(before_val, dict) else list(before_val) if isinstance(before_val, list) else before_val

        if field == "topic_quota":
            proposed = {
                "sports": change.sports_quota if change.sports_quota is not None else working.topic_quota["sports"],
                "entertainment": change.entertainment_quota if change.entertainment_quota is not None else working.topic_quota["entertainment"],
                "current_affairs": change.current_affairs_quota if change.current_affairs_quota is not None else working.topic_quota["current_affairs"],
            }
            # Clamp single-step shift to at most +-1 per topic before rebalancing sum=8.
            stepped = {
                t: _clamp_step(proposed[t], working.topic_quota[t], 1, MIN_PER_TOPIC, 4)
                for t in TOPICS
            }
            working.topic_quota = _rebalance_to_sum(stepped, TOPICS, TOTAL_WORDS, MIN_PER_TOPIC)

        elif field == "difficulty_mix":
            proposed = {
                "easy": change.easy_count if change.easy_count is not None else working.difficulty_mix["easy"],
                "medium": change.medium_count if change.medium_count is not None else working.difficulty_mix["medium"],
                "news_only": change.news_only_count if change.news_only_count is not None else working.difficulty_mix["news_only"],
            }
            stepped = {
                lbl: _clamp_step(proposed[lbl], working.difficulty_mix[lbl], 2, 0, TOTAL_WORDS)
                for lbl in DIFFICULTY_LABELS
            }
            working.difficulty_mix = _rebalance_to_sum(stepped, DIFFICULTY_LABELS, TOTAL_WORDS, 0)

        elif field == "headline_answer_count":
            if change.headline_answer_count is None:
                skipped.append("Skipped headline_answer_count change with null value")
                continue
            working.headline_answer_count = _clamp_step(
                change.headline_answer_count,
                working.headline_answer_count,
                2,
                0,
                TOTAL_WORDS,
            )

        elif field == "clue_directness":
            proposed_map = {
                "sports": change.sports_directness,
                "entertainment": change.entertainment_directness,
                "current_affairs": change.current_affairs_directness,
            }
            updated_dir = dict(working.clue_directness)
            any_set = False
            for t, val in proposed_map.items():
                if val is not None:
                    any_set = True
                    updated_dir[t] = _clamp_step(val, updated_dir[t], 1, 1, 5)
            if not any_set:
                skipped.append("Skipped clue_directness change with no topic values")
                continue
            working.clue_directness = updated_dir

        elif field == "preferred_length_range":
            cur_min, cur_max = working.preferred_length_range
            new_min = _clamp_step(change.min_length, cur_min, 1, 3, 9) if change.min_length is not None else cur_min
            new_max = _clamp_step(change.max_length, cur_max, 1, 3, 9) if change.max_length is not None else cur_max
            if new_min > new_max:
                new_min, new_max = new_max, new_min
            # Keep span >= 2 so grid packing retains enough flexibility.
            if new_max - new_min < 2:
                if new_max < 9:
                    new_max = min(9, new_min + 2)
                else:
                    new_min = max(3, new_max - 2)
            working.preferred_length_range = [new_min, new_max]

        elif field == "clue_rules":
            action = change.rule_action or "add"
            text = " ".join(str(change.rule_text or "").strip().split())
            if not text:
                skipped.append("Skipped clue_rules change with empty rule_text")
                continue
            if action == "remove":
                lowered = text.lower()
                working.clue_rules = [r for r in working.clue_rules if r.lower() != lowered]
            else:
                if len(text) > 140:
                    skipped.append(f"Rejected clue_rule over 140 chars: {text[:40]}...")
                    continue
                if "http://" in text.lower() or "https://" in text.lower():
                    skipped.append("Rejected clue_rule containing URL")
                    continue
                hit = rule_mentions_forbidden_entity(text, forbidden_rule_terms)
                if hit is not None:
                    skipped.append(f"Rejected clue_rule naming specific entity '{hit}': {text}")
                    continue
                if len(working.clue_rules) >= MAX_CLUE_RULES:
                    skipped.append("Skipped adding clue_rule: already at 8 rules")
                    continue
                if text.lower() not in {r.lower() for r in working.clue_rules}:
                    working.clue_rules.append(text)

        working = normalize_policy(working)
        after_val = getattr(working, field)
        if after_val != before_copy:
            applied.append(
                {
                    "field": field,
                    "before": before_copy,
                    "after": dict(after_val) if isinstance(after_val, dict) else list(after_val) if isinstance(after_val, list) else after_val,
                    "reason": change.reason,
                    "predicted_effect": change.predicted_effect.model_dump(),
                }
            )
        else:
            skipped.append(f"Change to {field} produced no net policy diff after clamping")

    return working, applied, skipped


def compute_policy_diff(old: Policy, new: Policy) -> dict[str, dict[str, Any]]:
    """Compute exact field-level diff between two policies."""
    diff: dict[str, dict[str, Any]] = {}
    for field in (
        "topic_quota",
        "difficulty_mix",
        "headline_answer_count",
        "clue_directness",
        "preferred_length_range",
        "clue_rules",
    ):
        v_old = getattr(old, field)
        v_new = getattr(new, field)
        if v_old != v_new:
            diff[field] = {"from": v_old, "to": v_new}
    return diff
