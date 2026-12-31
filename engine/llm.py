"""Official google-genai structured JSON wrapper with rate limiting, backoff, quota tracking, and disk cache."""

from __future__ import annotations

import hashlib
import json
import random
import re
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from google import genai
from google.genai import errors, types
from pydantic import BaseModel

from engine import config


class LLMError(RuntimeError):
    """Base error for LLM operations."""


class DailyQuotaExhaustedError(LLMError):
    """Raised when a model's daily request quota is exhausted."""


_lock = threading.Lock()
_client: genai.Client | None = None
_rpm_windows: dict[str, deque[float]] = defaultdict(deque)
_tpm_windows: dict[str, deque[list[Any]]] = defaultdict(deque)
_call_counts: dict[str, dict[str, int]] = defaultdict(
    lambda: {"api_calls": 0, "cache_hits": 0, "retries": 0, "prompt_tokens": 0, "prompt_token_calls": 0}
)

_DAILY_QUOTA_MARKERS = (
    "perday",
    "per_day",
    "requestsperday",
    "generaterequestsperday",
    "daily",
    "limit: 0",
    '"quotavalue": "0"',
)
_RETRY_SECONDS_RE = re.compile(r"retry\s+in\s+([0-9]+(?:\.[0-9]+)?)\s*s", re.IGNORECASE)


def _quota_day_str() -> str:
    """Return current quota date in America/Los_Angeles (midnight PT reset)."""
    return datetime.now(ZoneInfo(config.QUOTA_TIMEZONE)).date().isoformat()


def _get_client() -> genai.Client:
    global _client
    if _client is not None:
        return _client
    if not config.GEMINI_API_KEY:
        raise LLMError(
            "GEMINI_API_KEY is not set. Add it to .env or your environment before calling Gemini."
        )
    _client = genai.Client(
        api_key=config.GEMINI_API_KEY,
        http_options=types.HttpOptions(
            timeout=60_000,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )
    return _client


def _canonicalize_schema(schema: dict[str, Any] | type[BaseModel] | types.Schema) -> Any:
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        return schema.model_json_schema()
    if hasattr(schema, "model_dump"):
        return schema.model_dump(mode="json", exclude_none=True)
    if isinstance(schema, dict):
        return schema
    raise TypeError(
        f"schema must be a dict, Pydantic BaseModel class, or google.genai.types.Schema; got {type(schema).__name__}"
    )


def _build_cache_key(
    model: str,
    prompt: str,
    schema: Any,
    temperature: float,
    sample_id: str | int | None,
) -> tuple[str, dict[str, Any]]:
    canonical_schema = _canonicalize_schema(schema)
    payload = {
        "model": model,
        "prompt": prompt,
        "schema": canonical_schema,
        "temperature": float(temperature),
        "sample_id": sample_id,
    }
    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    return digest, payload


def _estimate_tokens(prompt: str, canonical_schema: Any) -> int:
    schema_len = len(json.dumps(canonical_schema, separators=(",", ":"), ensure_ascii=False))
    return max(1, (len(prompt) + schema_len) // 3 + 256)


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{threading.get_ident()}.tmp")
    tmp_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    tmp_path.replace(path)


def _load_usage_unlocked() -> dict[str, dict[str, int]]:
    if not config.LLM_USAGE_FILE.exists():
        return {}
    try:
        raw = json.loads(config.LLM_USAGE_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, dict):
        return {}
    return raw


def _reserve_rate_slot(model: str, est_tokens: int) -> list[Any]:
    """Enforce RPD, RPM, and TPM limits and record one request attempt."""
    limits = config.get_model_limits(model)
    today = _quota_day_str()

    while True:
        sleep_seconds = 0.0
        with _lock:
            usage = _load_usage_unlocked()
            day_usage = usage.setdefault(today, {})
            used_today = int(day_usage.get(model, 0))
            if used_today >= limits.rpd:
                raise DailyQuotaExhaustedError(
                    f"Daily quota reached for model '{model}': {used_today}/{limits.rpd} "
                    f"requests used today ({today} {config.QUOTA_TIMEZONE}). "
                    "Stopping to avoid exceeding quota."
                )

            now = time.monotonic()
            rpm_window = _rpm_windows[model]
            while rpm_window and (now - rpm_window[0]) >= 60.0:
                rpm_window.popleft()

            tpm_window = _tpm_windows[model]
            while tpm_window and (now - tpm_window[0][0]) >= 60.0:
                tpm_window.popleft()

            used_tokens = sum(int(entry[1]) for entry in tpm_window)
            rpm_blocked = len(rpm_window) >= limits.rpm
            tpm_blocked = bool(tpm_window) and (used_tokens + est_tokens > limits.tpm)

            if not rpm_blocked and not tpm_blocked:
                rpm_window.append(now)
                tpm_entry: list[Any] = [now, est_tokens]
                tpm_window.append(tpm_entry)
                day_usage[model] = used_today + 1
                _atomic_write_json(config.LLM_USAGE_FILE, usage)
                _call_counts[model]["api_calls"] += 1
                return tpm_entry

            wait_rpm = ((rpm_window[0] + 60.05) - now) if rpm_blocked else 0.0
            wait_tpm = ((tpm_window[0][0] + 60.05) - now) if tpm_blocked else 0.0
            sleep_seconds = max(0.05, wait_rpm, wait_tpm)

        time.sleep(sleep_seconds)


def _extract_usage_dict(response: Any) -> dict[str, int] | None:
    usage_meta = getattr(response, "usage_metadata", None)
    if not usage_meta:
        return None
    prompt_tokens = getattr(usage_meta, "prompt_token_count", None)
    output_tokens = getattr(usage_meta, "candidates_token_count", None)
    total_tokens = getattr(usage_meta, "total_token_count", None)
    out: dict[str, int] = {}
    if isinstance(prompt_tokens, int) and prompt_tokens >= 0:
        out["prompt_tokens"] = prompt_tokens
    if isinstance(output_tokens, int) and output_tokens >= 0:
        out["output_tokens"] = output_tokens
    if isinstance(total_tokens, int) and total_tokens >= 0:
        out["total_tokens"] = total_tokens
    return out or None


def _update_tpm_entry(tpm_entry: list[Any], response: Any) -> None:
    usage = _extract_usage_dict(response)
    if usage and "total_tokens" in usage and usage["total_tokens"] > 0:
        with _lock:
            tpm_entry[1] = usage["total_tokens"]


def _is_daily_quota_error(exc: errors.APIError) -> bool:
    text = f"{getattr(exc, 'status', '')} {getattr(exc, 'message', '')} {exc}".lower()
    return any(marker in text for marker in _DAILY_QUOTA_MARKERS)


def _extract_retry_delay(exc: errors.APIError) -> float | None:
    response = getattr(exc, "response", None)
    if response is not None:
        headers = getattr(response, "headers", None)
        if headers:
            retry_after = headers.get("retry-after") or headers.get("Retry-After")
            if retry_after:
                try:
                    return max(0.0, float(retry_after))
                except ValueError:
                    pass
    match = _RETRY_SECONDS_RE.search(f"{getattr(exc, 'message', '')} {exc}")
    if match:
        try:
            return max(0.0, float(match.group(1)))
        except ValueError:
            pass
    return None


def list_models() -> list[str]:
    """Return sorted Gemini model IDs that support generateContent."""
    client = _get_client()
    models: list[str] = []
    try:
        for model in client.models.list():
            actions = getattr(model, "supported_actions", None)
            if actions is not None and "generateContent" not in actions:
                continue
            name = getattr(model, "name", "") or ""
            model_id = name.removeprefix("models/")
            if model_id:
                models.append(model_id)
    except errors.APIError as exc:
        raise LLMError(
            f"Failed to list Gemini models (code={getattr(exc, 'code', None)}, "
            f"status={getattr(exc, 'status', None)}): {getattr(exc, 'message', None) or exc}"
        ) from exc
    except Exception as exc:
        raise LLMError(f"Network/client error listing Gemini models: {exc}") from exc
    return sorted(set(models))


def get_call_counts() -> dict[str, Any]:
    """Return per-model and total API call, cache hit, retry, and prompt token counts."""
    with _lock:
        by_model = {model: dict(counts) for model, counts in _call_counts.items()}
    total_prompt_tokens = sum(c["prompt_tokens"] for c in by_model.values())
    total_token_calls = sum(c["prompt_token_calls"] for c in by_model.values())
    return {
        "by_model": by_model,
        "total_api_calls": sum(c["api_calls"] for c in by_model.values()),
        "total_cache_hits": sum(c["cache_hits"] for c in by_model.values()),
        "total_retries": sum(c["retries"] for c in by_model.values()),
        "total_prompt_tokens": total_prompt_tokens,
        "avg_prompt_tokens": round(total_prompt_tokens / total_token_calls, 1) if total_token_calls else 0.0,
    }


def get_daily_usage(model: str | None = None) -> dict[str, int] | int:
    """Return persistent request count(s) for the current America/Los_Angeles quota day."""
    today = _quota_day_str()
    with _lock:
        day_usage = dict(_load_usage_unlocked().get(today, {}))
    if model is not None:
        return int(day_usage.get(model, 0))
    return {k: int(v) for k, v in day_usage.items()}


def generate_json(
    prompt: str,
    schema: dict[str, Any] | type[BaseModel] | types.Schema,
    model: str = config.CREATOR_MODEL,
    temperature: float = 0.2,
    sample_id: str | int | None = "default",
    *,
    use_cache: bool = True,
    max_retries: int = 5,
    max_503_retries: int = 2,
    base_backoff: float = 6.0,
    max_backoff: float = 60.0,
) -> dict[str, Any] | list[Any]:
    """Generate JSON matching `schema` using the official google-genai SDK.

    Enforces per-model RPM, TPM, and America/Los_Angeles RPD limits, retries 429
    and 5xx errors with exponential backoff (capping 503 retries at 2 without
    switching models), halts immediately on daily quota exhaustion, and caches
    responses on disk keyed by (model, prompt, schema, temperature, sample_id).
    """
    cache_key, key_payload = _build_cache_key(
        model=model,
        prompt=prompt,
        schema=schema,
        temperature=temperature,
        sample_id=sample_id,
    )
    cache_path = config.LLM_CACHE_DIR / f"{cache_key}.json"

    if use_cache and cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and "result" in cached:
                with _lock:
                    _call_counts[model]["cache_hits"] += 1
                    usage_info = cached.get("usage")
                    if isinstance(usage_info, dict) and isinstance(usage_info.get("prompt_tokens"), int):
                        _call_counts[model]["prompt_tokens"] += usage_info["prompt_tokens"]
                        _call_counts[model]["prompt_token_calls"] += 1
                return cached["result"]
        except (OSError, json.JSONDecodeError):
            pass

    client = _get_client()
    gen_config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=schema,
        temperature=float(temperature),
    )
    est_tokens = _estimate_tokens(prompt, key_payload["schema"])

    last_error: Exception | None = None
    retries_503 = 0
    for attempt in range(max_retries + 1):
        tpm_entry = _reserve_rate_slot(model, est_tokens)
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=gen_config,
            )
            _update_tpm_entry(tpm_entry, response)
            usage_info = _extract_usage_dict(response)
            if usage_info and "prompt_tokens" in usage_info:
                with _lock:
                    _call_counts[model]["prompt_tokens"] += usage_info["prompt_tokens"]
                    _call_counts[model]["prompt_token_calls"] += 1

            parsed_json: Any = None
            raw_text = getattr(response, "text", None)
            if raw_text:
                parsed_json = json.loads(raw_text)
            elif getattr(response, "parsed", None) is not None:
                parsed_obj = response.parsed
                if isinstance(parsed_obj, BaseModel):
                    parsed_json = parsed_obj.model_dump(mode="json")
                else:
                    parsed_json = parsed_obj
            else:
                raise LLMError(f"Model '{model}' returned an empty response.")

            if use_cache:
                cache_record: dict[str, Any] = {
                    "key": key_payload,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "result": parsed_json,
                }
                if usage_info:
                    cache_record["usage"] = usage_info
                _atomic_write_json(cache_path, cache_record)
            return parsed_json

        except errors.APIError as exc:
            last_error = exc
            code = getattr(exc, "code", None)
            status = (getattr(exc, "status", None) or "").upper()
            msg = getattr(exc, "message", None) or str(exc)
            is_429 = code == 429 or status == "RESOURCE_EXHAUSTED"
            is_503 = code == 503 or status == "UNAVAILABLE"
            is_5xx = isinstance(code, int) and 500 <= code < 600

            if is_429 and _is_daily_quota_error(exc):
                raise DailyQuotaExhaustedError(
                    f"Daily quota exhausted for model '{model}': {msg}"
                ) from exc

            if is_503:
                if retries_503 >= max_503_retries or attempt >= max_retries:
                    raise LLMError(
                        f"Model '{model}' returned HTTP 503 UNAVAILABLE after {retries_503} "
                        f"retries ({retries_503 + 1} attempts). Stopping without switching models: {msg}"
                    ) from exc
                retries_503 += 1
            elif not (is_429 or is_5xx) or attempt >= max_retries:
                raise LLMError(
                    f"Gemini API error for model '{model}' (code={code}, status={status}): {msg}"
                ) from exc

            with _lock:
                _call_counts[model]["retries"] += 1

            delay = min(max_backoff, base_backoff * (2**attempt)) + random.uniform(0.0, 0.5)
            hinted = _extract_retry_delay(exc)
            if hinted is not None:
                delay = min(max_backoff, max(delay, hinted))
            time.sleep(delay)

        except json.JSONDecodeError as exc:
            raise LLMError(
                f"Model '{model}' returned invalid JSON despite schema constraint: {exc}"
            ) from exc

        except (TimeoutError, OSError) as exc:
            last_error = exc
            if attempt >= max_retries:
                raise LLMError(
                    f"Network/timeout error calling model '{model}' after {attempt + 1} attempts: {exc}"
                ) from exc
            with _lock:
                _call_counts[model]["retries"] += 1
            delay = min(max_backoff, base_backoff * (2**attempt)) + random.uniform(0.0, 0.5)
            time.sleep(delay)

    raise LLMError(f"Gemini request failed for model '{model}': {last_error}")
