"""Gemini access layer and shared result helpers for THREATX (Member 4).

Responsibilities
- Read configuration from the environment (.env in the project root is optional;
  real environment variables win over the file).
- Create the Gemini client lazily, only when an assessment needs it.
- Call Gemini quickly and safely: thinking switched off by default (much faster),
  retries with backoff, honours Google's "retry in Ns" hints, optional fallback
  models, a total time budget, and an in-memory cache of successful answers.
- Translate every failure into a GeminiError with a `kind`, so callers can
  return the shared "unavailable" / "error" result instead of crashing.
- Shared helpers used by the analysis code (result shape, label normalisation,
  evidence grounding).

Optional .env settings (all have safe defaults)
  GEMINI_API_KEY, GEMINI_MODEL
  GEMINI_FALLBACK_MODELS=model-b,model-c   (tried if the main model is overloaded/out of quota)
  GEMINI_THINKING=off|low|default          (off = fastest, default = off)
  GEMINI_TIMEOUT_SECONDS=60                (per request)
  GEMINI_MAX_ATTEMPTS=3                    (per model)
  GEMINI_TOTAL_BUDGET_SECONDS=90           (stop retrying after this long overall)
  GEMINI_CACHE=1                           (set 0 to disable the answer cache)
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import re
import time
import unicodedata
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable

try:  # python-dotenv is in requirements.txt, but never crash if it is missing
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None

# Same location the original starter used: the .env file in the project root.
_ENV_PATH = Path(__file__).resolve().parents[1] / ".env"

# Used only when GEMINI_MODEL is empty. Put the Flash model you want in .env.
DEFAULT_MODEL = "gemini-2.5-flash"
DEFAULT_TIMEOUT_SECONDS = 60
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_TOTAL_BUDGET_SECONDS = 90
_CACHE_SIZE = 64

_client: Any = None
_client_key: str | None = None
_working_thinking_mode: dict[str, str] = {}
_cache: "OrderedDict[str, dict]" = OrderedDict()


# --------------------------------------------------------------------------
# Errors and configuration
# --------------------------------------------------------------------------
class GeminiError(Exception):
    """A Gemini failure.

    kind: config | auth | quota | blocked | bad_response | network | api | thinking
    """

    def __init__(self, message: str, *, kind: str = "api", retryable: bool = False, retry_after: float | None = None):
        super().__init__(message)
        self.kind = kind
        self.retryable = retryable
        self.retry_after = retry_after


def _int_env(name: str, default: int) -> int:
    try:
        value = int(os.getenv(name, "").strip())
        return value if value > 0 else default
    except ValueError:
        return default


def get_gemini_config() -> dict:
    """Read credentials and model settings from the environment or the root .env file."""
    if load_dotenv is not None:
        load_dotenv(_ENV_PATH)  # override=False: explicit environment variables win
    model = os.getenv("GEMINI_MODEL", "").strip() or DEFAULT_MODEL
    fallbacks = [m.strip() for m in os.getenv("GEMINI_FALLBACK_MODELS", "").split(",") if m.strip() and m.strip() != model]
    thinking = os.getenv("GEMINI_THINKING", "off").strip().lower()
    return {
        "api_key": os.getenv("GEMINI_API_KEY", "").strip(),
        "model": model,
        "fallback_models": fallbacks,
        "thinking": thinking if thinking in ("off", "low", "default") else "off",
        "timeout_seconds": _int_env("GEMINI_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS),
        "max_attempts": _int_env("GEMINI_MAX_ATTEMPTS", DEFAULT_MAX_ATTEMPTS),
        "total_budget_seconds": _int_env("GEMINI_TOTAL_BUDGET_SECONDS", DEFAULT_TOTAL_BUDGET_SECONDS),
        "cache": os.getenv("GEMINI_CACHE", "1").strip() != "0",
    }


def create_client():
    """Create (and cache) the Gemini client. Raises GeminiError(kind='config')."""
    global _client, _client_key
    config = get_gemini_config()
    if not config["api_key"]:
        raise GeminiError(
            "GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.",
            kind="config",
        )
    if _client is not None and _client_key == config["api_key"]:
        return _client
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise GeminiError(
            "The google-genai package is not installed. "
            "Run: python -m pip install -r requirements.txt",
            kind="config",
        ) from exc
    try:
        client = genai.Client(
            api_key=config["api_key"],
            http_options=types.HttpOptions(timeout=config["timeout_seconds"] * 1000),
        )
    except Exception:  # older SDKs: fall back to the default HTTP options
        client = genai.Client(api_key=config["api_key"])
    _client, _client_key = client, config["api_key"]
    return client


# --------------------------------------------------------------------------
# Calling Gemini
# --------------------------------------------------------------------------
def _scrub(message: str) -> str:
    """Never let the API key leak into a message that reaches the UI."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if key:
        message = message.replace(key, "[API_KEY]")
    return message[:300]


def _retry_hint(text: str) -> float | None:
    """Google often says 'Please retry in 12.3s'; use that as the wait time."""
    match = re.search(r"retry[^0-9]{0,25}([0-9]+(?:\.[0-9]+)?)\s*s", text, re.IGNORECASE)
    return min(float(match.group(1)), 30.0) if match else None


def _classify(exc: Exception) -> GeminiError:
    if isinstance(exc, GeminiError):
        return exc
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    text = str(exc)
    low = text.lower()
    name = type(exc).__name__.lower()
    if ("api key" in low and ("not valid" in low or "invalid" in low)) or code in (401, 403):
        return GeminiError("Gemini rejected the API key or permissions.", kind="auth")
    if code == 404 or "is not found" in low or "not found for api" in low:
        return GeminiError("Gemini model not found. Check GEMINI_MODEL in your .env file.", kind="config")
    if code == 400 and "think" in low:
        return GeminiError("This model does not accept the thinking setting.", kind="thinking", retryable=True)
    if code == 429 or "resource_exhausted" in low or "quota" in low:
        if "perday" in low.replace(" ", "").replace("_", "") or "per day" in low:
            return GeminiError("The daily Gemini quota for this model is used up.", kind="quota")
        return GeminiError("Gemini rate limit reached.", kind="quota", retryable=True, retry_after=_retry_hint(text))
    if isinstance(code, int) and code >= 500:
        return GeminiError(f"Gemini server error ({code}).", kind="api", retryable=True, retry_after=_retry_hint(text))
    if (
        isinstance(exc, (TimeoutError, ConnectionError))
        or "timeout" in name
        or "connect" in name
        or "timed out" in low
    ):
        return GeminiError("Could not reach Gemini (network/timeout).", kind="network", retryable=True)
    return GeminiError(_scrub(f"Gemini request failed: {type(exc).__name__}: {exc}"), kind="api")


def parse_json_object(text: str) -> dict:
    """Parse a JSON object from model output, tolerating markdown fences/prose."""
    text = (text or "").strip()
    if not text:
        raise GeminiError("Gemini returned an empty response.", kind="bad_response", retryable=True)
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    candidates = [text]
    start, end = text.find("{"), text.rfind("}")
    if 0 <= start < end:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(data, dict):
            return data
    raise GeminiError("Gemini returned text that is not a JSON object.", kind="bad_response", retryable=True)


def _response_text(response: Any) -> str:
    text = getattr(response, "text", None)
    if text:
        return text
    feedback = getattr(response, "prompt_feedback", None)
    block = getattr(feedback, "block_reason", None)
    if block:
        raise GeminiError(f"Gemini blocked the request ({block}).", kind="blocked")
    candidates = getattr(response, "candidates", None) or []
    reason = getattr(candidates[0], "finish_reason", None) if candidates else None
    reason_text = str(reason or "").upper()
    if "SAFETY" in reason_text or "PROHIBITED" in reason_text or "BLOCK" in reason_text:
        raise GeminiError(f"Gemini blocked the response ({reason}).", kind="blocked")
    raise GeminiError("Gemini returned no text.", kind="bad_response", retryable=True)


def _thinking_config(types: Any, mode: str):
    """Build the 'think less' setting. Returns None when not supported by this SDK."""
    try:
        if mode == "off":
            return types.ThinkingConfig(thinking_budget=0)
        if mode == "low":
            return types.ThinkingConfig(thinking_level="low")
    except Exception:
        return None
    return None


def _build_gen_config(types: Any, system_instruction: str, temperature: float, max_output_tokens: int, mode: str):
    kwargs: dict[str, Any] = dict(
        system_instruction=system_instruction,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        response_mime_type="application/json",
    )
    thinking = _thinking_config(types, mode)
    if thinking is not None:
        kwargs["thinking_config"] = thinking
    return types.GenerateContentConfig(**kwargs)


def _cache_key(model: str, system_instruction: str, user_prompt: str, temperature: float) -> str:
    raw = json.dumps([model, system_instruction, user_prompt, temperature], ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def generate_json(
    system_instruction: str,
    user_prompt: str,
    *,
    temperature: float = 0.1,
    max_output_tokens: int = 4096,
) -> dict:
    """Send a prompt to Gemini and return the reply as a dict. Raises GeminiError."""
    config = get_gemini_config()
    key = _cache_key(config["model"], system_instruction, user_prompt, temperature)
    if config["cache"] and key in _cache:
        _cache.move_to_end(key)
        return copy.deepcopy(_cache[key])

    client = create_client()
    from google.genai import types

    deadline = time.monotonic() + config["total_budget_seconds"]
    models = [config["model"]] + config["fallback_models"]
    modes_by_setting = {"off": ["off", "low", "default"], "low": ["low", "default"], "default": ["default"]}
    last: GeminiError | None = None

    for model in models:
        modes = modes_by_setting[config["thinking"]]
        remembered = _working_thinking_mode.get(model)
        mode_index = modes.index(remembered) if remembered in modes else 0
        attempt = 0
        while attempt < config["max_attempts"]:
            attempt += 1
            mode = modes[mode_index]
            try:
                gen_config = _build_gen_config(types, system_instruction, temperature, max_output_tokens, mode)
                response = client.models.generate_content(model=model, contents=user_prompt, config=gen_config)
                result = parse_json_object(_response_text(response))
                _working_thinking_mode[model] = mode
                if config["cache"]:
                    _cache[key] = copy.deepcopy(result)
                    while len(_cache) > _CACHE_SIZE:
                        _cache.popitem(last=False)
                return result
            except Exception as exc:  # classified below; never crash the app
                last = _classify(exc)
            if last.kind in ("auth", "blocked"):
                raise last  # the same problem would hit every model
            if last.kind == "thinking" and mode_index + 1 < len(modes):
                mode_index += 1  # try the next, more compatible thinking setting
                attempt -= 1  # this was a setting problem, not a real attempt
                continue
            if not last.retryable:
                break  # go to the next model (e.g. daily quota used up on this one)
            wait = last.retry_after if last.retry_after else min(2**attempt, 8) + random.random()
            if attempt >= config["max_attempts"] or time.monotonic() + wait > deadline:
                break
            time.sleep(wait)
        if time.monotonic() >= deadline:
            break
    raise last  # type: ignore[misc]


# --------------------------------------------------------------------------
# Shared result helpers (contract: status, predicted_label, evidence,
# explanation, limitations -- extra keys are additive)
# --------------------------------------------------------------------------
def make_result(
    status: str,
    label: str | None = None,
    evidence: list[str] | None = None,
    explanation: str | None = None,
    limitations: list[str] | None = None,
    **extra: Any,
) -> dict:
    result = {
        "status": status,
        "predicted_label": label,
        "evidence": evidence or [],
        "explanation": explanation,
        "limitations": limitations or [],
    }
    result.update(extra)
    return result


def unavailable_result(reason: str, **extra: Any) -> dict:
    return make_result("unavailable", limitations=[reason], **extra)


def unknown_result(reason: str, **extra: Any) -> dict:
    return make_result("unknown", limitations=[reason], **extra)


def error_result(reason: str, **extra: Any) -> dict:
    return make_result("error", limitations=[reason], **extra)


def result_from_gemini_error(exc: GeminiError, **extra: Any) -> dict:
    """config/auth/quota mean the stage cannot run; anything else is a failure."""
    message = _scrub(str(exc))
    if exc.kind in ("config", "auth", "quota"):
        return unavailable_result(message, **extra)
    return error_result(message, **extra)


# --------------------------------------------------------------------------
# Output validation helpers
# --------------------------------------------------------------------------
_QUOTE_FIX = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-"})


def norm_match(text: Any) -> str:
    """Normalise text for tolerant substring matching."""
    value = unicodedata.normalize("NFKC", str(text)).translate(_QUOTE_FIX).lower()
    return re.sub(r"\s+", " ", value).strip()


def quote_is_grounded(quote: Any, normalised_sources: Iterable[str]) -> bool:
    """True if a quoted span really occurs in the input (ellipsis-tolerant)."""
    sources = list(normalised_sources)
    cleaned = norm_match(quote).strip(" .\"'")
    if len(cleaned) < 4:
        return False
    fragments = [part.strip(" .\"'") for part in re.split(r"\.\.\.|\u2026", cleaned) if part.strip(" .\"'")]
    if not fragments:
        return False
    return all(any(fragment in source for source in sources) for fragment in fragments)


def normalize_label(raw: Any, allowed: tuple[str, ...], aliases: dict[str, str]) -> str | None:
    """Return an allowed label, 'unknown', or None if unrecognisable."""
    value = re.sub(r"[\s\-]+", "_", str(raw or "").strip().lower())
    if value in allowed:
        return value
    if value in aliases:
        return aliases[value]
    if value in ("unknown", "uncertain", "unclear", "insufficient_data", "inconclusive", "none", "null", ""):
        return "unknown"
    return None


def clean_str_list(value: Any, max_items: int = 10, max_len: int = 300) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    seen, out = set(), []
    for item in value:
        text = re.sub(r"\s+", " ", str(item)).strip()
        if text and text.lower() not in seen:
            seen.add(text.lower())
            out.append(text[:max_len])
        if len(out) >= max_items:
            break
    return out


def clean_text(value: Any, max_len: int = 1200) -> str:
    return re.sub(r"[ \t]+", " ", str(value or "")).strip()[:max_len]


def clean_severity(value: Any) -> str:
    value = str(value or "").strip().lower()
    return value if value in ("low", "medium", "high") else "medium"


def clean_category(value: Any, allowed: tuple[str, ...]) -> str:
    value = re.sub(r"[\s\-]+", "_", str(value or "").strip().lower())
    return value if value in allowed else "other"
