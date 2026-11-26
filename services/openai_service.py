"""The single server-side gateway to the OpenAI Responses API.

Used by the three optional AI features (image suitability check, result explanation and the
educational assistant). It never classifies anything: the trained TensorFlow models remain the
only source of predictions.

* One lazily created client per process (API key from the environment only).
* Timeouts, and the SDK's own bounded retries with exponential backoff for transient errors.
* Structured outputs: a strict JSON schema is sent and the reply is re-validated with Pydantic;
  raw model text is never trusted.
* `store=False` is sent so responses are not kept for later retrieval through the API. This is
  not a guarantee about the provider's own retention policy.
* Failures become an `AIServiceError` with a short category; payloads, prompts, images and the
  API key are never logged or returned to the browser.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from collections import defaultdict, deque

from pydantic import BaseModel, ValidationError

logger = logging.getLogger(__name__)

FEATURES = ("vision", "explanations", "chat")

# User-facing messages per failure category (no technical detail).
ERROR_MESSAGES = {
    "disabled": "This AI feature is turned off on this server.",
    "not_configured": "This AI feature is not configured on this server.",
    "timeout": "The AI service took too long to respond. Please try again.",
    "rate_limited": "Too many AI requests right now. Please wait a moment and try again.",
    "quota": "The AI service is temporarily unavailable. Please try again later.",
    "connection": "The AI service could not be reached. Please check the connection and try again.",
    "auth": "The AI service is not available because of a configuration problem.",
    "refused": "The AI service could not answer this request.",
    "invalid_response": "The AI service returned an unexpected response. Please try again.",
    "api_error": "The AI service is temporarily unavailable. Please try again later.",
}


def _sdk_installed() -> bool:
    import importlib.util
    return importlib.util.find_spec("openai") is not None


class AIServiceError(Exception):
    """A sanitized failure of an optional AI feature. `category` is safe to log and store."""

    def __init__(self, category: str):
        super().__init__(category)
        self.category = category if category in ERROR_MESSAGES else "api_error"

    @property
    def message(self) -> str:
        return ERROR_MESSAGES[self.category]


def strict_schema(model: type[BaseModel]) -> dict:
    """JSON schema for Structured Outputs: every property required, no extra properties."""
    schema = model.model_json_schema()

    def tighten(node):
        if isinstance(node, dict):
            if node.get("type") == "object" and "properties" in node:
                node["required"] = list(node["properties"])
                node["additionalProperties"] = False
            for value in node.values():
                tighten(value)
        elif isinstance(node, list):
            for value in node:
                tighten(value)

    tighten(schema)
    return schema


class RateLimiter:
    """In-memory sliding windows: per client (minute + hour) and for the whole server (hour)."""

    def __init__(self, per_minute, per_hour, global_per_hour, clock=time.monotonic):
        self.limits = ((60, per_minute), (3600, per_hour))
        self.global_per_hour = global_per_hour
        self._clock = clock
        self._events = defaultdict(deque)
        self._global = deque()
        self._lock = threading.Lock()

    @staticmethod
    def _trim(events, now, window):
        while events and events[0] <= now - window:
            events.popleft()

    def allow(self, key: str) -> bool:
        with self._lock:
            now = self._clock()
            self._trim(self._global, now, 3600)
            if self.global_per_hour > 0 and len(self._global) >= self.global_per_hour:
                return False
            events = self._events[key]
            self._trim(events, now, 3600)
            for window, limit in self.limits:
                if limit > 0 and sum(1 for t in events if t > now - window) >= limit:
                    return False
            events.append(now)
            self._global.append(now)
            if len(self._events) > 5000:  # bound memory: drop idle clients
                for idle in [k for k, v in self._events.items() if not v]:
                    del self._events[idle]
            return True


class OpenAIService:
    def __init__(self, settings, client=None):
        self.settings = settings
        self._client = client  # tests inject a fake; production creates one lazily
        self._client_lock = threading.Lock()
        self.limiter = RateLimiter(settings.get("AI_RATE_LIMIT_PER_MINUTE", 8),
                                   settings.get("AI_RATE_LIMIT_PER_HOUR", 60),
                                   settings.get("AI_GLOBAL_LIMIT_PER_HOUR", 600))

    # ------------------------------------------------------------------ availability
    def unavailable_reason(self, feature: str):
        """None when the feature can be used, otherwise "disabled" or "not_configured"."""
        flag = {"vision": "OPENAI_VISION_ENABLED", "explanations": "OPENAI_EXPLANATIONS_ENABLED",
                "chat": "OPENAI_CHAT_ENABLED"}[feature]
        if not self.settings.get("OPENAI_FEATURES_ENABLED", False) or not self.settings.get(flag, False):
            return "disabled"
        if self._client is None and (not self.settings.get("OPENAI_API_KEY") or not _sdk_installed()):
            return "not_configured"
        return None

    def available(self, feature: str) -> bool:
        return self.unavailable_reason(feature) is None

    def status(self) -> dict:
        return {feature: self.available(feature) for feature in FEATURES}

    def require(self, feature: str, client_key: str | None = None):
        reason = self.unavailable_reason(feature)
        if reason:
            raise AIServiceError(reason)
        if client_key is not None and not self.limiter.allow(f"{feature}:{client_key}"):  # per feature
            logger.warning("AI %s request rate-limited", feature)
            raise AIServiceError("rate_limited")

    @property
    def client(self):
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    from openai import OpenAI
                    self._client = OpenAI(api_key=self.settings["OPENAI_API_KEY"],
                                          timeout=self.settings.get("OPENAI_TIMEOUT_SECONDS", 30),
                                          max_retries=self.settings.get("OPENAI_MAX_RETRIES", 2))
        return self._client

    # ------------------------------------------------------------------ calls
    def _create(self, feature, model, instructions, input_items, text_format=None, max_output_tokens=None):
        params = {"model": model, "instructions": instructions, "input": input_items, "store": False,
                  "max_output_tokens": max_output_tokens or self.settings.get("OPENAI_MAX_OUTPUT_TOKENS", 1600)}
        effort = self.settings.get("OPENAI_REASONING_EFFORT")
        if effort:
            params["reasoning"] = {"effort": effort}
        if text_format is not None:
            params["text"] = {"format": text_format}
        started = time.perf_counter()
        try:
            response = self.client.responses.create(**params)
        except Exception as exc:
            category = self.classify_exception(exc)
            logger.warning("AI %s call failed: %s (%s) after %.0f ms", feature, category,
                           type(exc).__name__, (time.perf_counter() - started) * 1000)
            raise AIServiceError(category) from None
        logger.info("AI %s call completed with %s in %.0f ms", feature, model,
                    (time.perf_counter() - started) * 1000)
        if getattr(response, "status", "completed") not in (None, "completed"):
            logger.warning("AI %s response incomplete: %s", feature, getattr(response, "status", None))
            raise AIServiceError("invalid_response")
        for item in getattr(response, "output", None) or []:
            for part in getattr(item, "content", None) or []:
                if getattr(part, "type", None) == "refusal":
                    raise AIServiceError("refused")
        return response

    def structured(self, feature, model, instructions, input_items, schema_model: type[BaseModel],
                   name: str, max_output_tokens=None) -> BaseModel:
        """Call with a strict JSON schema and return a validated `schema_model` instance."""
        text_format = {"type": "json_schema", "name": name, "schema": strict_schema(schema_model), "strict": True}
        response = self._create(feature, model, instructions, input_items, text_format, max_output_tokens)
        try:
            return schema_model.model_validate(json.loads(response.output_text or ""))
        except (ValueError, TypeError, ValidationError):
            logger.warning("AI %s response failed schema validation", feature)
            raise AIServiceError("invalid_response") from None

    def text(self, feature, model, instructions, input_items, max_output_tokens=None) -> str:
        response = self._create(feature, model, instructions, input_items, None, max_output_tokens)
        text = (getattr(response, "output_text", "") or "").strip()
        if not text:
            raise AIServiceError("invalid_response")
        return text

    @staticmethod
    def classify_exception(exc) -> str:
        try:
            import openai
        except ImportError:  # pragma: no cover - dependency missing
            return "not_configured"
        if isinstance(exc, AIServiceError):
            return exc.category
        if isinstance(exc, openai.APITimeoutError):
            return "timeout"
        if isinstance(exc, openai.RateLimitError):
            return "quota" if getattr(exc, "code", None) == "insufficient_quota" else "rate_limited"
        if isinstance(exc, (openai.AuthenticationError, openai.PermissionDeniedError)):
            return "auth"
        if isinstance(exc, openai.APIConnectionError):
            return "connection"
        if isinstance(exc, openai.OpenAIError):
            return "api_error"
        return "api_error"
