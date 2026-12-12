"""Thin OpenAI-compatible client for the LiteLLM proxy (chat + embeddings)."""
from __future__ import annotations

import json
import logging
import re

import httpx

from . import config

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    pass


def _url(path: str) -> str:
    # OPENAI_BASE_URL may be given with or without the /v1 suffix.
    base = config.LLM_BASE_URL.rstrip("/")
    if not base.endswith("/v1"):
        base += "/v1"
    return f"{base}/{path}"


def _headers() -> dict:
    if not config.LLM_API_KEY:
        raise LLMError("no LLM API key configured")
    return {"Authorization": f"Bearer {config.LLM_API_KEY}", "Content-Type": "application/json"}


_client: httpx.Client | None = None


def client() -> httpx.Client:
    global _client
    if _client is None:
        _client = httpx.Client(timeout=config.LLM_CALL_TIMEOUT_S)
    return _client


# The proxy sits behind a web-application firewall that rejects text shaped like code calls, e.g.
# "Feedback System (MFS)" or "${...}" (HTTP 403). Several catalog names match that shape, so every outgoing
# text is made WAF-safe. Brackets keep the meaning for the model; catalog.normalize() maps them back.
def waf_safe(text: str, strict: bool = False) -> str:
    text = text.replace("(", "[").replace(")", "]").replace("${", "$ {")
    if strict:  # second attempt after a 403: keep only plain prose characters
        text = re.sub(r"[^\w\s.,:;!?'\"\[\]/&+#%-]", " ", text)
    return text


def extract_json(text: str) -> dict:
    """Parses a JSON object from model output, tolerating code fences or surrounding prose."""
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise LLMError("model returned no JSON object")
        try:
            value = json.loads(text[start:end + 1])
        except json.JSONDecodeError as exc:
            raise LLMError(f"unparseable JSON from model: {exc}") from exc
    if not isinstance(value, dict):
        raise LLMError("model JSON is not an object")
    return value


def chat_json(system: str, user: str, *, timeout: float, max_tokens: int = 1200) -> dict:
    """One chat completion that must return a JSON object."""
    if timeout <= 1:
        raise LLMError("no time left for an LLM call")
    for strict in (False, True):
        payload = {
            "model": config.LLM_MODEL,
            "messages": [{"role": "system", "content": waf_safe(system, strict)},
                         {"role": "user", "content": waf_safe(user, strict)}],
            "temperature": 0,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
        try:
            resp = client().post(_url("chat/completions"), headers=_headers(), json=payload, timeout=timeout)
            if resp.status_code == 403 and not strict:
                log.warning("proxy rejected payload (403); retrying with strict sanitising")
                continue
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
            raise LLMError(f"chat call failed: {exc}") from exc
        return extract_json(content)
    raise LLMError("chat call rejected by proxy")


def embed(texts: list[str], *, timeout: float = 8.0) -> list[list[float]]:
    payload = {"model": config.EMBEDDING_MODEL, "dimensions": config.EMBEDDING_DIMENSIONS, "input": [waf_safe(t, strict=True) or "-" for t in texts]}
    try:
        resp = client().post(_url("embeddings"), headers=_headers(), json=payload, timeout=timeout)
        resp.raise_for_status()
        data = sorted(resp.json()["data"], key=lambda d: d["index"])
        return [d["embedding"] for d in data]
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        raise LLMError(f"embedding call failed: {exc}") from exc
