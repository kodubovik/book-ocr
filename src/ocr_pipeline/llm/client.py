"""The model call: one batch in, the reply text out, over `httpx` (README
decision 35) against an OpenAI-compatible chat-completions endpoint
(decision 32).

Errors are sorted for the evaluator (decision 34):
- `TransientError`: worth retrying. A connection error or an `httpx`
  timeout, HTTP 429, or a 5xx.
- `HttpError`: not worth retrying. Any other 4xx (bad key, wrong model
  name, request too large).
A 2xx reply is always returned as text, even a malformed one: it is an
answer, and the gate decides what it's worth.
"""

import json
import os
from collections import Counter
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field

import httpx

from ocr_pipeline.llm.request import Batch, Judged, L

Call = Callable[[Batch], Awaitable[str]]
Messages = list[dict[str, str]]

# How much of an error response is kept for the report.
MAX_ERROR_TEXT = 500


class TransientError(Exception):
    """A failure that may go away on a retry.

    `reason` is short (`"ConnectError"`, `"HTTP 503"`); `text` is what the
    server said, or `""` when nothing arrived."""

    def __init__(self, reason: str, text: str = "") -> None:
        super().__init__(f"{reason}: {text}" if text else reason)
        self.reason = reason
        self.text = text


class HttpError(Exception):
    """The server refused the request (4xx other than 429). Retrying won't help."""

    def __init__(self, status: int, text: str = "") -> None:
        super().__init__(f"HTTP {status}: {text}" if text else f"HTTP {status}")
        self.status = status
        self.text = text


@dataclass(frozen=True)
class Provider:
    url: str
    model: str
    key_env: str | None  # None: no key needed (local)
    timeout_s: float  # per attempt
    concurrency: int


def local_url() -> str:
    """The Ollama server on the desktop, from LOCAL_LLM_URL."""
    base = os.environ.get("LOCAL_LLM_URL", "http://localhost:11434").rstrip("/")
    return base + "/v1/chat/completions"


def providers() -> dict[str, Provider]:
    """Known providers with their defaults: 5 requests at once for a cloud
    model, 2 for the local GPU (decision 34). The local timeout is long
    because the first call loads the model into the GPU."""
    return {
        "gemini": Provider(
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
            "gemini-3.8-flash",
            "GEMINI_API_KEY",
            120,
            5,
        ),
        "deepseek": Provider(
            "https://api.deepseek.com/chat/completions",
            "deepseek-chat",
            "DEEPSEEK_API_KEY",
            120,
            5,
        ),
        "local": Provider(local_url(), "qwen3:14b", None, 600, 2),
    }


def api_key(provider: Provider) -> str:
    """The key from the provider's environment variable. Ollama ignores the
    key, but the header must be there."""
    if provider.key_env is None:
        return "ollama"
    key = os.environ.get(provider.key_env)
    if not key:
        raise KeyError(f"{provider.key_env} is not set")
    return key


@dataclass
class UsageLog:
    """Tokens the API reported, per batch (keyed by its line ids) and in
    total. Every attempt counts, retries too: each one is billed."""

    by_batch: dict[tuple[tuple[int, int], ...], Counter[str]] = field(
        default_factory=dict
    )

    def add(self, batch: Sequence[Judged], usage: dict[str, int]) -> None:
        key = tuple(line.key for line in batch)
        self.by_batch.setdefault(key, Counter()).update(usage)

    def for_batch(self, batch: Sequence[Judged]) -> dict[str, int]:
        return dict(self.by_batch.get(tuple(line.key for line in batch), {}))

    def total(self) -> dict[str, int]:
        return dict(sum(self.by_batch.values(), Counter()))


def make_call(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    key: str,
    *,
    messages: Callable[[list[L]], Messages],
    usage: UsageLog | None = None,
) -> Callable[[list[L]], Awaitable[str]]:
    """A `call(batch) -> reply text` bound to one endpoint, model and key;
    `messages` builds the prompt for a batch. JSON mode is always on
    (decision 33). With a `usage` log, the tokens of every 2xx reply are
    added to it. The client should have no timeout of its own: the
    evaluator's `asyncio.timeout` is the one that counts."""

    async def call(batch: list[L]) -> str:
        body = {
            "model": model,
            "messages": messages(batch),
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }
        try:
            response = await client.post(
                url, json=body, headers={"Authorization": f"Bearer {key}"}
            )
        except httpx.TransportError as e:  # connection errors and httpx timeouts
            raise TransientError(type(e).__name__) from e
        status = response.status_code
        if status == 429 or status >= 500:
            raise TransientError(f"HTTP {status}", response.text[:MAX_ERROR_TEXT])
        if status >= 400:
            raise HttpError(status, response.text[:MAX_ERROR_TEXT])
        if usage is not None:
            usage.add(batch, reply_usage(response.text))
        return reply_text(response.text)

    return call


def reply_usage(body: str) -> dict[str, int]:
    """The token counts of a chat-completions body (`usage`), e.g.
    `{"prompt_tokens": 1200, "completion_tokens": 300, "total_tokens": 1500}`.
    Only whole-number fields are kept; `{}` when there's no usage."""
    try:
        usage = json.loads(body)["usage"]
    except (ValueError, KeyError, TypeError):
        return {}
    if not isinstance(usage, dict):
        return {}
    return {
        k: v for k, v in usage.items() if isinstance(v, int) and not isinstance(v, bool)
    }


def reply_text(body: str) -> str:
    """The model's message from a chat-completions body. A body that isn't
    the expected shape is returned whole, so the gate rejects it as an
    answer and the report shows what came back."""
    try:
        content = json.loads(body)["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError):
        return body
    return content if isinstance(content, str) else body
