"""The httpx call and how it sorts errors (README decisions 34 and 35)."""

import asyncio
import json

import httpx
import pytest

from ocr_pipeline.llm.client import HttpError, TransientError, make_call, reply_text
from ocr_pipeline.llm.request import LineToJudge

URL = "https://llm.test/v1/chat/completions"
BATCH = [LineToJudge(5, 10, "137")]
ANSWER = '{"verdicts":[{"spread_number":5,"line_number":10,"verdict":"noise"}]}'


def _completion(content: object) -> dict[str, object]:
    return {"choices": [{"message": {"role": "assistant", "content": content}}]}


def _call(handler: httpx.MockTransport) -> str:
    async def go() -> str:
        async with httpx.AsyncClient(transport=handler) as client:
            return await make_call(client, URL, "test-model", "secret")(BATCH)

    return asyncio.run(go())


def _respond(status: int, body: object) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if isinstance(body, str):
            return httpx.Response(status, text=body)
        return httpx.Response(status, json=body)

    return httpx.MockTransport(handler)


def test_the_request_uses_json_mode_the_model_and_the_key() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=_completion(ANSWER))

    assert _call(httpx.MockTransport(handler)) == ANSWER
    (request,) = seen
    body = json.loads(request.content)
    assert request.headers["Authorization"] == "Bearer secret"
    assert body["model"] == "test-model"
    assert body["response_format"] == {"type": "json_object"}
    assert body["temperature"] == 0
    assert '"line_number": 10' in body["messages"][1]["content"]


@pytest.mark.parametrize("status", [429, 500, 503])
def test_rate_limits_and_server_errors_are_transient(status: int) -> None:
    with pytest.raises(TransientError) as e:
        _call(_respond(status, "busy, try later"))
    assert e.value.reason == f"HTTP {status}"
    assert e.value.text == "busy, try later"


@pytest.mark.parametrize("status", [400, 401, 403, 404, 413])
def test_other_client_errors_are_not_transient(status: int) -> None:
    with pytest.raises(HttpError) as e:
        _call(_respond(status, '{"error": "model not found"}'))
    assert e.value.status == status
    assert "model not found" in e.value.text


@pytest.mark.parametrize("error", [httpx.ConnectError, httpx.ReadTimeout])
def test_connection_errors_and_httpx_timeouts_are_transient(
    error: type[httpx.TransportError],
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise error("down", request=request)

    with pytest.raises(TransientError) as e:
        _call(httpx.MockTransport(handler))
    assert e.value.reason == error.__name__
    assert e.value.text == ""


def test_a_long_error_body_is_cut() -> None:
    with pytest.raises(TransientError) as e:
        _call(_respond(503, "x" * 2000))
    assert len(e.value.text) == 500


@pytest.mark.parametrize(
    "body",
    ['{"choices": []}', "<html>gateway</html>", json.dumps(_completion(None))],
    ids=["no-choices", "not-json", "null-content"],
)
def test_a_2xx_body_of_the_wrong_shape_comes_back_whole(body: str) -> None:
    """It's still an answer: the gate rejects it, and the report shows it."""
    assert reply_text(body) == body
