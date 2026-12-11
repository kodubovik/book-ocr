"""Example tests for the evaluator core: bounded concurrency, timeouts,
retries, and a failed batch that doesn't stop the run.

They run against a fake `call`, so no network is involved.
"""

import asyncio
import json
from collections.abc import Sequence

from ocr_pipeline.llm.client import HttpError, TransientError
from ocr_pipeline.llm.evaluator import evaluate_all, evaluate_batch
from ocr_pipeline.llm.models import Accepted, GateResult, Rejected, RejectionKind
from ocr_pipeline.llm.request import Batch, LineToJudge

BATCH = [LineToJudge(5, 10, "137"), LineToJudge(5, 11, "INTRODUCTION xiv")]


def answer(batch: Batch) -> str:
    """A valid reply for the batch: every line "noise"."""
    verdicts = [
        {"spread_number": line.spread, "line_number": line.line, "verdict": "noise"}
        for line in batch
    ]
    return json.dumps({"verdicts": verdicts})


class FakeCall:
    """Plays a script: each step is a reply string, an exception to raise,
    or a number of seconds to hang (longer than the timeout)."""

    def __init__(self, script: Sequence[str | Exception | float]) -> None:
        self.script = list(script)
        self.calls = 0

    async def __call__(self, batch: Batch) -> str:
        step = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        if isinstance(step, Exception):
            raise step
        if isinstance(step, float):
            await asyncio.sleep(step)
            return answer(batch)
        return step


def run_batch(call: FakeCall, max_attempts: int = 3) -> GateResult:
    async def go() -> GateResult:
        return await evaluate_batch(
            BATCH,
            call,
            asyncio.Semaphore(1),
            timeout_s=0.05,
            max_attempts=max_attempts,
            base_delay=0.0,
        )

    return asyncio.run(go())


def test_a_valid_reply_is_accepted() -> None:
    call = FakeCall([answer(BATCH)])
    assert isinstance(run_batch(call), Accepted)
    assert call.calls == 1


def test_a_timeout_is_retried() -> None:
    call = FakeCall([1.0, answer(BATCH)])
    assert isinstance(run_batch(call), Accepted)
    assert call.calls == 2


def test_a_transient_error_is_retried() -> None:
    call = FakeCall([TransientError("HTTP 503", "busy"), answer(BATCH)])
    assert isinstance(run_batch(call), Accepted)
    assert call.calls == 2


def test_out_of_attempts_is_no_reply_with_the_reason() -> None:
    call = FakeCall([TransientError("ConnectError")])
    result = run_batch(call, max_attempts=3)
    assert isinstance(result, Rejected)
    assert result.kind == RejectionKind.NO_REPLY
    assert result.raw == ""
    assert "3 attempts" in result.message
    assert "ConnectError" in result.message
    assert call.calls == 3


def test_no_reply_keeps_what_the_server_said() -> None:
    result = run_batch(FakeCall([TransientError("HTTP 503", "overloaded")]))
    assert isinstance(result, Rejected)
    assert "overloaded" in result.message


def test_a_last_timeout_is_named_in_the_message() -> None:
    result = run_batch(FakeCall([1.0]), max_attempts=2)
    assert isinstance(result, Rejected)
    assert result.kind == RejectionKind.NO_REPLY
    assert "TimeoutError" in result.message


def test_a_client_error_is_http_error_and_not_retried() -> None:
    call = FakeCall([HttpError(401, "invalid key")])
    result = run_batch(call)
    assert isinstance(result, Rejected)
    assert result.kind == RejectionKind.HTTP_ERROR
    assert result.message.startswith("HTTP 401")
    assert "invalid key" in result.message
    assert result.raw == ""
    assert call.calls == 1


def test_an_unparseable_answer_is_final() -> None:
    call = FakeCall(["Sure! Here you go"])
    result = run_batch(call)
    assert isinstance(result, Rejected)
    assert result.kind == RejectionKind.UNPARSEABLE
    assert result.raw == "Sure! Here you go"
    assert call.calls == 1


def _batches(n: int) -> list[Batch]:
    return [[LineToJudge(i + 1, 1, f"line {i}")] for i in range(n)]


def test_results_come_back_in_batch_order() -> None:
    batches = _batches(4)

    async def call(batch: Batch) -> str:
        # the first batch answers last
        await asyncio.sleep(0.04 - 0.01 * batch[0].spread)
        return answer(batch)

    results = asyncio.run(evaluate_all(batches, call, 4, timeout_s=1))
    assert [
        r.verdicts[0].spread_number for r in results if isinstance(r, Accepted)
    ] == [1, 2, 3, 4]


def test_at_most_concurrency_calls_run_at_once() -> None:
    running = peak = 0

    async def call(batch: Batch) -> str:
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.01)
        running -= 1
        return answer(batch)

    results = asyncio.run(evaluate_all(_batches(7), call, 2, timeout_s=1))
    assert len(results) == 7
    assert peak == 2


def test_one_failing_batch_does_not_stop_the_others() -> None:
    async def call(batch: Batch) -> str:
        if batch[0].spread == 2:
            raise HttpError(400, "bad request")
        return answer(batch)

    results = asyncio.run(evaluate_all(_batches(3), call, 3, timeout_s=1))
    kinds = [r.kind if isinstance(r, Rejected) else "accepted" for r in results]
    assert kinds == ["accepted", RejectionKind.HTTP_ERROR, "accepted"]


def test_the_answer_model_reaches_the_gate() -> None:
    """With the kept-line model, a reply of "noise" without a reason is
    rejected; the removed-line default accepts it (K-i)."""
    from ocr_pipeline.llm.models import KeptAnswer

    async def go(kept: bool) -> GateResult:
        call = FakeCall([answer_text])
        sem = asyncio.Semaphore(1)
        if kept:
            return await evaluate_batch(
                BATCH, call, sem, timeout_s=1, base_delay=0.0, answer=KeptAnswer
            )
        return await evaluate_batch(BATCH, call, sem, timeout_s=1, base_delay=0.0)

    answer_text = answer(BATCH)
    assert isinstance(asyncio.run(go(False)), Accepted)
    rejected = asyncio.run(go(True))
    assert isinstance(rejected, Rejected) and rejected.kind == RejectionKind.SCHEMA
