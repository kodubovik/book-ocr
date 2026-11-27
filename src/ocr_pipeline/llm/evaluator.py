"""M2-8 core: every batch through the model, with bounded concurrency, a
per-request timeout and retries on network failures (README decision 34).

Yours to write: see the step 10 brief in review.md. The signatures are
fixed, because the CLI and the tests call them.
"""

import asyncio
import random
from collections.abc import Awaitable, Callable

from ocr_pipeline.llm.client import HttpError, TransientError
from ocr_pipeline.llm.models import (
    GateResult,
    KeptAnswer,
    Rejected,
    RejectionKind,
    RemovedAnswer,
)
from ocr_pipeline.llm.request import L
from ocr_pipeline.llm.validator import validate_response

AnswerModel = type[RemovedAnswer] | type[KeptAnswer]


async def evaluate_batch(
    batch: list[L],
    call: Callable[[list[L]], Awaitable[str]],
    sem: asyncio.Semaphore,
    *,
    timeout_s: float,
    max_attempts: int = 3,
    base_delay: float = 1.0,
    answer: AnswerModel = RemovedAnswer,
) -> GateResult:
    """One batch: call the model, retrying only `TransientError` and timeouts,
    then put the reply through `validate_response`. Never raises for a
    network failure: it becomes `Rejected(NO_REPLY, ...)` or
    `Rejected(HTTP_ERROR, ...)`."""
    last_error = ""
    for attempt in range(max_attempts):
        try:
            async with sem:
                async with asyncio.timeout(timeout_s):
                    return validate_response(
                        await call(batch), [line.key for line in batch], answer
                    )
        except (TransientError, TimeoutError) as ex:
            if attempt < max_attempts - 1:
                sleep_time = base_delay * 2**attempt + random.uniform(0.05, 0.2)
                await asyncio.sleep(sleep_time)
            last_error = type(ex).__name__ if isinstance(ex, TimeoutError) else str(ex)
        except HttpError as ex:
            return Rejected(RejectionKind.HTTP_ERROR, str(ex), "")
    return Rejected(
        RejectionKind.NO_REPLY,
        f"no reply ({max_attempts} attempts, last: {last_error})",
        "",
    )


async def evaluate_all(
    batches: list[list[L]],
    call: Callable[[list[L]], Awaitable[str]],
    concurrency: int,
    *,
    timeout_s: float,
    answer: AnswerModel = RemovedAnswer,
) -> list[GateResult]:
    """Every batch, at most `concurrency` at once. One result per batch, in
    the order of `batches`."""
    semaphore = asyncio.Semaphore(concurrency)
    async with asyncio.TaskGroup() as tg:
        gate_result = [
            tg.create_task(
                evaluate_batch(
                    batch, call, semaphore, timeout_s=timeout_s, answer=answer
                )
            )
            for batch in batches
        ]
    return [task.result() for task in gate_result]
