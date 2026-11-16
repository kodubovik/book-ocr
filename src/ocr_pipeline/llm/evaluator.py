"""M2-8 core: every batch through the model, with bounded concurrency, a
per-request timeout and retries on network failures (README decision 34).

Yours to write: see the step 10 brief in review.md. The signatures are
fixed, because the CLI and the tests call them.
"""

import asyncio

from ocr_pipeline.llm.client import Call
from ocr_pipeline.llm.models import GateResult
from ocr_pipeline.llm.request import Batch


async def evaluate_batch(
    batch: Batch,
    call: Call,
    sem: asyncio.Semaphore,
    *,
    timeout_s: float,
    max_attempts: int = 3,
    base_delay: float = 1.0,
) -> GateResult:
    """One batch: call the model, retrying only `TransientError` and timeouts,
    then put the reply through `validate_response`. Never raises for a
    network failure: it becomes `Rejected(NO_REPLY, ...)` or
    `Rejected(HTTP_ERROR, ...)`."""
    raise NotImplementedError


async def evaluate_all(
    batches: list[Batch],
    call: Call,
    concurrency: int,
    *,
    timeout_s: float,
) -> list[GateResult]:
    """Every batch, at most `concurrency` at once. One result per batch, in
    the order of `batches`."""
    raise NotImplementedError
