"""Streaming utilities — cancellation-aware forwarding of SSE event streams.

Phase 4 robustness. A build can run for a minute or more; if the user navigates
away or hits stop, the browser aborts the HTTP request. ``stream_with_cancellation``
wraps a pipeline's event generator and, at each event boundary, consults an
async predicate (in production, FastAPI's ``request.is_disconnected``). When it
reports cancellation, the wrapper closes the underlying generator — propagating
``GeneratorExit`` into the agents so their ``async with client.stream(...)``
blocks tear down cleanly — and emits a final ``cancelled`` event.

The predicate is injected rather than hard-wired to a Request, so the logic is
unit-testable and ready for a future explicit "stop" control.
"""

from __future__ import annotations

import logging
from typing import Any, AsyncGenerator, Awaitable, Callable

logger = logging.getLogger(__name__)

# Async predicate: returns True when the stream should be cancelled.
CancelPredicate = Callable[[], Awaitable[bool]]


async def stream_with_cancellation(
    event_gen: AsyncGenerator[dict, None],
    is_cancelled: CancelPredicate,
) -> AsyncGenerator[dict, None]:
    """Forward events from ``event_gen`` until ``is_cancelled()`` returns True.

    On cancellation the source generator is closed (so in-flight HTTP streams in
    the agents shut down) and a terminal ``cancelled`` event is emitted. The
    source is always closed on exit — including when the consumer stops pulling —
    so a dropped connection can never leak a half-run pipeline.
    """
    try:
        async for event in event_gen:
            # Check before forwarding so a disconnect detected between events
            # stops us promptly rather than after one more wasted agent turn.
            if await is_cancelled():
                logger.info("Stream cancelled — closing pipeline early.")
                yield {
                    "type": "cancelled",
                    "agent": "Pipeline",
                    "message": "Generation cancelled.",
                }
                return
            yield event
    finally:
        # Idempotent: closing an already-closed generator is a no-op. This runs
        # on the cancel path above and on consumer-side GeneratorExit alike.
        await event_gen.aclose()
