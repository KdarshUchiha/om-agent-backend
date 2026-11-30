"""Tests for cancellation-aware streaming (agents/streaming.py).

Phase 4 robustness: when the client disconnects mid-build, the wrapper must
stop pulling from the pipeline, close it (tearing down in-flight HTTP streams),
and emit a terminal ``cancelled`` event.

Run directly: ``python3 test_cancellation.py`` (no pytest dependency).
"""

import asyncio

from agents.streaming import stream_with_cancellation


async def _drain(agen):
    return [ev async for ev in agen]


def test_forwards_all_events_when_never_cancelled():
    async def pipeline():
        for i in range(3):
            yield {"type": "agent_output", "chunk": str(i)}
        yield {"type": "done"}

    async def never():
        return False

    events = asyncio.run(_drain(stream_with_cancellation(pipeline(), never)))
    assert [e["type"] for e in events] == ["agent_output", "agent_output", "agent_output", "done"]


def test_emits_cancelled_and_stops_early():
    """Once the predicate trips, the current event is dropped and we cancel.

    The wrapper checks cancellation AFTER pulling an event but BEFORE forwarding
    it, so a disconnect is honored promptly: the just-pulled event is not sent.
    Here the predicate flips true on the 2nd pull → exactly 1 event forwarded.
    """
    pulled = {"n": 0}
    closed = {"done": False}

    async def pipeline():
        try:
            i = 0
            while True:
                pulled["n"] += 1
                yield {"type": "agent_output", "chunk": str(i)}
                i += 1
        finally:
            closed["done"] = True  # observe GeneratorExit from aclose()

    # Cancel once a second event has been pulled from the source.
    async def after_two_pulls():
        return pulled["n"] >= 2

    events = asyncio.run(_drain(stream_with_cancellation(pipeline(), after_two_pulls)))
    types = [e["type"] for e in events]
    assert types[-1] == "cancelled", f"last event should be 'cancelled', got {types}"
    assert types.count("cancelled") == 1
    # First pull (n=1): not cancelled → forwarded. Second pull (n=2): cancel
    # trips before forwarding, so only the first event reached the consumer.
    assert types[:-1] == ["agent_output"], types
    assert closed["done"], "underlying pipeline generator was not closed"


def test_closes_pipeline_when_consumer_stops_pulling():
    """If the consumer breaks out early, the finally-block still closes source."""
    closed = {"done": False}

    async def pipeline():
        try:
            while True:
                yield {"type": "agent_output", "chunk": "x"}
        finally:
            closed["done"] = True

    async def never():
        return False

    async def go():
        guarded = stream_with_cancellation(pipeline(), never)
        count = 0
        async for _ in guarded:
            count += 1
            if count == 2:
                break
        # Explicitly close the wrapper as a dropped consumer eventually would.
        await guarded.aclose()

    asyncio.run(go())
    assert closed["done"], "pipeline not closed after consumer stopped pulling"


if __name__ == "__main__":
    import sys

    funcs = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in funcs:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {fn.__name__}: {e}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"ERROR {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(funcs) - failed}/{len(funcs)} passed")
    sys.exit(1 if failed else 0)
