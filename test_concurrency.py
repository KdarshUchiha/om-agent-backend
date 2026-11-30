"""Tests for the backend concurrency gate (agents/base.py).

Phase 4 robustness: the pipeline fans Architect/Designer/AssetArtist out
concurrently, which trips free-tier 429s. A module-level semaphore caps
simultaneous in-flight backend calls, and — crucially — the backoff `sleep`
runs *outside* the held slot so a rate-limited agent doesn't block its peers.

Run directly: ``python3 test_concurrency.py`` (no pytest dependency).
"""

import asyncio
import os

import httpx

# Configure the cap BEFORE importing base so OM_MAX_CONCURRENCY is read fresh.
os.environ["OM_MAX_CONCURRENCY"] = "2"

import agents.base as base  # noqa: E402
from agents.base import BaseAgent, get_backend_semaphore  # noqa: E402


def _reset_semaphore():
    """Drop the cached gate so each test starts from a clean, loop-free slate."""
    base._backend_semaphore = None


async def _drain(agen):
    """Consume an async generator, returning the list of events it yielded."""
    return [ev async for ev in agen]


# ---------------------------------------------------------------------------
# A fake agent whose backend we fully control (no network).
# ---------------------------------------------------------------------------

class _FakeAgent(BaseAgent):
    name = "FakeAgent"  # unknown to the router → default REASONING chain
    system_prompt = "test"

    def __init__(self, hook):
        self._hook = hook  # async generator function (backend, msg, key, provider)

    def _build_prompt(self, context):
        return "prompt"

    async def _stream_backend(self, backend, user_message, api_key, provider):
        async for chunk in self._hook(backend, user_message, api_key, provider):
            yield chunk


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_semaphore_is_singleton_with_configured_value():
    _reset_semaphore()

    async def go():
        sem = get_backend_semaphore()
        assert sem is get_backend_semaphore(), "should be a singleton"
        # A fresh Semaphore(2) exposes exactly 2 free slots via its counter.
        assert sem._value == 2, f"expected cap 2, got {sem._value}"

    asyncio.run(go())


def test_concurrency_never_exceeds_cap():
    """Fan many agents out at once; peak simultaneous streams must stay <= cap."""
    _reset_semaphore()
    live = 0
    peak = 0

    async def hook(backend, msg, key, provider):
        nonlocal live, peak
        live += 1
        peak = max(peak, live)
        try:
            await asyncio.sleep(0.05)  # hold the slot briefly
            yield "chunk"
        finally:
            live -= 1

    async def go():
        agents = [_FakeAgent(hook) for _ in range(8)]
        await asyncio.gather(*(
            _drain(a._stream_events("msg", "key", "gemini")) for a in agents
        ))

    asyncio.run(go())
    assert peak <= 2, f"peak concurrency {peak} exceeded cap of 2"
    assert peak == 2, f"expected the gate to saturate at 2, only reached {peak}"


def test_backoff_sleep_runs_outside_the_slot():
    """A 429 retry must release its slot while sleeping, so peers can proceed.

    We force the single-backend chain to 429 once (triggering an in-place
    retry), and assert the gate has a free slot *during* the backoff sleep.
    """
    _reset_semaphore()
    # Single-backend chain so the 429 path is the `is_last` in-place retry.
    base.resolve_backends = lambda name, provider: [base.Backend.GEMINI]

    slot_free_during_sleep = {"observed": False}
    real_sleep = asyncio.sleep

    async def fake_sleep(delay):
        # The agent is mid-backoff here; its slot should already be released.
        sem = get_backend_semaphore()
        slot_free_during_sleep["observed"] = sem._value == 2
        await real_sleep(0)  # don't actually wait the real 15s

    attempts = {"n": 0}

    async def hook(backend, msg, key, provider):
        attempts["n"] += 1
        if attempts["n"] == 1:
            # Raise a 429 the first time to trigger a retry-with-backoff.
            request = httpx.Request("POST", "https://example.test")
            response = httpx.Response(429, request=request)
            raise httpx.HTTPStatusError("rate limited", request=request, response=response)
        yield "recovered"
        return

    async def go():
        base.asyncio.sleep = fake_sleep
        try:
            agent = _FakeAgent(hook)
            events = await _drain(agent._stream_events("msg", "key", "gemini"))
        finally:
            base.asyncio.sleep = real_sleep
        # It retried and ultimately succeeded.
        assert any(e.get("type") == "agent_done" for e in events), "should recover after retry"
        assert attempts["n"] == 2, f"expected 1 failure + 1 success, got {attempts['n']} attempts"
        assert slot_free_during_sleep["observed"], "slot was NOT released during backoff sleep"

    asyncio.run(go())
    _reset_semaphore()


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
