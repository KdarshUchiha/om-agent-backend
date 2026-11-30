"""Tests for per-agent error recovery in run_pipeline (orchestrator_pipeline.py).

Phase 4 robustness. A fully-failed agent does not raise — BaseAgent emits an
``error`` event with no ``agent_done``. The pipeline must:
  - ABORT cleanly (error + done, no final_output) when a CRITICAL agent
    (Orchestrator, Coder) exhausts all backends;
  - CONTINUE when an OPTIONAL agent (Architect/Designer/AssetArtist) fails,
    still producing a final_output;
  - survive an OPTIONAL agent that *raises* without cancelling its siblings.

We monkeypatch the agent classes the pipeline imports so nothing hits a network.

Run directly: ``python3 test_error_recovery.py`` (no pytest dependency).
"""

import asyncio

import agents.orchestrator_pipeline as pipe


async def _drain(agen):
    return [ev async for ev in agen]


# ---------------------------------------------------------------------------
# Fake agents: each yields a scripted event stream.
# ---------------------------------------------------------------------------

def _ok_agent(name, emoji, text="output", *, emits_final=False):
    """A fake agent class whose run() succeeds with `text`."""
    class _Fake:
        def __init__(self, *a, **k):
            self.name = name
            self.emoji = emoji

        async def run(self, context, api_key, provider):
            yield {"type": "agent_start", "agent": name, "emoji": emoji, "message": "…"}
            yield {"type": "agent_done", "agent": name, "emoji": emoji,
                   "message": "done", "_full_text": text}
            if emits_final:
                from agents.parsing import parse_output
                files, summary = parse_output(text, context.get("coder_output", ""))
                yield {"type": "final_output",
                       "files": [{"name": f["name"], "content": f["content"]} for f in files],
                       "summary": summary}
    return _Fake


def _failing_agent(name, emoji):
    """A fake agent whose backends all fail: error event, no agent_done."""
    class _Fake:
        def __init__(self, *a, **k):
            self.name = name
            self.emoji = emoji

        async def run(self, context, api_key, provider):
            yield {"type": "agent_start", "agent": name, "emoji": emoji, "message": "…"}
            yield {"type": "error", "agent": name, "message": "all backends failed"}
    return _Fake


def _raising_agent(name, emoji):
    """A fake agent whose run() raises partway — simulates an unexpected crash."""
    class _Fake:
        def __init__(self, *a, **k):
            self.name = name
            self.emoji = emoji

        async def run(self, context, api_key, provider):
            yield {"type": "agent_start", "agent": name, "emoji": emoji, "message": "…"}
            raise RuntimeError("boom")
    return _Fake


# A coder output that parses into a real file, so the Reviewer/fallback path works.
_CODE = "SUMMARY: built it\n\nFILE: index.html\n```html\n<!DOCTYPE html><html></html>\n```"


def _install(monkey, *, orchestrator, architect, designer, asset, coder, reviewer):
    monkey["OrchestratorAgent"] = orchestrator
    monkey["ArchitectAgent"] = architect
    monkey["DesignerAgent"] = designer
    monkey["AssetArtistAgent"] = asset
    monkey["CoderAgent"] = coder
    monkey["ReviewerAgent"] = reviewer
    for k, v in monkey.items():
        setattr(pipe, k, v)


def _all_ok_setup():
    return dict(
        orchestrator=_ok_agent("Orchestrator", "🎯"),
        architect=_ok_agent("Architect", "🏗️"),
        designer=_ok_agent("Designer", "🎨"),
        asset=_ok_agent("Asset Artist", "🖼️"),
        coder=_ok_agent("Coder", "💻", text=_CODE),
        reviewer=_ok_agent("Reviewer", "✅", text=_CODE, emits_final=True),
    )


def _run():
    return asyncio.run(_drain(pipe.run_pipeline("build a thing", "key", "gemini")))


def _save_originals():
    return {k: getattr(pipe, k) for k in [
        "OrchestratorAgent", "ArchitectAgent", "DesignerAgent",
        "AssetArtistAgent", "CoderAgent", "ReviewerAgent",
    ]}


def _restore(orig):
    for k, v in orig.items():
        setattr(pipe, k, v)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_happy_path_produces_final_output():
    orig = _save_originals()
    try:
        _install({}, **_all_ok_setup())
        events = _run()
    finally:
        _restore(orig)
    types = [e["type"] for e in events]
    assert "final_output" in types, types
    assert types[-1] == "done", types


def test_orchestrator_failure_aborts_cleanly():
    orig = _save_originals()
    try:
        setup = _all_ok_setup()
        setup["orchestrator"] = _failing_agent("Orchestrator", "🎯")
        _install({}, **setup)
        events = _run()
    finally:
        _restore(orig)
    types = [e["type"] for e in events]
    assert "final_output" not in types, "must NOT ship a build when Orchestrator fails"
    assert types[-1] == "done"
    assert any(e["type"] == "error" and e["agent"] == "Pipeline" for e in events), types


def test_coder_failure_aborts_cleanly():
    orig = _save_originals()
    try:
        setup = _all_ok_setup()
        setup["coder"] = _failing_agent("Coder", "💻")
        _install({}, **setup)
        events = _run()
    finally:
        _restore(orig)
    types = [e["type"] for e in events]
    assert "final_output" not in types, "must NOT ship a build when Coder fails"
    assert types[-1] == "done"
    assert any(e["type"] == "error" and e["agent"] == "Pipeline" for e in events), types


def test_optional_agent_failure_continues_to_final_output():
    orig = _save_originals()
    try:
        setup = _all_ok_setup()
        setup["designer"] = _failing_agent("Designer", "🎨")
        _install({}, **setup)
        events = _run()
    finally:
        _restore(orig)
    types = [e["type"] for e in events]
    assert "final_output" in types, "optional-agent failure must NOT abort the build"
    assert types[-1] == "done"
    # A friendly "continuing without it" note should appear.
    assert any("unavailable" in (e.get("message") or "").lower() for e in events), types


def test_optional_agent_raising_does_not_cancel_siblings():
    orig = _save_originals()
    try:
        setup = _all_ok_setup()
        setup["architect"] = _raising_agent("Architect", "🏗️")
        _install({}, **setup)
        events = _run()
    finally:
        _restore(orig)
    types = [e["type"] for e in events]
    # Designer and Asset Artist still ran; build still completes.
    assert "final_output" in types, "a raising optional agent must not kill the build"
    assert types[-1] == "done"
    assert any(e.get("agent") == "Designer" for e in events), "Designer should still have run"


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
