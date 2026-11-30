"""
Pipeline orchestration — runs all six agents in the correct order,
wires their outputs into a shared context dict, and yields SSE event dicts
for the FastAPI endpoint to forward to the browser.

Flow:
  Orchestrator
      ↓
  Architect ──── (parallel) ──── Designer ──── (parallel) ──── Asset Artist
      └─────────────────────────────┬──────────────────────────────┘
                                    ↓
                                  Coder
                                    ↓
                                 Reviewer
                                    ↓
                            final_output / done
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, AsyncGenerator

from .architect import ArchitectAgent
from .asset_artist import AssetArtistAgent
from .coder import CoderAgent
from .designer import DesignerAgent
from .diffing import apply_edits, parse_edit_blocks
from .editor import EditorAgent
from .orchestrator import OrchestratorAgent
from .parsing import parse_files
from .repair import RepairAgent
from .reviewer import ReviewerAgent
from .runtime_sandbox import run_runtime_checks
from .verifier import verify_files

logger = logging.getLogger(__name__)

# Max verify→repair iterations before we give up and ship the best effort.
MAX_REPAIR_ITERATIONS = 2


async def _consume_agent(
    agent_gen: AsyncGenerator[dict, None], outcome: dict[str, Any]
) -> AsyncGenerator[dict, None]:
    """Forward an agent's events while recording its outcome into ``outcome``.

    A fully-failed agent does not raise — ``BaseAgent._stream_events`` catches
    every backend failure and emits an ``error`` event with no ``agent_done``.
    So we detect failure by watching the event stream: ``outcome['text']`` holds
    the final text (empty if it failed) and ``outcome['failed']`` flags that all
    backends were exhausted. Callers decide whether that failure is fatal.
    """
    outcome.setdefault("text", "")
    outcome.setdefault("failed", False)
    async for event in agent_gen:
        etype = event.get("type")
        if etype == "agent_done":
            outcome["text"] = event.pop("_full_text", "")
        elif etype == "error":
            outcome["failed"] = True
        yield event


def _abort_event(agent_name: str) -> dict:
    """A user-facing note explaining why a critical agent stopped the build."""
    return {
        "type": "error",
        "agent": "Pipeline",
        "message": (
            f"{agent_name} could not complete and no fallback succeeded, so the "
            "build was stopped. Please retry, or switch provider in ⚙️ Settings."
        ),
    }


async def run_pipeline(
    user_prompt: str,
    api_key: str,
    provider: str,
    mode: str | None = None,
) -> AsyncGenerator[dict, None]:
    """
    Execute the full Om Agent pipeline and yield SSE event dicts.

    Each agent's full-text output is captured from the `agent_done` event
    (where `_full_text` is stashed by BaseAgent) and stored in a shared
    `context` dict so later agents can read it.
    """

    context: dict[str, Any] = {
        "user_prompt": user_prompt,
        "mode": mode or "",
    }

    orchestrator = OrchestratorAgent()
    architect = ArchitectAgent()
    designer = DesignerAgent()
    asset_artist = AssetArtistAgent()
    coder = CoderAgent()
    reviewer = ReviewerAgent()

    # ------------------------------------------------------------------
    # 1. Orchestrator
    # ------------------------------------------------------------------
    yield {
        "type": "agent_thinking",
        "agent": orchestrator.name,
        "emoji": orchestrator.emoji,
        "message": "Analyzing your request and creating a task brief…",
    }

    orch_outcome: dict[str, Any] = {}
    async for event in _consume_agent(
        orchestrator.run(context, api_key, provider), orch_outcome
    ):
        yield event

    # Orchestrator is critical — it produces the task brief every later agent
    # reads. Without it there's nothing to build, so stop cleanly.
    if orch_outcome["failed"]:
        yield _abort_event(orchestrator.name)
        yield {"type": "done"}
        return

    context["orchestrator_output"] = orch_outcome["text"]

    # ------------------------------------------------------------------
    # 2. Architect + Designer + Asset Artist in parallel
    # ------------------------------------------------------------------
    yield {
        "type": "agent_thinking",
        "agent": "Architect & Designer & Asset Artist",
        "emoji": "⚡",
        "message": "Architect, Designer, and Asset Artist working in parallel…",
    }

    architect_events: list[dict] = []
    designer_events: list[dict] = []
    asset_artist_events: list[dict] = []

    async def _collect(agent_gen: AsyncGenerator[dict, None], out: list[dict]) -> None:
        # Buffer events; a crash here must not cancel sibling agents, so we
        # swallow unexpected exceptions into a synthetic error event (which the
        # outcome scan below reads as "this optional agent failed").
        try:
            async for ev in agent_gen:
                out.append(ev)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Parallel agent raised; continuing without it: %s", exc)
            out.append({"type": "error", "agent": "ParallelAgent", "message": str(exc)})

    # return_exceptions keeps one failing task from cancelling its peers.
    await asyncio.gather(
        _collect(architect.run(context, api_key, provider), architect_events),
        _collect(designer.run(context, api_key, provider), designer_events),
        _collect(asset_artist.run(context, api_key, provider), asset_artist_events),
        return_exceptions=True,
    )

    # Architect, Designer, and AssetArtist are OPTIONAL — the Coder can still
    # build from the brief alone. If one failed, emit a note and carry on with
    # empty context for that slice rather than aborting the whole build.
    def _drain(events: list[dict], label: str) -> str:
        text = ""
        failed = False
        for event in events:
            etype = event.get("type")
            if etype == "agent_done":
                text = event.pop("_full_text", "")
            elif etype == "error":
                failed = True
            yield_buffer.append(event)
        if failed and not text:
            yield_buffer.append({
                "type": "agent_thinking",
                "agent": "Pipeline",
                "emoji": "⚠️",
                "message": f"{label} was unavailable — continuing without it.",
            })
        return text

    # Emit events in order: architect → designer → asset artist. _drain appends
    # to yield_buffer (a generator can't yield from a nested def), then we flush.
    yield_buffer: list[dict] = []
    architect_text = _drain(architect_events, architect.name)
    designer_text = _drain(designer_events, designer.name)
    asset_artist_text = _drain(asset_artist_events, asset_artist.name)
    for event in yield_buffer:
        yield event

    context["architect_output"] = architect_text
    context["designer_output"] = designer_text
    context["asset_artist_output"] = asset_artist_text

    # ------------------------------------------------------------------
    # 3. Coder
    # ------------------------------------------------------------------
    yield {
        "type": "agent_thinking",
        "agent": coder.name,
        "emoji": coder.emoji,
        "message": "Writing complete code with assets, design, and architecture…",
    }

    coder_outcome: dict[str, Any] = {}
    async for event in _consume_agent(coder.run(context, api_key, provider), coder_outcome):
        yield event

    # Coder is critical — it writes the actual code. No code, no deliverable.
    if coder_outcome["failed"]:
        yield _abort_event(coder.name)
        yield {"type": "done"}
        return

    context["coder_output"] = coder_outcome["text"]

    # ------------------------------------------------------------------
    # 4. Reviewer — produces the first candidate build. We intercept its
    #    final_output so the verify→repair loop can run before the client
    #    receives the definitive files.
    # ------------------------------------------------------------------
    yield {
        "type": "agent_thinking",
        "agent": reviewer.name,
        "emoji": reviewer.emoji,
        "message": "Reviewing, fixing bugs, and packaging the final output…",
    }

    candidate_files: list[dict] = []
    candidate_summary = "Project completed successfully."
    async for event in reviewer.run(context, api_key, provider):
        if event.get("type") == "final_output":
            # Hold this back — the loop below emits the authoritative one.
            candidate_files = event.get("files", [])
            candidate_summary = event.get("summary", candidate_summary)
            continue
        yield event

    # Reviewer is critical, but it parses the Coder's output as a fallback, so a
    # Reviewer backend failure usually still yields files. Only if we end up with
    # NOTHING shippable do we recover by parsing the Coder's raw output directly;
    # if even that is empty, there is no deliverable — abort cleanly.
    if not candidate_files:
        logger.warning("Reviewer produced no files — recovering from Coder output")
        candidate_files = parse_files(coder_outcome["text"])
        if not candidate_files:
            yield _abort_event(reviewer.name)
            yield {"type": "done"}
            return
        yield {
            "type": "agent_thinking",
            "agent": "Pipeline",
            "emoji": "⚠️",
            "message": "Reviewer was unavailable — shipping the Coder's output directly.",
        }

    # ------------------------------------------------------------------
    # 5. Verify → Repair loop (agentic self-correction)
    # ------------------------------------------------------------------
    async for event in _verify_repair_loop(
        candidate_files,
        candidate_summary,
        user_prompt,
        api_key,
        provider,
    ):
        yield event

    # ------------------------------------------------------------------
    # 6. Done
    # ------------------------------------------------------------------
    yield {"type": "done"}


async def _verify_repair_loop(
    files: list[dict],
    summary: str,
    user_prompt: str,
    api_key: str,
    provider: str,
) -> AsyncGenerator[dict, None]:
    """Run the deterministic verifier and, if it finds errors, dispatch the
    RepairAgent to fix them — repeating up to ``MAX_REPAIR_ITERATIONS`` times.

    Emits additive SSE events (``verify_start``, ``verify_result``,
    ``repair_start``) and finishes by yielding the authoritative
    ``final_output`` event.
    """
    repair = RepairAgent()

    for iteration in range(MAX_REPAIR_ITERATIONS + 1):
        yield {
            "type": "verify_start",
            "agent": "Verifier",
            "emoji": "🔎",
            "message": "Running automated checks on the generated code…",
        }

        report = verify_files(files)

        # Runtime pass: only worth executing the code if it is statically sound
        # (no syntax errors / truncation). Runtime findings merge into the same
        # report so a single repair pass addresses both static and runtime bugs.
        if report.passed:
            runtime_findings = run_runtime_checks(files)
            if runtime_findings:
                yield {
                    "type": "agent_thinking",
                    "agent": "Sandbox",
                    "emoji": "🧪",
                    "message": f"Runtime check found {len(runtime_findings)} issue(s) on load.",
                }
                report.findings.extend(runtime_findings)

        yield {
            "type": "verify_result",
            "agent": "Verifier",
            "emoji": "🔎",
            "passed": report.passed,
            "error_count": len(report.errors),
            "warning_count": len(report.warnings),
            "findings": [f.to_dict() for f in report.findings],
            "message": (
                "All checks passed ✅"
                if report.passed
                else f"Found {len(report.errors)} issue(s) to fix."
            ),
        }

        if report.passed or iteration == MAX_REPAIR_ITERATIONS:
            break

        # Dispatch the RepairAgent with the concrete defect list.
        yield {
            "type": "repair_start",
            "agent": repair.name,
            "emoji": repair.emoji,
            "message": (
                f"Fixing {len(report.errors)} issue(s) "
                f"(attempt {iteration + 1}/{MAX_REPAIR_ITERATIONS})…"
            ),
        }

        repair_context: dict[str, Any] = {
            "user_prompt": user_prompt,
            "current_files": files,
            "verification_report": report.as_prompt_text(),
        }

        repair_text = ""
        async for event in repair.run(repair_context, api_key, provider):
            if event.get("type") == "agent_done":
                repair_text = event.pop("_full_text", "")
            yield event

        # Parse the repaired files; if parsing fails, keep the prior candidate.
        repaired = parse_files(repair_text)
        if repaired:
            files = repaired

    yield {
        "type": "final_output",
        "files": [{"name": f["name"], "content": f["content"]} for f in files],
        "summary": summary,
    }


async def _apply_fix_with_edits(
    refinement_prompt: str,
    debugger_text: str,
    current_files: list[dict],
    api_key: str,
    provider: str,
) -> AsyncGenerator[dict, None]:
    """Attempt a surgical, diff-based fix via the EditorAgent.

    Streams the Editor's normal SSE events through, then verifies that the
    emitted search/replace blocks apply cleanly. On success, yields a private
    ``_edit_result`` event carrying the patched files (the caller consumes it
    and does not forward it to the client). On any failure — no blocks parsed,
    or a block that doesn't apply — yields nothing extra, signalling the caller
    to fall back to a full rewrite.
    """
    editor = EditorAgent()

    yield {
        "type": "agent_thinking",
        "agent": editor.name,
        "emoji": editor.emoji,
        "message": "Preparing a targeted edit…",
    }

    edit_context: dict[str, Any] = {
        "edit_instruction": (
            f"## User's Bug Report\n{refinement_prompt}\n\n"
            f"## Debugger's Diagnosis\n{debugger_text}\n\n"
            "Apply the fix described above as minimal search/replace edits."
        ),
        "current_files": current_files,
    }

    editor_text = ""
    async for event in editor.run(edit_context, api_key, provider):
        if event.get("type") == "agent_done":
            editor_text = event.pop("_full_text", "")
        yield event

    blocks = parse_edit_blocks(editor_text)
    if not blocks:
        logger.info("Editor produced no edit blocks — falling back to full rewrite")
        return

    result = apply_edits(current_files, blocks)
    if not result.all_applied:
        logger.info(
            "Diff apply incomplete (%d applied, %d failed: %s) — falling back",
            result.applied, len(result.failed), "; ".join(result.failed),
        )
        yield {
            "type": "agent_thinking",
            "agent": editor.name,
            "emoji": editor.emoji,
            "message": "Targeted edit didn't apply cleanly — switching to full rewrite…",
        }
        return

    yield {
        "type": "agent_thinking",
        "agent": editor.name,
        "emoji": editor.emoji,
        "message": f"Applied {result.applied} targeted edit(s) cleanly ✅",
    }
    yield {"type": "_edit_result", "files": result.files}


def _is_bug_report(prompt: str) -> bool:
    """Detect if the user is reporting a bug vs requesting a feature."""
    bug_keywords = [
        "broken", "doesn't work", "not working", "crash", "error", "bug",
        "fix", "issue", "wrong", "fails", "stuck", "freezes", "blank",
        "nothing happens", "can't", "won't", "undefined", "null",
        "NaN", "infinite loop", "doesn't load", "white screen",
        "console error", "black screen", "no response", "glitch",
    ]
    prompt_lower = prompt.lower()
    return any(kw in prompt_lower for kw in bug_keywords)


async def run_refine_pipeline(
    refinement_prompt: str,
    current_files: list[dict],
    conversation: list[dict],
    api_key: str,
    provider: str,
) -> AsyncGenerator[dict, None]:
    """
    Smart refine pipeline:
    - If user reports a BUG: Debugger diagnoses → Editor applies a surgical
      diff-based fix → (fallback) Coder full-rewrite → Reviewer validates.
      The Editor emits search/replace blocks that are applied deterministically;
      only if they don't apply cleanly do we fall back to a full rewrite.
    - If user requests a FEATURE: Full 6-agent pipeline with context
    """
    from .debugger import DebuggerAgent

    is_bug = _is_bug_report(refinement_prompt)

    if is_bug:
        # BUG FIX FLOW: Debugger → Coder → Reviewer
        yield {
            "type": "agent_thinking",
            "agent": "Pipeline",
            "emoji": "🔍",
            "message": "Bug detected — running diagnostic first…",
        }

        debugger = DebuggerAgent()
        coder = CoderAgent()
        reviewer = ReviewerAgent()

        # Step 1: Debugger analyzes the issue
        debug_context: dict[str, Any] = {
            "user_prompt": refinement_prompt,
            "current_files": current_files,
            "conversation": conversation,
        }

        debugger_text = ""
        async for event in debugger.run(debug_context, api_key, provider):
            if event.get("type") == "agent_done":
                debugger_text = event.pop("_full_text", "")
            yield event

        # Step 2: Apply the fix. Try surgical edits first (fast, no
        # regressions); fall back to a full Coder rewrite if they don't apply.
        fixed_files, coder_text = None, ""
        async for event in _apply_fix_with_edits(
            refinement_prompt, debugger_text, current_files, api_key, provider
        ):
            if event.get("type") == "_edit_result":
                fixed_files = event.get("files")
                continue
            yield event

        if fixed_files is not None:
            # Surgical edits applied cleanly — emit the final output directly.
            yield {
                "type": "final_output",
                "files": [{"name": f["name"], "content": f["content"]} for f in fixed_files],
                "summary": "Applied a targeted fix for the reported issue.",
            }
            yield {"type": "done"}
            return

        # Fallback: full-rewrite path (Coder → Reviewer), as before.
        files_text = ""
        for f in current_files:
            name = f.get("name", "file")
            content = f.get("content", "")
            trimmed = content[:6000] + ("\n...[trimmed]..." if len(content) > 6000 else "")
            files_text += f"\n### {name}\n```\n{trimmed}\n```\n"

        coder_context: dict[str, Any] = {
            "user_prompt": refinement_prompt,
            "mode": "bugfix",
            "orchestrator_output": (
                f"This is a BUG FIX. The debugger has identified the issue.\n\n"
                f"## Debugger's Diagnosis\n{debugger_text}\n\n"
                f"## User's Bug Report\n{refinement_prompt}\n\n"
                f"Apply the fix described by the debugger. Output the complete corrected file(s)."
            ),
            "architect_output": f"## Current Project Files\n{files_text}",
            "designer_output": "",
            "asset_artist_output": "",
        }

        yield {
            "type": "agent_thinking",
            "agent": coder.name,
            "emoji": coder.emoji,
            "message": "Applying the fix (full rewrite)…",
        }

        coder_text = ""
        async for event in coder.run(coder_context, api_key, provider):
            if event.get("type") == "agent_done":
                coder_text = event.pop("_full_text", "")
            yield event

        coder_context["coder_output"] = coder_text

        # Step 3: Reviewer validates the fix
        yield {
            "type": "agent_thinking",
            "agent": reviewer.name,
            "emoji": reviewer.emoji,
            "message": "Verifying the fix…",
        }

        async for event in reviewer.run(coder_context, api_key, provider):
            yield event

        yield {"type": "done"}

    else:
        # FEATURE REQUEST FLOW: Full 6-agent pipeline with context
        files_text = ""
        for f in current_files:
            name = f.get("name", "file")
            content = f.get("content", "")
            trimmed = content[:4000] + ("\n...[trimmed]..." if len(content) > 4000 else "")
            files_text += f"\n### {name}\n```\n{trimmed}\n```\n"

        conv_text = ""
        if conversation:
            for turn in conversation[-8:]:
                role = turn.get("role", "user")
                msg = turn.get("content", "")[:300]
                conv_text += f"\n{role}: {msg}\n"

        augmented_prompt = (
            f"{refinement_prompt}\n\n"
            f"---\n"
            f"CONTEXT: This is a refinement of an existing project. "
            f"The current project files are provided below. "
            f"You may EDIT specific parts or REWRITE entirely based on the user's request.\n\n"
            f"## Previous Conversation\n{conv_text}\n\n"
            f"## Current Project Files\n{files_text}"
        )

        async for event in run_pipeline(
            user_prompt=augmented_prompt,
            api_key=api_key,
            provider=provider,
            mode="refine",
        ):
            yield event
