"""
Workspace Chat — Unified conversational endpoint.

Classifies user intent and routes to the appropriate pipeline:
  - FRESH_BUILD: No files, user describes what to build → full 6-agent pipeline
  - ADD_FEATURE: Files exist, user wants something new → full pipeline with context
  - FIX_BUG: Files exist, user reports issue → Debugger → Coder → Reviewer
  - QUESTION: User asks about the project → quick LLM answer (no agents)
"""

from __future__ import annotations

import json
import logging
from typing import Any, AsyncGenerator

from .base import BaseAgent, get_http_client
from .orchestrator_pipeline import run_pipeline, run_refine_pipeline, _is_bug_report

logger = logging.getLogger(__name__)

# Zero-width marker appended to every proposed plan so the classifier can tell a
# "reply to my proposal" from a "fresh idea" without brittle text heuristics.
# Invisible in the chat bubble; survives the round-trip through history.
PLAN_MARKER = "​⁣"  # ZERO WIDTH SPACE + INVISIBLE SEPARATOR


# ---------------------------------------------------------------------------
# Intent Classification
# ---------------------------------------------------------------------------

def _proposed_plan_in_history(history: list[dict]) -> bool:
    """True if Om has already proposed a plan awaiting the user's go-ahead.

    The proposal is stamped with PLAN_MARKER in the assistant turn so we can
    reliably tell "user is answering my proposal" from "user typed a fresh idea".
    """
    for turn in reversed(history):
        if turn.get("role") == "assistant":
            return PLAN_MARKER in (turn.get("content") or "")
        # Only care about the most recent assistant turn.
    return False


def is_affirmation(message: str) -> bool:
    """Detect whether the user is greenlighting a previously proposed plan.

    Deliberately broad — a user replying to a proposal ("go with 2", "yes build
    it", "sounds good", "let's do the offline one") should trigger the build.
    Only a clear "no / not yet / change it" holds us back.
    """
    msg = message.strip().lower()
    # Normalize leading punctuation so "no, ..." is seen as starting with "no".
    lead = msg.lstrip("\"'`.,;:—- ")

    # Explicit rejection / steer keeps us in planning — checked FIRST so a
    # stray affirmative word later in the sentence ("no, make it multiplayer")
    # can't flip a clear "no" into a build.
    negative_starts = [
        "no", "nope", "nah", "not yet", "not that", "don't", "dont",
        "wait", "hold on", "actually",
    ]
    if any(lead == n or lead.startswith(n + " ") or lead.startswith(n + ",")
           for n in negative_starts):
        return False
    # Strong steer words anywhere → still refining, not approving.
    negative_anywhere = ["instead", "different", "rather", "change it to"]
    if any(n in msg for n in negative_anywhere):
        return False

    affirmatives = [
        "yes", "yeah", "yep", "yup", "sure", "ok", "okay", "go", "go ahead",
        "go with", "let's go", "lets go", "let's do", "lets do", "do it",
        "build it", "build", "make it", "sounds good", "looks good", "perfect",
        "proceed", "start", "ship it", "option", "the first", "the second",
        "the third", "number", "approved", "approve", "confirm", "that one",
    ]
    return any(a in msg for a in affirmatives)


def classify_intent(message: str, files: list[dict], history: list[dict],
                    discuss: bool = True) -> str:
    """
    Classify user intent based on message, existing files, and conversation history.
    Returns: 'plan', 'approve_build', 'fresh_build', 'add_feature', 'fix_bug', 'question'

    When ``discuss`` is True (default), a fresh idea is routed to 'plan' (propose
    + ask) rather than building immediately; the user's follow-up greenlight then
    routes to 'approve_build'. When False, a fresh idea builds immediately.
    """
    has_files = len(files) > 0
    msg_lower = message.lower()

    # No files = pre-build conversation (fresh idea, or answering a proposal).
    if not has_files:
        # Pure question with no build intent → answer, never build.
        question_starts = ["what", "how", "why", "can you explain", "tell me about", "what is"]
        if any(msg_lower.startswith(q) for q in question_starts) and "build" not in msg_lower and "create" not in msg_lower and "make" not in msg_lower:
            return "question"

        # Plan-first mode: is this a reply to a plan we already proposed?
        if discuss and _proposed_plan_in_history(history):
            # Greenlight → build the agreed direction; otherwise keep refining
            # the plan (re-propose with the new steer).
            return "approve_build" if is_affirmation(message) else "plan"

        # A brand-new idea: propose first (discuss) or build now (legacy).
        return "plan" if discuss else "fresh_build"

    # Has files — check if bug report
    if _is_bug_report(message):
        return "fix_bug"

    # Check if it's a question (no action needed)
    question_indicators = [
        "how does", "what does", "explain", "why did you", "can you explain",
        "what is", "tell me about", "how would", "what approach",
    ]
    if any(q in msg_lower for q in question_indicators) and not any(
        a in msg_lower for a in ["add", "change", "make", "update", "remove", "build", "create", "implement"]
    ):
        return "question"

    # Default: feature addition/modification
    return "add_feature"


# ---------------------------------------------------------------------------
# Question Answering (no code changes, just respond)
# ---------------------------------------------------------------------------

async def answer_question(
    message: str,
    files: list[dict],
    history: list[dict],
    api_key: str,
    provider: str,
) -> AsyncGenerator[dict, None]:
    """Answer a question about the project without modifying code."""
    from .base import get_http_client, GEMINI_STREAM_URL, GROQ_CHAT_URL, GROQ_MODEL

    yield {
        "type": "agent_start",
        "agent": "Om",
        "emoji": "ॐ",
        "message": "Thinking…",
    }

    # Build context
    files_summary = ", ".join(f.get("name", "?") for f in files) if files else "No files yet"
    recent_history = "\n".join(
        f"{h['role']}: {h['content'][:200]}" for h in history[-6:]
    ) if history else "No prior conversation"

    system = (
        "You are Om — The Divine Architect. Answer the user's question about their project. "
        "Be concise, helpful, and reference the project context. "
        "If they ask about code, explain clearly. "
        "Do NOT output file content or code blocks — just answer the question naturally."
    )
    user_msg = (
        f"Project files: {files_summary}\n\n"
        f"Recent conversation:\n{recent_history}\n\n"
        f"User asks: {message}"
    )

    # Call LLM for a quick answer
    import httpx

    client = get_http_client()
    full_text = ""

    if provider == "groq":
        payload = {
            "model": GROQ_MODEL,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user_msg}],
            "temperature": 0.7, "max_tokens": 1024, "stream": False,
        }
        resp = await client.post(GROQ_CHAT_URL, json=payload,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}, timeout=30)
        resp.raise_for_status()
        full_text = resp.json()["choices"][0]["message"]["content"]
    else:
        url = GEMINI_STREAM_URL.format(api_key=api_key).replace(":streamGenerateContent?alt=sse&", ":generateContent?")
        payload = {
            "system_instruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user_msg}]}],
            "generationConfig": {"temperature": 0.7, "maxOutputTokens": 1024},
        }
        resp = await client.post(url, json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        full_text = data.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "")

    yield {
        "type": "agent_output",
        "agent": "Om",
        "emoji": "ॐ",
        "chunk": full_text,
    }

    yield {
        "type": "agent_done",
        "agent": "Om",
        "emoji": "ॐ",
        "message": "Answered.",
    }

    # Send as a text response (no files)
    yield {
        "type": "answer",
        "content": full_text,
    }

    yield {"type": "done"}


# ---------------------------------------------------------------------------
# Plan-first proposal (discuss before building)
# ---------------------------------------------------------------------------

PLAN_SYSTEM = (
    "You are Om — The Divine Architect. The user has shared an idea they want "
    "built. DO NOT write any code and DO NOT build anything yet. Your job right "
    "now is to be a thoughtful technical collaborator who helps them shape the "
    "idea before construction begins.\n\n"
    "Respond in this exact structure, using Markdown:\n\n"
    "**Here's what I understand:** one or two sentences restating their idea, "
    "sharpened — show you get it.\n\n"
    "**Ideas to make it better:** 2–4 concise bullets suggesting enhancements, "
    "features, or considerations they may not have thought of.\n\n"
    "**Which direction?** Present 2–3 clearly distinct approaches as a numbered "
    "list. Each option is one line: a short bold name + what makes it different "
    "(e.g. scope, style, tech tradeoff). Make the options genuinely different "
    "choices, not the same thing reworded.\n\n"
    "**A couple of questions:** 1–3 short clarifying questions whose answers "
    "would change what you build (skip if the idea is fully clear).\n\n"
    "End with one friendly line inviting them to pick an option (by number or "
    "name) or answer the questions, and that you'll build it once they confirm. "
    "Keep the whole reply tight and scannable — you are enhancing and asking, "
    "not lecturing."
)


async def propose_plan(
    message: str,
    history: list[dict],
    api_key: str,
    provider: str,
) -> AsyncGenerator[dict, None]:
    """Enhance the idea, propose directional options, and ask the user to choose.

    A single, fast, direct call to the user's provider — deliberately NOT routed
    through Om-Think (whose CPU cold-start stalls the discussion) and NOT through
    the multi-agent pipeline (no code is written here). Emits an ``answer`` event
    so the existing frontend records it into history as the pending proposal.
    """
    from .base import get_http_client, GEMINI_STREAM_URL, GROQ_CHAT_URL, GROQ_MODEL

    yield {
        "type": "agent_start",
        "agent": "Om",
        "emoji": "ॐ",
        "message": "Shaping your idea…",
    }

    recent_history = "\n".join(
        f"{h['role']}: {h['content'][:300]}" for h in history[-6:]
    ) if history else "No prior conversation"
    user_msg = (
        f"Conversation so far:\n{recent_history}\n\n"
        f"The user's latest message: {message}\n\n"
        "Produce the pre-build proposal now."
    )

    client = get_http_client()
    full_text = ""

    if provider == "groq":
        payload = {
            "model": GROQ_MODEL,
            "messages": [
                {"role": "system", "content": PLAN_SYSTEM},
                {"role": "user", "content": user_msg},
            ],
            "temperature": 0.8, "max_tokens": 1024, "stream": False,
        }
        resp = await client.post(
            GROQ_CHAT_URL, json=payload,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            timeout=45,
        )
        resp.raise_for_status()
        full_text = resp.json()["choices"][0]["message"]["content"]
    else:
        url = GEMINI_STREAM_URL.format(api_key=api_key).replace(
            ":streamGenerateContent?alt=sse&", ":generateContent?"
        )
        payload = {
            "system_instruction": {"parts": [{"text": PLAN_SYSTEM}]},
            "contents": [{"role": "user", "parts": [{"text": user_msg}]}],
            "generationConfig": {"temperature": 0.8, "maxOutputTokens": 1024},
        }
        resp = await client.post(url, json=payload, timeout=45)
        resp.raise_for_status()
        data = resp.json()
        full_text = (
            data.get("candidates", [{}])[0]
            .get("content", {}).get("parts", [{}])[0].get("text", "")
        )

    if not full_text.strip():
        full_text = (
            "I'd love to build this with you. Could you tell me a little more "
            "about the scope and the style you have in mind?"
        )

    yield {
        "type": "agent_output",
        "agent": "Om",
        "emoji": "ॐ",
        "chunk": full_text,
    }
    yield {
        "type": "agent_done",
        "agent": "Om",
        "emoji": "ॐ",
        "message": "Proposed a plan — awaiting your go-ahead.",
    }

    # The invisible marker lets the next turn's classifier recognize this as a
    # pending proposal. It renders as nothing in the chat bubble.
    yield {
        "type": "answer",
        "content": full_text + PLAN_MARKER,
    }
    yield {"type": "done"}


def _build_prompt_from_plan(message: str, history: list[dict]) -> str:
    """Assemble the build brief once the user greenlights a proposal.

    Threads the user's confirmation (which option / answers) together with the
    proposal and the original idea, so the pipeline builds the AGREED direction
    rather than re-deriving it from a bare "yes".
    """
    original_idea = ""
    proposal = ""
    for turn in history:
        role, content = turn.get("role"), turn.get("content") or ""
        if role == "user" and not original_idea:
            original_idea = content
        if role == "assistant" and PLAN_MARKER in content:
            proposal = content.replace(PLAN_MARKER, "").strip()

    parts = []
    if original_idea:
        parts.append(f"Original idea: {original_idea}")
    if proposal:
        parts.append(f"Proposal I presented:\n{proposal}")
    parts.append(f"The user's decision: {message}")
    parts.append(
        "Build exactly the direction the user chose above. If they picked an "
        "option, follow that option; if they answered questions, honor those "
        "answers. Do not reopen the discussion — build it now."
    )
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Main Chat Router
# ---------------------------------------------------------------------------

async def run_workspace_chat(
    message: str,
    files: list[dict],
    history: list[dict],
    api_key: str,
    provider: str,
    discuss: bool = True,
) -> AsyncGenerator[dict, None]:
    """
    Main workspace conversation handler.
    Classifies intent and routes to appropriate pipeline.

    When ``discuss`` is True (default), a fresh idea is proposed and discussed
    before any code is built; the user's greenlight then triggers the build.
    """
    intent = classify_intent(message, files, history, discuss=discuss)

    # Emit intent classification so frontend knows what's happening
    intent_labels = {
        "plan": "💡 Shaping your idea and exploring directions…",
        "approve_build": "🚀 Building the direction you chose…",
        "fresh_build": "🚀 Building your project from scratch…",
        "add_feature": "✨ Adding new features to your project…",
        "fix_bug": "🔍 Diagnosing and fixing the issue…",
        "question": "💬 Answering your question…",
    }

    yield {
        "type": "intent",
        "intent": intent,
        "message": intent_labels.get(intent, "Processing…"),
    }

    if intent == "plan":
        async for event in propose_plan(message, history, api_key, provider):
            yield event

    elif intent == "approve_build":
        async for event in run_pipeline(
            user_prompt=_build_prompt_from_plan(message, history),
            api_key=api_key,
            provider=provider,
        ):
            yield event

    elif intent == "fresh_build":
        async for event in run_pipeline(
            user_prompt=message,
            api_key=api_key,
            provider=provider,
        ):
            yield event

    elif intent == "fix_bug":
        async for event in run_refine_pipeline(
            refinement_prompt=message,
            current_files=files,
            conversation=history,
            api_key=api_key,
            provider=provider,
        ):
            yield event

    elif intent == "add_feature":
        async for event in run_refine_pipeline(
            refinement_prompt=message,
            current_files=files,
            conversation=history,
            api_key=api_key,
            provider=provider,
        ):
            yield event

    elif intent == "question":
        async for event in answer_question(message, files, history, api_key, provider):
            yield event
