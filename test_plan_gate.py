"""Tests for the plan-first (discuss → confirm → build) gate in workspace_chat.

Pure classifier logic — no network / API key needed. Run: python3 test_plan_gate.py
"""

from agents.workspace_chat import (
    classify_intent,
    is_affirmation,
    _proposed_plan_in_history,
    _build_prompt_from_plan,
    PLAN_MARKER,
)

_passed = 0
_failed = 0


def check(label, got, want):
    global _passed, _failed
    if got == want:
        _passed += 1
        print(f"PASS {label}")
    else:
        _failed += 1
        print(f"FAIL {label}: got {got!r}, want {want!r}")


# A proposal turn as it comes back in history (marker appended by propose_plan).
PROPOSAL = "Here's what I understand: a snake game...\n1. **Classic** ...\n2. **Modern** ..." + PLAN_MARKER


# --- fresh idea, discuss ON (default) → plan, not build --------------------
check("fresh idea defaults to plan",
      classify_intent("build me a snake game", [], []), "plan")
check("fresh idea 'todo app' → plan",
      classify_intent("a todo app with dark mode", [], []), "plan")

# --- discuss OFF → legacy immediate build ----------------------------------
check("discuss=False → fresh_build",
      classify_intent("build me a snake game", [], [], discuss=False), "fresh_build")

# --- pure question still answers, never builds -----------------------------
check("question stays question (discuss on)",
      classify_intent("what is this project?", [], []), "question")

# --- replying to a proposal ------------------------------------------------
hist_with_plan = [
    {"role": "user", "content": "build me a snake game"},
    {"role": "assistant", "content": PROPOSAL},
]
check("greenlight after plan → approve_build",
      classify_intent("go with option 2", [], hist_with_plan), "approve_build")
check("'yes build it' → approve_build",
      classify_intent("yes build it", [], hist_with_plan), "approve_build")
check("'sounds good' → approve_build",
      classify_intent("sounds good", [], hist_with_plan), "approve_build")
check("rejection re-plans, not build",
      classify_intent("no, make it multiplayer instead", [], hist_with_plan), "plan")
check("more questions from user re-plans",
      classify_intent("can it work offline?", [], hist_with_plan), "plan")

# --- affirmation detector edge cases ---------------------------------------
check("'go with the first one' affirms", is_affirmation("go with the first one"), True)
check("'the second' affirms", is_affirmation("the second"), True)
check("'yes' affirms", is_affirmation("yes"), True)
check("'no' does not affirm", is_affirmation("no"), False)
check("'not yet' does not affirm", is_affirmation("not yet"), False)
check("'change the colors' does not affirm", is_affirmation("change the colors"), False)

# --- proposal detection ----------------------------------------------------
check("detects pending proposal", _proposed_plan_in_history(hist_with_plan), True)
check("no proposal in plain history",
      _proposed_plan_in_history([{"role": "user", "content": "hi"}]), False)
check("only most-recent assistant counts",
      _proposed_plan_in_history([
          {"role": "assistant", "content": PROPOSAL},
          {"role": "user", "content": "actually wait"},
          {"role": "assistant", "content": "sure, tell me more"},  # no marker
      ]), False)

# --- build brief assembly threads idea + proposal + decision ---------------
brief = _build_prompt_from_plan("go with option 2", hist_with_plan)
check("brief carries original idea", "snake game" in brief, True)
check("brief carries the decision", "option 2" in brief, True)
check("brief strips the invisible marker", PLAN_MARKER not in brief, True)
check("brief includes the proposal text", "Classic" in brief, True)

# --- with files, behavior is unchanged (feature / bug), discuss irrelevant --
files = [{"name": "index.html", "content": "<html></html>"}]
check("with files: feature add unaffected",
      classify_intent("add a scoreboard", files, []), "add_feature")
check("with files: bug report unaffected",
      classify_intent("the game is broken, nothing happens", files, []), "fix_bug")

print(f"\n{_passed} passed, {_failed} failed")
raise SystemExit(1 if _failed else 0)
