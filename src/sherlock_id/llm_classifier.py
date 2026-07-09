"""
Optional LLM-backed replacement for the heuristic transcript classifier in
signals.py. Not wired into the default engine (which stays dependency-free
and fully offline for this prototype), but shows how you'd swap in a real
model for production quality.

To use: set ANTHROPIC_API_KEY, then in engine.py replace
`sig.transcript_role_pattern(p)` with `llm_role_signal(p)`.
"""

import os
import json
from typing import List
from .models import ParticipantState, SignalResult

_SYSTEM_PROMPT = """You classify a batch of transcript turns from ONE meeting
participant. For each turn, decide if it reads more like something an
INTERVIEWER would say (asking questions, giving instructions, evaluating)
or something a CANDIDATE would say (answering, describing their own
experience). Some turns are NEUTRAL/small talk.

Return strict JSON: {"interviewer": <count>, "candidate": <count>, "neutral": <count>}
No prose, no markdown fences."""


def llm_role_signal(p: ParticipantState, max_turns: int = 20) -> SignalResult:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key or len(p.utterances) < 2:
        return SignalResult("transcript_role_pattern_llm", 0.0, "LLM classifier unavailable or insufficient data", fired=False)

    try:
        import anthropic  # optional dependency, only imported if key present
    except ImportError:
        return SignalResult("transcript_role_pattern_llm", 0.0, "anthropic SDK not installed", fired=False)

    client = anthropic.Anthropic(api_key=api_key)
    turns = p.utterances[-max_turns:]
    user_content = "\n".join(f"- {t}" for t in turns)

    resp = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=200,
        system=_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_content}],
    )
    text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
    try:
        counts = json.loads(text)
    except json.JSONDecodeError:
        return SignalResult("transcript_role_pattern_llm", 0.0, "LLM returned unparseable output", fired=False)

    decisive = counts.get("interviewer", 0) + counts.get("candidate", 0)
    if decisive == 0:
        return SignalResult("transcript_role_pattern_llm", 0.0, "LLM found no decisive turns", fired=False)
    cand_ratio = counts["candidate"] / decisive
    if cand_ratio >= 0.65:
        return SignalResult("transcript_role_pattern_llm", 2.2,
                             f"LLM classified speech as answer-dominant ({counts})")
    if cand_ratio <= 0.35:
        return SignalResult("transcript_role_pattern_llm", -2.6,
                             f"LLM classified speech as question-dominant ({counts})")
    return SignalResult("transcript_role_pattern_llm", 0.0, "LLM found mixed pattern", fired=False)
