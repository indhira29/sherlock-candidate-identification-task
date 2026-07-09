"""
Turns the internal evidence ledger into a human-readable explanation
string. Kept template-based (no LLM call) so the prototype has zero
external dependencies -- but this is the natural place to instead pipe the
ranked contributions into an LLM prompt ("summarize why participant X was
selected as the candidate, in one sentence, for a recruiter to read") for
a more natural-language explanation in production.
"""

from typing import List, Optional
from .models import ParticipantSnapshot


def build_explanation(status: str, winner: Optional[ParticipantSnapshot],
                       runner_up: Optional[ParticipantSnapshot]) -> str:
    if winner is None:
        return "No participants are currently on the call."

    if status == "INSUFFICIENT_DATA":
        return (f"Leaning towards '{winner.display_name}' "
                f"({winner.probability*100:.0f}% relative) but not enough evidence has "
                f"accumulated yet (early in the call / few signals fired). Holding off on a "
                f"final lock.")

    reasons = "; ".join(winner.top_reasons[:3]) if winner.top_reasons else "weak default prior (fewest negative signals)"
    base = f"Selected '{winner.display_name}' as the candidate ({winner.probability*100:.0f}% confidence). Key evidence: {reasons}."

    if status == "AMBIGUOUS":
        ru = f" '{runner_up.display_name}' is a close second ({runner_up.probability*100:.0f}%) -- flagging for manual confirmation rather than guessing." if runner_up else ""
        return base + " However, confidence margin over the next-best participant is too small to lock automatically." + ru

    if status == "PROVISIONAL":
        return base + " Confidence is above the working threshold but will keep updating as more evidence (transcript, speaking time) arrives."

    # LOCKED
    return base + " Confidence and margin over all other participants are high enough to lock this decision."
