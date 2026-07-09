"""
Evidence fusion.

Approach: naive-Bayes log-odds accumulation.
    posterior_log_odds(p) = prior_log_odds + sum(LLR_i for each fired signal i)

Then:
  * absolute probability per participant = sigmoid(log_odds)   -> "how sure
    am I, in isolation, that this specific person is the candidate"
  * relative probability across all present participants = softmax(log_odds)
    -> "if exactly one of the people currently on the call is the
    candidate, how should belief be distributed among them"

We surface BOTH. The relative distribution is what drives the final
decision (exactly one candidate must be chosen among participants), while
the absolute probability is what lets us say "I genuinely don't have
enough evidence yet" instead of overconfidently picking a winner among
uniformly weak candidates.
"""

import math
from dataclasses import dataclass, field
from typing import Dict, List

from .models import SignalResult

PRIOR_LOG_ODDS = -1.0  # mild prior against any random participant being the candidate
                        # (most calls have 1 candidate among N participants)

# Evidence "decays" very slightly is NOT applied here -- we treat all
# accumulated evidence as persistent for the duration of one meeting,
# because e.g. "this participant's email matches the interviewer" doesn't
# stop being true just because time passed. Time-windowed re-weighting of
# speaking-share signals is instead handled by recomputing that signal
# fresh from cumulative totals on every tick (see signals.speaking_time_share).


def sigmoid(x: float) -> float:
    try:
        return 1.0 / (1.0 + math.exp(-x))
    except OverflowError:
        return 0.0 if x < 0 else 1.0


@dataclass
class EvidenceLedger:
    """Per-participant accumulated evidence, keyed by signal name so a
    signal's contribution can be *replaced* (not double counted) when it
    is recomputed on a later event."""
    participant_id: str
    contributions: Dict[str, SignalResult] = field(default_factory=dict)

    def update(self, result: SignalResult):
        if result.fired:
            self.contributions[result.name] = result
        # if not fired, we deliberately keep any previous value for that
        # signal (e.g. speaking_share doesn't un-fire just because a
        # single tick had no new data)

    @property
    def log_odds(self) -> float:
        return PRIOR_LOG_ODDS + sum(r.llr for r in self.contributions.values())

    def top_reasons(self, k: int = 4) -> List[str]:
        ranked = sorted(self.contributions.values(), key=lambda r: abs(r.llr), reverse=True)
        return [f"{'+' if r.llr >= 0 else ''}{r.llr:.1f}  {r.explanation}" for r in ranked[:k] if abs(r.llr) > 1e-6]


def relative_probabilities(ledgers: List[EvidenceLedger]) -> Dict[str, float]:
    if not ledgers:
        return {}
    max_lo = max(l.log_odds for l in ledgers)
    exps = {l.participant_id: math.exp(l.log_odds - max_lo) for l in ledgers}
    z = sum(exps.values()) or 1e-9
    return {pid: v / z for pid, v in exps.items()}
