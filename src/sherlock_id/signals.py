"""
Weak-signal detectors.

Design principle: NO single signal is trusted. Each detector below looks at
one narrow slice of evidence and returns a log-likelihood-ratio (LLR)
contribution: how much more (or less) likely this participant is to be the
"candidate" vs. "not the candidate" (interviewer / observer / bot) given
this piece of evidence, and NOTHING else.

LLRs are summed across signals (naive-Bayes style, i.e. assuming
conditional independence between signals given the true label -- a
reasonable approximation for weak, heterogeneous evidence) by fusion.py.

Positive LLR  -> evidence FOR "this participant is the candidate"
Negative LLR  -> evidence AGAINST it (i.e. more likely interviewer/observer)
Zero / fired=False -> signal has no opinion yet (e.g. no data available)

All magnitudes are hand-tuned placeholders for the prototype. In
production these would be the *coefficients of a calibrated logistic
regression* trained on labeled call transcripts (see README, "What I'd
improve next").
"""

import re
from difflib import SequenceMatcher
from typing import List, Optional

from .models import ParticipantState, ExternalMetadata, SignalResult


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _norm(s: Optional[str]) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def _name_similarity(a: Optional[str], b: Optional[str]) -> float:
    """Cheap dependency-free fuzzy string similarity in [0, 1]."""
    a, b = _norm(a), _norm(b)
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


GENERIC_DEVICE_PATTERNS = [
    r"^macbook", r"^ipad", r"^iphone", r"^android", r"^windows", r"^pc$",
    r"^dell", r"^lenovo", r"^hp\s", r"^surface", r"^my meeting$",
    r"^ipad of", r"^guest\s?\d*$", r"^zoom user", r"^participant\s?\d*$",
]

QUESTION_STARTERS = (
    "tell me", "can you", "could you", "what", "why", "how", "walk me",
    "let's start", "let's begin", "next question", "give me an example",
    "describe a time", "where do you", "when did", "do you have",
)

ANSWER_MARKERS = (
    "i have", "i worked", "in my previous", "my experience", "i think",
    "i built", "i led", "i was responsible", "i used", "so basically",
    "i'd say", "i would say", "my role was",
)


# ---------------------------------------------------------------------------
# signal detectors
# ---------------------------------------------------------------------------

def calendar_email_match(p: ParticipantState, meta: ExternalMetadata) -> SignalResult:
    if not p.email or not meta.candidate_email:
        return SignalResult("calendar_email_exact", 0.0, "no email to compare", fired=False)
    if _norm(p.email) == _norm(meta.candidate_email):
        return SignalResult(
            "calendar_email_exact", 4.6,
            f"joined authenticated email '{p.email}' matches candidate email on file"
        )
    return SignalResult("calendar_email_exact", 0.0, "email present but does not match candidate", fired=False)


def interviewer_email_match(p: ParticipantState, meta: ExternalMetadata) -> SignalResult:
    if not p.email or not meta.interviewer_emails:
        return SignalResult("interviewer_email_exact", 0.0, "no email to compare", fired=False)
    for ie in meta.interviewer_emails:
        if _norm(p.email) == _norm(ie):
            return SignalResult(
                "interviewer_email_exact", -4.6,
                f"joined authenticated email '{p.email}' matches a known interviewer"
            )
    return SignalResult("interviewer_email_exact", 0.0, "no interviewer email match", fired=False)


def email_domain(p: ParticipantState, meta: ExternalMetadata) -> SignalResult:
    if not p.email or not meta.company_domain:
        return SignalResult("email_domain", 0.0, "no email/domain to compare", fired=False)
    domain = p.email.split("@")[-1].lower()
    if domain == meta.company_domain.lower():
        return SignalResult(
            "email_domain", -2.0,
            f"email domain '@{domain}' matches company domain -> likely internal staff"
        )
    return SignalResult(
        "email_domain", 1.4,
        f"email domain '@{domain}' is external to the company -> consistent with an outside candidate"
    )


def display_name_match(p: ParticipantState, meta: ExternalMetadata) -> SignalResult:
    name = p.current_name
    if not name or not meta.candidate_name:
        return SignalResult("name_fuzzy_match", 0.0, "no name to compare", fired=False)
    sim = _name_similarity(name, meta.candidate_name)
    if sim >= 0.85:
        return SignalResult("name_fuzzy_match", 2.6, f"display name '{name}' closely matches candidate name on file ({sim:.2f})")
    if sim >= 0.55:
        return SignalResult("name_fuzzy_match", 1.1, f"display name '{name}' partially matches candidate name ({sim:.2f}) -- could be a nickname")
    return SignalResult("name_fuzzy_match", 0.0, f"display name '{name}' does not resemble candidate name ({sim:.2f})", fired=False)


def display_name_matches_interviewer(p: ParticipantState, meta: ExternalMetadata) -> SignalResult:
    name = p.current_name
    if not name or not meta.interviewer_names:
        return SignalResult("name_matches_interviewer", 0.0, "no data", fired=False)
    best = max((_name_similarity(name, iname) for iname in meta.interviewer_names), default=0.0)
    if best >= 0.85:
        return SignalResult("name_matches_interviewer", -2.8, f"display name '{name}' closely matches a listed interviewer name")
    return SignalResult("name_matches_interviewer", 0.0, "no interviewer name match", fired=False)


def generic_unauthenticated_device_name(p: ParticipantState) -> SignalResult:
    name = (p.current_name or "").strip().lower()
    if not name:
        return SignalResult("generic_device_name", 0.0, "no name yet", fired=False)
    if p.email:
        # authenticated join -> this heuristic doesn't apply
        return SignalResult("generic_device_name", 0.0, "participant authenticated with email", fired=False)
    if any(re.search(pat, name) for pat in GENERIC_DEVICE_PATTERNS):
        return SignalResult(
            "generic_device_name", 0.9,
            f"joined unauthenticated with a generic device name ('{p.current_name}') -- "
            f"typical of an external guest dialing in from a personal machine, not company SSO"
        )
    return SignalResult("generic_device_name", 0.0, "not a recognizable generic device name", fired=False)


def speaking_time_share(p: ParticipantState, all_participants: List[ParticipantState], meeting_elapsed_s: float) -> SignalResult:
    if meeting_elapsed_s < 60:
        return SignalResult("speaking_share", 0.0, "too early in the call to judge speaking share", fired=False)
    total = sum(x.total_speaking_seconds for x in all_participants) or 1e-6
    share = p.total_speaking_seconds / total
    if share < 0.03 and meeting_elapsed_s > 300:
        return SignalResult(
            "speaking_share", -3.2,
            f"has spoken only {share*100:.1f}% of total floor time after {meeting_elapsed_s/60:.0f} min "
            f"-- consistent with a silent observer, not the candidate"
        )
    if 0.10 <= share <= 0.75:
        return SignalResult("speaking_share", 0.5, f"speaking share ({share*100:.0f}%) is in the normal range for an active participant")
    return SignalResult("speaking_share", 0.0, f"speaking share {share*100:.0f}% inconclusive on its own", fired=False)


def _classify_utterance(text: str) -> str:
    t = text.strip().lower()
    if t.endswith("?") or any(t.startswith(q) for q in QUESTION_STARTERS):
        return "interviewer"
    if any(m in t for m in ANSWER_MARKERS):
        return "candidate"
    return "neutral"


def transcript_role_pattern(p: ParticipantState) -> SignalResult:
    """Heuristic role classifier. In production this slot is filled by an
    LLM classifier (few-shot prompt: 'is this turn more likely asked BY an
    interviewer or ANSWERED by a candidate?') -- see llm_classifier.py stub.
    Kept as a fast, dependency-free heuristic here so the prototype runs
    with zero external calls."""
    if len(p.utterances) < 2:
        return SignalResult("transcript_role_pattern", 0.0, "not enough transcript yet", fired=False)
    counts = {"interviewer": 0, "candidate": 0, "neutral": 0}
    for u in p.utterances:
        counts[_classify_utterance(u)] += 1
    decisive = counts["interviewer"] + counts["candidate"]
    if decisive == 0:
        return SignalResult("transcript_role_pattern", 0.0, "utterances too neutral to classify", fired=False)
    cand_ratio = counts["candidate"] / decisive
    if cand_ratio >= 0.65:
        return SignalResult(
            "transcript_role_pattern", 1.9,
            f"speech pattern is answer-dominant ({counts['candidate']} answer-style vs "
            f"{counts['interviewer']} question-style turns) -- consistent with being interviewed"
        )
    if cand_ratio <= 0.35:
        return SignalResult(
            "transcript_role_pattern", -2.3,
            f"speech pattern is question-dominant ({counts['interviewer']} question-style vs "
            f"{counts['candidate']} answer-style turns) -- consistent with conducting the interview"
        )
    return SignalResult("transcript_role_pattern", 0.0, "mixed question/answer pattern, inconclusive", fired=False)


def join_timing(p: ParticipantState, meta: ExternalMetadata) -> SignalResult:
    if p.joined_at is None or meta.scheduled_start is None:
        return SignalResult("join_timing", 0.0, "no schedule data", fired=False)
    delta = p.joined_at - meta.scheduled_start
    if -120 <= delta <= 180:
        return SignalResult("join_timing", 0.3, "joined close to the scheduled start time")
    return SignalResult("join_timing", 0.0, "join time not particularly informative", fired=False)


ALL_PARTICIPANT_LEVEL_SIGNALS = [
    calendar_email_match,
    interviewer_email_match,
    email_domain,
    display_name_match,
    display_name_matches_interviewer,
    generic_unauthenticated_device_name,
    transcript_role_pattern,
    join_timing,
]
