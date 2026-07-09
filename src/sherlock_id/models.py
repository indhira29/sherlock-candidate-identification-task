"""
Core data models shared across the Sherlock candidate-identification engine.

These are intentionally decoupled from any specific video platform (Zoom /
Meet / Teams). A thin adapter layer (not included here, see README) would
translate platform webhooks/SDK callbacks into MeetingEvent objects.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, List, Dict, Any


class EventType(str, Enum):
    JOIN = "join"
    LEAVE = "leave"
    NAME_CHANGE = "name_change"
    WEBCAM_ON = "webcam_on"
    WEBCAM_OFF = "webcam_off"
    SCREEN_SHARE_START = "screen_share_start"
    SCREEN_SHARE_END = "screen_share_end"
    UTTERANCE = "utterance"        # one speaker-attributed transcript turn
    SPEAKING_TICK = "speaking_tick"  # periodic "who is speaking right now" sample


@dataclass
class MeetingEvent:
    ts: float                      # seconds since meeting start
    type: EventType
    participant_id: str
    data: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ParticipantState:
    participant_id: str
    display_names: List[str] = field(default_factory=list)
    email: Optional[str] = None
    joined_at: Optional[float] = None
    left_at: Optional[float] = None
    webcam_on: bool = False
    total_speaking_seconds: float = 0.0
    utterances: List[str] = field(default_factory=list)
    screen_share_seconds: float = 0.0
    is_present: bool = True

    @property
    def current_name(self) -> Optional[str]:
        return self.display_names[-1] if self.display_names else None


@dataclass
class ExternalMetadata:
    """Everything Sherlock can pull from the ATS / calendar invite before
    the call even starts. All fields are optional because in practice this
    data is frequently missing, wrong, or incomplete."""
    candidate_name: Optional[str] = None
    candidate_email: Optional[str] = None
    interviewer_names: List[str] = field(default_factory=list)
    interviewer_emails: List[str] = field(default_factory=list)
    scheduled_start: Optional[float] = None
    scheduled_duration_s: Optional[float] = None
    company_domain: Optional[str] = None  # e.g. "sherlock.sh" -> interviewer emails end in this


@dataclass
class SignalResult:
    """The output of a single weak-signal detector for a single participant
    at a single point in time."""
    name: str
    llr: float              # log-likelihood-ratio contribution (can be +/-)
    explanation: str
    fired: bool = True       # False = signal had nothing to say (neutral / no data yet)


@dataclass
class ParticipantSnapshot:
    participant_id: str
    display_name: Optional[str]
    probability: float           # normalized relative probability (softmax across participants)
    raw_log_odds: float          # un-normalized cumulative evidence
    top_reasons: List[str]       # human readable, sorted by |contribution|
    is_present: bool


@dataclass
class ConfidenceSnapshot:
    ts: float
    status: str                  # INSUFFICIENT_DATA | AMBIGUOUS | PROVISIONAL | LOCKED
    top_candidate_id: Optional[str]
    participants: List[ParticipantSnapshot]
    explanation: str
