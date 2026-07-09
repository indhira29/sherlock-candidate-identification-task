"""
CandidateIdentifier: the main streaming engine.

Usage:
    engine = CandidateIdentifier(metadata)
    for event in event_stream:            # real-time: called from webhook handlers
        snapshot = engine.process_event(event)
        push_to_dashboard(snapshot)

Thread/async note: this class is intentionally synchronous and holds all
state in memory for a single meeting. For production scale (many
concurrent interviews) you'd run one instance per active meeting_id behind
a queue consumer -- see README "Scalability".
"""

from typing import Dict, List, Optional

from .models import (
    MeetingEvent, EventType, ParticipantState, ExternalMetadata,
    ConfidenceSnapshot, ParticipantSnapshot,
)
from .fusion import EvidenceLedger, relative_probabilities, sigmoid
from .explain import build_explanation
from . import signals as sig

# thresholds -- see README for how these would be calibrated on real data
LOCK_ABS_THRESHOLD = 0.85
LOCK_MARGIN_THRESHOLD = 0.25
PROVISIONAL_ABS_THRESHOLD = 0.55
MIN_EVENTS_FOR_DECISION = 3
AMBIGUOUS_MARGIN = 0.15


class CandidateIdentifier:
    def __init__(self, metadata: ExternalMetadata):
        self.metadata = metadata
        self.participants: Dict[str, ParticipantState] = {}
        self.ledgers: Dict[str, EvidenceLedger] = {}
        self.meeting_start_ts: Optional[float] = None
        self._events_processed = 0
        self.history: List[ConfidenceSnapshot] = []

    # -- event ingestion ----------------------------------------------------

    def _get_or_create(self, pid: str) -> ParticipantState:
        if pid not in self.participants:
            self.participants[pid] = ParticipantState(participant_id=pid)
            self.ledgers[pid] = EvidenceLedger(participant_id=pid)
        return self.participants[pid]

    def process_event(self, event: MeetingEvent) -> ConfidenceSnapshot:
        self._events_processed += 1
        if self.meeting_start_ts is None:
            self.meeting_start_ts = event.ts
        p = self._get_or_create(event.participant_id)

        if event.type == EventType.JOIN:
            p.joined_at = event.ts
            p.is_present = True
            name = event.data.get("display_name")
            if name:
                p.display_names.append(name)
            email = event.data.get("email")
            if email:
                p.email = email

        elif event.type == EventType.LEAVE:
            p.left_at = event.ts
            p.is_present = False

        elif event.type == EventType.NAME_CHANGE:
            new_name = event.data.get("display_name")
            if new_name:
                p.display_names.append(new_name)

        elif event.type == EventType.WEBCAM_ON:
            p.webcam_on = True

        elif event.type == EventType.WEBCAM_OFF:
            p.webcam_on = False

        elif event.type == EventType.SCREEN_SHARE_START:
            event.data["_share_start"] = event.ts  # local bookkeeping if needed later

        elif event.type == EventType.SCREEN_SHARE_END:
            start = event.data.get("_share_start")
            if start:
                p.screen_share_seconds += event.ts - start

        elif event.type == EventType.UTTERANCE:
            text = event.data.get("text", "")
            if text:
                p.utterances.append(text)

        elif event.type == EventType.SPEAKING_TICK:
            dur = event.data.get("seconds", 0.0)
            p.total_speaking_seconds += dur

        return self._recompute()

    # -- recompute all signals + fused confidence ----------------------------

    def _recompute(self) -> ConfidenceSnapshot:
        elapsed = 0.0
        if self.meeting_start_ts is not None:
            latest_ts = max((p.left_at or p.joined_at or self.meeting_start_ts)
                             for p in self.participants.values())
            elapsed = latest_ts - self.meeting_start_ts

        present = [p for p in self.participants.values() if p.is_present]
        pool = present if present else list(self.participants.values())

        for p in pool:
            ledger = self.ledgers[p.participant_id]
            ledger.update(sig.calendar_email_match(p, self.metadata))
            ledger.update(sig.interviewer_email_match(p, self.metadata))
            ledger.update(sig.email_domain(p, self.metadata))
            ledger.update(sig.display_name_match(p, self.metadata))
            ledger.update(sig.display_name_matches_interviewer(p, self.metadata))
            ledger.update(sig.generic_unauthenticated_device_name(p))
            ledger.update(sig.transcript_role_pattern(p))
            ledger.update(sig.join_timing(p, self.metadata))
            ledger.update(sig.speaking_time_share(p, pool, elapsed))

        ledgers_in_pool = [self.ledgers[p.participant_id] for p in pool]
        rel_probs = relative_probabilities(ledgers_in_pool)

        snapshots: List[ParticipantSnapshot] = []
        for p in pool:
            ledger = self.ledgers[p.participant_id]
            snapshots.append(ParticipantSnapshot(
                participant_id=p.participant_id,
                display_name=p.current_name,
                probability=rel_probs.get(p.participant_id, 0.0),
                raw_log_odds=ledger.log_odds,
                top_reasons=ledger.top_reasons(),
                is_present=p.is_present,
            ))
        snapshots.sort(key=lambda s: s.probability, reverse=True)

        status, top, runner_up = self._decide(snapshots, elapsed)
        explanation = build_explanation(status, top, runner_up)

        snap = ConfidenceSnapshot(
            ts=self.meeting_start_ts + elapsed if self.meeting_start_ts else 0.0,
            status=status,
            top_candidate_id=top.participant_id if top else None,
            participants=snapshots,
            explanation=explanation,
        )
        self.history.append(snap)
        return snap

    def _decide(self, snapshots: List[ParticipantSnapshot], elapsed: float):
        if not snapshots:
            return "INSUFFICIENT_DATA", None, None
        top = snapshots[0]
        runner_up = snapshots[1] if len(snapshots) > 1 else None
        margin = top.probability - (runner_up.probability if runner_up else 0.0)
        abs_conf = sigmoid(top.raw_log_odds)

        if self._events_processed < MIN_EVENTS_FOR_DECISION:
            return "INSUFFICIENT_DATA", top, runner_up

        if abs_conf >= LOCK_ABS_THRESHOLD and margin >= LOCK_MARGIN_THRESHOLD:
            return "LOCKED", top, runner_up

        if margin < AMBIGUOUS_MARGIN and len(snapshots) > 1:
            return "AMBIGUOUS", top, runner_up

        if abs_conf >= PROVISIONAL_ABS_THRESHOLD:
            return "PROVISIONAL", top, runner_up

        return "INSUFFICIENT_DATA", top, runner_up
