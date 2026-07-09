import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "simulate"))

import pytest
from sherlock_id.engine import CandidateIdentifier
from scenarios import ALL_SCENARIOS


@pytest.mark.parametrize("name,fn", list(ALL_SCENARIOS.items()))
def test_scenario_reaches_expected_outcome(name, fn):
    meta, events, expected = fn()
    engine = CandidateIdentifier(meta)
    snap = None
    for ev in events:
        snap = engine.process_event(ev)

    if expected is None:
        assert snap.status == "AMBIGUOUS", (
            f"[{name}] expected AMBIGUOUS but got {snap.status} "
            f"(top={snap.top_candidate_id})"
        )
    else:
        assert snap.top_candidate_id == expected, (
            f"[{name}] expected top candidate {expected} but got "
            f"{snap.top_candidate_id} (status={snap.status})"
        )


def test_probabilities_sum_to_one_when_participants_present():
    meta, events, _ = ALL_SCENARIOS["baseline"]()
    engine = CandidateIdentifier(meta)
    for ev in events:
        snap = engine.process_event(ev)
    total = sum(p.probability for p in snap.participants)
    assert abs(total - 1.0) < 1e-6


def test_no_participants_does_not_crash():
    from sherlock_id.models import ExternalMetadata
    engine = CandidateIdentifier(ExternalMetadata())
    assert engine.history == []


def test_leaving_participant_is_excluded_from_relative_pool_but_state_retained():
    import sys as _s
    from sherlock_id.models import MeetingEvent, EventType as E, ExternalMetadata
    meta = ExternalMetadata(candidate_name="Alice", candidate_email="alice@gmail.com",
                             interviewer_names=["Bob"], interviewer_emails=["bob@co.com"],
                             company_domain="co.com")
    engine = CandidateIdentifier(meta)
    engine.process_event(MeetingEvent(0, E.JOIN, "P1", {"display_name": "Bob", "email": "bob@co.com"}))
    engine.process_event(MeetingEvent(1, E.JOIN, "P2", {"display_name": "Alice", "email": "alice@gmail.com"}))
    snap = engine.process_event(MeetingEvent(2, E.LEAVE, "P2", {}))
    # P2 left -> should not appear in the *relative* pool used for the decision
    ids_present = [p.participant_id for p in snap.participants]
    assert "P2" not in ids_present
    # but its state (including accumulated evidence) is retained internally
    assert "P2" in engine.participants
    assert engine.ledgers["P2"].log_odds != 0
