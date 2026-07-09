"""
Synthetic meeting scenarios. Each returns (ExternalMetadata, List[MeetingEvent],
expected_candidate_participant_id_or_None).

expected=None means the scenario is designed to legitimately stay AMBIGUOUS
(there genuinely isn't enough signal) -- the test suite checks for that
status rather than a specific winner.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from sherlock_id.models import MeetingEvent, EventType as E, ExternalMetadata


def scenario_baseline():
    """Simplest case: everyone's name is correct and unambiguous."""
    meta = ExternalMetadata(
        candidate_name="Jordan Lee",
        candidate_email="jordan.lee@gmail.com",
        interviewer_names=["Priya Nair"],
        interviewer_emails=["priya@sherlock.sh"],
        scheduled_start=0.0,
        company_domain="sherlock.sh",
    )
    events = [
        MeetingEvent(0, E.JOIN, "P1", {"display_name": "Priya Nair", "email": "priya@sherlock.sh"}),
        MeetingEvent(5, E.JOIN, "P2", {"display_name": "Jordan Lee", "email": "jordan.lee@gmail.com"}),
        MeetingEvent(10, E.UTTERANCE, "P1", {"text": "Hi Jordan, thanks for joining. Can you walk me through your background?"}),
        MeetingEvent(40, E.UTTERANCE, "P2", {"text": "Sure, I worked at Acme Corp for three years as a backend engineer."}),
        MeetingEvent(80, E.UTTERANCE, "P1", {"text": "Great, and why are you interested in this role?"}),
        MeetingEvent(110, E.UTTERANCE, "P2", {"text": "I think the mission around fraud detection is really compelling to me."}),
        MeetingEvent(150, E.SPEAKING_TICK, "P1", {"seconds": 40}),
        MeetingEvent(150, E.SPEAKING_TICK, "P2", {"seconds": 90}),
    ]
    return meta, events, "P2"


def scenario_generic_device_name_and_wrong_calendar_name():
    """Candidate joins as 'MacBook Pro' with no email (unauthenticated).
    The interviewer typed the candidate's name wrong in the ATS ('Jon Lee'
    instead of 'Jordan Lee'), so exact name-matching is unreliable.
    Two interviewers are present. System must rely on elimination +
    speech pattern + generic device name, not on name matching."""
    meta = ExternalMetadata(
        candidate_name="Jon Lee",  # <- typo'd by recruiter, doesn't match well
        candidate_email=None,       # not on file
        interviewer_names=["Priya Nair", "Sam Osei"],
        interviewer_emails=["priya@sherlock.sh", "sam@sherlock.sh"],
        scheduled_start=0.0,
        company_domain="sherlock.sh",
    )
    events = [
        MeetingEvent(0, E.JOIN, "P1", {"display_name": "Priya Nair", "email": "priya@sherlock.sh"}),
        MeetingEvent(2, E.JOIN, "P2", {"display_name": "Sam Osei", "email": "sam@sherlock.sh"}),
        MeetingEvent(8, E.JOIN, "P3", {"display_name": "MacBook Pro"}),  # no email
        MeetingEvent(15, E.UTTERANCE, "P1", {"text": "Welcome! Could you tell me about your last project?"}),
        MeetingEvent(45, E.UTTERANCE, "P3", {"text": "Yeah so I led the migration to a microservices architecture at my last job."}),
        MeetingEvent(90, E.UTTERANCE, "P2", {"text": "How did you handle rollback strategy?"}),
        MeetingEvent(120, E.UTTERANCE, "P3", {"text": "I used blue-green deployments, so I could roll back instantly."}),
        MeetingEvent(160, E.UTTERANCE, "P1", {"text": "Let's move on to the next question about system design."}),
        MeetingEvent(200, E.SPEAKING_TICK, "P1", {"seconds": 60}),
        MeetingEvent(200, E.SPEAKING_TICK, "P2", {"seconds": 30}),
        MeetingEvent(200, E.SPEAKING_TICK, "P3", {"seconds": 150}),
        MeetingEvent(320, E.SPEAKING_TICK, "P1", {"seconds": 40}),
        MeetingEvent(320, E.SPEAKING_TICK, "P3", {"seconds": 120}),
    ]
    return meta, events, "P3"


def scenario_mid_call_rename():
    """Candidate initially joined under a casual nickname/handle, then
    updates their display name mid-call to their real name."""
    meta = ExternalMetadata(
        candidate_name="Amara Okafor",
        candidate_email="amara.okafor@outlook.com",
        interviewer_names=["Priya Nair"],
        interviewer_emails=["priya@sherlock.sh"],
        scheduled_start=0.0,
        company_domain="sherlock.sh",
    )
    events = [
        MeetingEvent(0, E.JOIN, "P1", {"display_name": "Priya Nair", "email": "priya@sherlock.sh"}),
        MeetingEvent(3, E.JOIN, "P2", {"display_name": "ammu_codes"}),  # nickname, no email yet
        MeetingEvent(20, E.UTTERANCE, "P1", {"text": "Hi, can you tell me a bit about yourself?"}),
        MeetingEvent(50, E.UTTERANCE, "P2", {"text": "Sure, my experience is mostly in frontend development."}),
        MeetingEvent(70, E.NAME_CHANGE, "P2", {"display_name": "Amara Okafor"}),  # renames mid-call
        MeetingEvent(90, E.UTTERANCE, "P1", {"text": "What frameworks have you used?"}),
        MeetingEvent(110, E.UTTERANCE, "P2", {"text": "I've worked with React and Vue extensively."}),
        MeetingEvent(150, E.SPEAKING_TICK, "P1", {"seconds": 40}),
        MeetingEvent(150, E.SPEAKING_TICK, "P2", {"seconds": 80}),
    ]
    return meta, events, "P2"


def scenario_silent_observer():
    """A recruiter silently joins to observe, never speaks, generic-ish
    name. Should NOT be mistaken for the candidate even though they're
    unauthenticated and their name doesn't match an interviewer either."""
    meta = ExternalMetadata(
        candidate_name="Diego Fernandez",
        candidate_email="diego.f@gmail.com",
        interviewer_names=["Priya Nair"],
        interviewer_emails=["priya@sherlock.sh"],
        scheduled_start=0.0,
        company_domain="sherlock.sh",
    )
    events = [
        MeetingEvent(0, E.JOIN, "P1", {"display_name": "Priya Nair", "email": "priya@sherlock.sh"}),
        MeetingEvent(4, E.JOIN, "P2", {"display_name": "Diego Fernandez", "email": "diego.f@gmail.com"}),
        MeetingEvent(6, E.JOIN, "P3", {"display_name": "iPad"}),  # silent observer, generic name
        MeetingEvent(20, E.UTTERANCE, "P1", {"text": "Thanks for joining, can you introduce yourself?"}),
        MeetingEvent(50, E.UTTERANCE, "P2", {"text": "I worked at a fintech startup for two years."}),
        MeetingEvent(400, E.SPEAKING_TICK, "P1", {"seconds": 90}),
        MeetingEvent(400, E.SPEAKING_TICK, "P2", {"seconds": 180}),
        MeetingEvent(400, E.SPEAKING_TICK, "P3", {"seconds": 0}),  # never speaks
    ]
    return meta, events, "P2"


def scenario_genuinely_ambiguous():
    """No calendar data at all, both participants have neutral generic
    names, minimal transcript, short call. System should refuse to
    over-commit and report AMBIGUOUS rather than guessing confidently."""
    meta = ExternalMetadata(
        candidate_name=None,
        candidate_email=None,
        interviewer_names=[],
        interviewer_emails=[],
        scheduled_start=0.0,
        company_domain=None,
    )
    events = [
        MeetingEvent(0, E.JOIN, "P1", {"display_name": "User 1"}),
        MeetingEvent(2, E.JOIN, "P2", {"display_name": "User 2"}),
        MeetingEvent(10, E.UTTERANCE, "P1", {"text": "Hello."}),
        MeetingEvent(15, E.UTTERANCE, "P2", {"text": "Hi there."}),
    ]
    return meta, events, None


ALL_SCENARIOS = {
    "baseline": scenario_baseline,
    "generic_device_wrong_name_multi_interviewer": scenario_generic_device_name_and_wrong_calendar_name,
    "mid_call_rename": scenario_mid_call_rename,
    "silent_observer": scenario_silent_observer,
    "genuinely_ambiguous": scenario_genuinely_ambiguous,
}
