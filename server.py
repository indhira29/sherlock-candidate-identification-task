"""
Minimal real-time server.

This demonstrates how the engine would sit in production: a webhook
receiver ingests platform events (Zoom/Meet/Teams webhooks) and pushes
them into a live CandidateIdentifier instance; a Server-Sent-Events stream
lets a dashboard subscribe to confidence updates as they happen.

Run:
    pip install fastapi uvicorn
    python server.py
    # then in another terminal:
    curl -N http://localhost:8000/stream/demo-meeting-1
    # and to feed it events, POST to /event/demo-meeting-1 (see README)

This is a thin demo wrapper -- the actual intelligence lives entirely in
src/sherlock_id/. No platform-specific webhook parsing is implemented here
(that's an adapter you'd write per-platform); this shows the shape of the
integration.
"""

import asyncio
import json
import sys, os
from typing import Dict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from sherlock_id.engine import CandidateIdentifier
from sherlock_id.models import MeetingEvent, EventType, ExternalMetadata

app = FastAPI(title="Sherlock Candidate Identification (demo)")

_engines: Dict[str, CandidateIdentifier] = {}
_queues: Dict[str, "asyncio.Queue"] = {}


class StartMeetingRequest(BaseModel):
    meeting_id: str
    candidate_name: str | None = None
    candidate_email: str | None = None
    interviewer_names: list[str] = []
    interviewer_emails: list[str] = []
    company_domain: str | None = None
    scheduled_start: float | None = None


class EventRequest(BaseModel):
    ts: float
    type: str  # one of EventType values
    participant_id: str
    data: dict = {}


@app.post("/meeting/start")
async def start_meeting(req: StartMeetingRequest):
    meta = ExternalMetadata(
        candidate_name=req.candidate_name,
        candidate_email=req.candidate_email,
        interviewer_names=req.interviewer_names,
        interviewer_emails=req.interviewer_emails,
        company_domain=req.company_domain,
        scheduled_start=req.scheduled_start,
    )
    _engines[req.meeting_id] = CandidateIdentifier(meta)
    _queues[req.meeting_id] = asyncio.Queue()
    return {"ok": True, "meeting_id": req.meeting_id}


@app.post("/meeting/{meeting_id}/event")
async def push_event(meeting_id: str, req: EventRequest):
    if meeting_id not in _engines:
        raise HTTPException(404, "unknown meeting_id, call /meeting/start first")
    ev = MeetingEvent(ts=req.ts, type=EventType(req.type), participant_id=req.participant_id, data=req.data)
    snapshot = _engines[meeting_id].process_event(ev)
    payload = {
        "ts": snapshot.ts,
        "status": snapshot.status,
        "top_candidate_id": snapshot.top_candidate_id,
        "explanation": snapshot.explanation,
        "participants": [
            {
                "participant_id": p.participant_id,
                "display_name": p.display_name,
                "probability": round(p.probability, 4),
                "top_reasons": p.top_reasons,
            }
            for p in snapshot.participants
        ],
    }
    await _queues[meeting_id].put(payload)
    return payload


@app.get("/stream/{meeting_id}")
async def stream(meeting_id: str):
    if meeting_id not in _queues:
        raise HTTPException(404, "unknown meeting_id")

    async def event_generator():
        q = _queues[meeting_id]
        while True:
            payload = await q.get()
            yield f"data: {json.dumps(payload)}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
