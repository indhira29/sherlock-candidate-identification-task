# Sherlock — real-time interview candidate identification

A working prototype that watches a live interview call (participant events,
transcript, speaking activity) and continuously figures out **which
participant is the candidate**, with a calibrated confidence score and a
plain-English explanation — so downstream fraud detectors (deepfake, voice
clone, behavioral analysis) know whose audio/video stream to analyze.

> Internship challenge submission. See `demo_video_script.md` for the
> walkthrough outline and `EVALUATION.md` for testing/accuracy notes.

## The core idea

**No single signal is trusted.** Display names lie (nicknames, typos,
"MacBook Pro"), interviewers mistype the ATS record, and multiple people
can be in the room. So instead of a rule like "match display name to
candidate name", the system:

1. Watches for many independent **weak signals** per participant (identity
   match, email domain, speech pattern, speaking time share, join timing,
   device-name heuristics, elimination via interviewer match).
2. Combines them with **naive-Bayes log-odds fusion** into a running score
   per participant.
3. Converts that into a **relative probability distribution** across
   everyone currently on the call (softmax) — because exactly one of them
   is the candidate.
4. Emits a **status** (`INSUFFICIENT_DATA` / `PROVISIONAL` / `LOCKED` /
   `AMBIGUOUS`) so the system can say "I'm not sure yet" instead of
   guessing, and updates that status on **every single event** in real time.
5. Always carries a **ranked, human-readable explanation** ("why did you
   pick this person") derived directly from which signals fired.

## Architecture

![architecture](architecture.svg)

```
Platform events (join/leave, rename, webcam, screen share,     External metadata
speaking ticks, speaker-attributed transcript)                 (candidate name/email,
        │                                                       calendar invite,
        │                                                       interviewer list)
        └───────────────────────┬───────────────────────────────────┘
                                 ▼
                   Event ingestion & per-participant state
                                 ▼
        ┌───────────────────────┴────────────────────────┐
        ▼                 ▼                  ▼            ▼
  Identity match   Speech pattern    Speaking time   Join timing /
  (name/email vs   (Q&A style        share (rule     device-name
  calendar/ATS,    classification    out silent      heuristics
  elimination      of transcript     observers)
  via interviewer  turns)
  match)
        └───────────────────────┬────────────────────────┘
                                 ▼
                  Bayesian fusion (log-odds sum → softmax)
                                 ▼
              Confidence + status + explanation, per participant
                                 ▼
        ┌────────────────────────┴───────────────────────┐
        ▼                                                  ▼
  Downstream fraud detectors                      Dashboard / audit log
  (only analyze the winning                        (confidence timeline,
  participant's A/V stream)                          full evidence ledger)
```

Everything above the fusion boundary is pluggable: signals are plain
functions of `(participant_state, metadata) -> SignalResult`, so adding a
new detector (e.g. a real vision model checking "is the webcam framing
consistent with a home office vs a call center") is a matter of writing
one function and registering it.

## Why log-odds fusion instead of a rule engine / a single classifier

- **A rule engine** ("if display name matches candidate name, pick them")
  breaks on every edge case in the prompt (nicknames, typos, device names,
  multiple interviewers). You'd end up hand-coding an exponential number
  of `elif` branches for interactions between signals.
- **A single end-to-end classifier** (e.g. one model that takes the whole
  transcript and outputs a participant id) is opaque — it can't tell you
  *why*, and it's hard to update incrementally as a call progresses.
- **Log-odds fusion of weak signals** is the middle ground: each signal is
  simple, testable, and independently explainable; combining them in log
  space is exactly what naive Bayes does, is cheap to compute per-event
  (so it's genuinely real-time), and produces a well-behaved, rankable
  score. It also degrades gracefully — if 5 of 8 signals have no opinion
  (`fired=False`), the other 3 still contribute, instead of the whole
  system falling over on missing data.

This is a deliberate simplification: naive Bayes assumes signals are
conditionally independent given the true label, which isn't strictly true
(e.g. "external email domain" and "generic device name" are correlated).
In practice this just means probabilities are somewhat overconfident, not
wrong-directioned — see `EVALUATION.md` and "What I'd improve next" below
for how production would fix this with a learned, calibrated model instead
of hand-tuned weights.

## Signals implemented (`src/sherlock_id/signals.py`)

| Signal | Fires on | Typical LLR | Handles |
|---|---|---|---|
| `calendar_email_match` | authenticated join email == candidate email on file | +4.6 | ground truth when available |
| `interviewer_email_match` | authenticated join email == known interviewer | -4.6 | eliminates interviewers deterministically |
| `email_domain` | join email domain vs company domain | ±1.4–2.0 | external candidate vs internal staff |
| `display_name_match` | fuzzy match to candidate name on file | +1.1 to +2.6 | correct names, partial nicknames |
| `display_name_matches_interviewer` | fuzzy match to interviewer list | -2.8 | wrong-name-typed-as-candidate cases |
| `generic_unauthenticated_device_name` | "MacBook Pro", "iPad", etc. with no email | +0.9 | candidates joining from personal devices without SSO |
| `transcript_role_pattern` | ratio of question-style vs answer-style utterances | ±1.9 to -2.3 | Q&A dynamics regardless of what anyone is named |
| `speaking_time_share` | share of total floor time | -3.2 for near-silent, +0.5 for active | rules out silent observers |
| `join_timing` | join time vs scheduled start | +0.3 | weak corroborating signal |

Each detector returns a `SignalResult(name, llr, explanation, fired)` —
the `explanation` string is what eventually surfaces to the user, so
signals are written to explain themselves in plain English, not just
emit a number.

The transcript classifier ships as a **fast offline heuristic** (keyword/
pattern based) so the whole prototype runs with zero API keys and zero
network calls. `src/sherlock_id/llm_classifier.py` shows the drop-in
replacement using an actual LLM call for higher-quality role
classification in production.

## Confidence & decision logic (`src/sherlock_id/engine.py`, `fusion.py`)

```
posterior_log_odds(participant) = prior + Σ LLR_i over all fired signals
absolute_probability            = sigmoid(posterior_log_odds)
relative_probability            = softmax(posterior_log_odds) across
                                   all participants currently on the call
```

Decision status per snapshot:

- `INSUFFICIENT_DATA` — fewer than 3 events processed yet, or no signal
  strong enough to say anything. The system explicitly refuses to guess.
- `AMBIGUOUS` — top two participants are within 15 relative percentage
  points of each other. Flagged for human confirmation rather than
  silently picking one.
- `PROVISIONAL` — a leading participant exists (≥55% absolute confidence)
  but hasn't cleared the lock bar yet; keeps updating.
- `LOCKED` — ≥85% absolute confidence **and** ≥25-point margin over the
  runner-up. This is what downstream fraud detectors should key off of.

Every recomputation re-derives ALL signals from current cumulative state
(not deltas), so the system is naturally self-correcting: a mid-call
rename, a late-joining piece of evidence, or a participant leaving all
immediately and correctly reflow into the confidence numbers — there's no
special-cased "handle a rename" code path, renaming is just a new
`display_name_match` evaluation.

## Handling the specific edge cases from the brief

| Edge case | How it's handled |
|---|---|
| Candidate joins as "MacBook Pro" | `generic_unauthenticated_device_name` fires positively; combined with elimination of interviewers via name/email match and answer-dominant speech pattern, still resolves correctly (`generic_device_wrong_name_multi_interviewer` scenario) |
| Candidate joins using a nickname | Fuzzy name match gives partial (not zero) credit; if it's below threshold, other signals (speech pattern, elimination) carry it |
| Interviewer enters the wrong candidate name | Name-match signal is one of nine; a typo'd ATS record doesn't block identification via email/speech/elimination signals |
| Multiple interviewers present | Each is independently eliminated via `interviewer_email_match` / `display_name_matches_interviewer` / question-dominant speech pattern |
| Candidate changes display name mid-call | `NAME_CHANGE` event appends to name history; signals are recomputed from `current_name` on every event, so confidence updates immediately, no special casing |
| Multiple observers join silently | `speaking_time_share` strongly penalizes near-zero floor time after a few minutes, keeping observers from being confused with the candidate |
| No calendar / candidate data on file at all | System falls back to elimination + speech pattern signals only, and if those are also inconclusive, correctly reports `AMBIGUOUS` instead of a false-confident guess (`genuinely_ambiguous` scenario) |

All six are exercised as automated test scenarios — see below.

## Repo layout

```
src/sherlock_id/
  models.py          data classes (events, participant state, metadata, snapshots)
  signals.py         weak-signal detectors (pure functions, no I/O)
  fusion.py           log-odds accumulation + softmax
  explain.py          template-based human-readable explanation builder
  engine.py            CandidateIdentifier — the streaming orchestrator
  llm_classifier.py   optional LLM-backed transcript classifier (pluggable)
simulate/
  scenarios.py         6 synthetic meetings covering the edge cases above
  run_demo.py           CLI that streams events through the engine and prints
                        the live confidence timeline (this is the fastest way
                        to see the system work)
tests/
  test_scenarios.py    pytest suite asserting correct outcomes per scenario
server.py               minimal FastAPI + Server-Sent-Events real-time demo
architecture.svg        architecture diagram
requirements.txt
```

## Setup & running the demo

The core engine has **zero external dependencies** (pure standard
library). You only need extra packages for the optional server / LLM
classifier / tests.

```bash
git clone <this-repo>
cd sherlock

# 1. See it work with zero setup:
python3 simulate/run_demo.py                 # runs all 6 scenarios
python3 simulate/run_demo.py baseline         # run just one

# 2. Run the automated test suite:
pip install pytest --break-system-packages   # or use a venv
python3 -m pytest tests/ -v

# 3. (optional) real-time server demo:
pip install -r requirements.txt
python3 server.py
# in another shell:
curl -N http://localhost:8000/stream/demo1 &
curl -X POST localhost:8000/meeting/start -H 'content-type: application/json' \
  -d '{"meeting_id":"demo1","candidate_name":"Jordan Lee","candidate_email":"jordan.lee@gmail.com","interviewer_names":["Priya Nair"],"interviewer_emails":["priya@sherlock.sh"],"company_domain":"sherlock.sh"}'
curl -X POST localhost:8000/meeting/demo1/event -H 'content-type: application/json' \
  -d '{"ts":0,"type":"join","participant_id":"P1","data":{"display_name":"Priya Nair","email":"priya@sherlock.sh"}}'
curl -X POST localhost:8000/meeting/demo1/event -H 'content-type: application/json' \
  -d '{"ts":5,"type":"join","participant_id":"P2","data":{"display_name":"Jordan Lee","email":"jordan.lee@gmail.com"}}'
# watch the first curl's terminal update live
```

## Assumptions

- Platform-specific webhook/SDK parsing (Zoom/Meet/Teams) is **out of
  scope** for the prototype; `MeetingEvent` is the normalized internal
  representation and a thin per-platform adapter is assumed to produce it.
  This is a deliberate scope cut — the identification logic is the hard,
  interesting part; webhook plumbing is mechanical and platform-specific.
- Speaker-attributed transcript is assumed to already be provided (per the
  challenge brief's "Available Information" section) — i.e. diarization is
  already solved upstream by the platform or an ASR pipeline.
- "Candidate" is assumed to be exactly one person among the participants.
  The engine doesn't currently handle panel interviews with multiple
  candidates (see limitations).
- Hand-tuned LLR weights are placeholders representative of relative
  signal strength, not calibrated on real labeled call data (none was
  available for this exercise) — see `EVALUATION.md`.

## What I'd improve next

1. **Learn the weights.** Replace hand-tuned LLRs with a logistic
   regression (or small gradient-boosted model) trained on labeled real
   call data, with the same signal functions as features. This also fixes
   the independence-assumption overconfidence issue.
2. **Real LLM transcript classification** in place of the keyword
   heuristic (stub already exists in `llm_classifier.py`) — much more
   robust to phrasing that doesn't match hardcoded patterns, and could
   additionally classify things like "is this participant asking
   *technical* questions" to strengthen interviewer detection.
3. **Vision signals**: face consistency across the call (same face =
   same participant even through a rename), and lip-sync-to-audio
   correlation to catch the case where "candidate" audio doesn't match
   whoever's video is active.
4. **Multi-candidate support** (panel/group interviews) — currently
   assumes exactly one candidate; would need to move from "pick the top
   participant" to "cluster into candidate(s) vs interviewer(s) vs
   observer(s)".
5. **Temporal decay / re-weighting** for speaking-share so a candidate who
   goes quiet for the back half of a long call (e.g. during a live coding
   exercise) isn't unfairly penalized — currently speaking share is a
   cumulative fraction over the whole call.
6. **Persist the evidence ledger** to a real store (currently in-memory
   per `CandidateIdentifier` instance) and expose an audit API so a human
   reviewer can see exactly why a decision was made, for compliance.
7. **Active learning loop**: when a human corrects a wrong identification
   (via the dashboard), feed that back as a labeled example for the
   weight-learning pipeline in (1) — "continue learning as more interview
   data becomes available" from the bonus points.

## Trade-offs made for this prototype

- **Recompute-all-signals-every-event** instead of incremental diffing —
  simpler and fully correct, but O(n) per event in number of signals
  (cheap; these are all sub-millisecond pure functions, so this is fine up
  to very high event rates, but a production system processing thousands
  of concurrent meetings would want to only recompute signals whose inputs
  actually changed).
- **In-memory, single-process, one instance per meeting** — trivial to
  reason about and test, but doesn't survive a process restart mid-call
  and doesn't horizontally scale within one meeting. Fine for a prototype;
  see Scalability below for the production shape.
- **No real diarization/ASR/vision models wired in** — the prototype
  consumes already-structured events (as the brief's "Available
  Information" section specifies is available), so it demonstrates the
  identification *logic*, not a full perception stack.

## Scalability (production shape)

- One `CandidateIdentifier` per active `meeting_id`, held in a
  lightweight actor/worker (e.g. one asyncio task or a Temporal/Ray
  worker) — no shared mutable state between meetings, so this scales
  horizontally by just adding workers behind a queue keyed on
  `meeting_id`.
- Platform webhooks (Zoom/Meet/Teams) → a normalization adapter →
  a message queue (Kafka/SQS) partitioned by `meeting_id` → the worker
  pool. This guarantees in-order processing per meeting while allowing
  massive fan-out across meetings.
- Confidence snapshots are cheap to compute (microseconds) and can be
  pushed to a pub/sub topic per meeting for the SSE/websocket layer
  (`server.py` demonstrates the shape with an in-process queue; swap for
  Redis pub/sub or similar at scale).
- The evidence ledger for a finished meeting is small (a few KB) and can
  be archived for audit/compliance and later used as training data for
  the learned-weights pipeline.

## License / attribution

Prototype built for the Sherlock internship challenge. No external
proprietary code included; `anthropic` SDK is an optional dependency for
the LLM classifier stub only, not required to run the core engine.
