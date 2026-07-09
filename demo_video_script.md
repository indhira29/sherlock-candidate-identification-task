# Demo video script / outline (5-10 min)

Use this as a talk track when screen-recording. Suggested timing in
brackets.

## 1. Problem framing (0:30)
"Sherlock's fraud detectors need to know which participant to analyze.
The brief lists six ways this goes wrong in practice — wrong names,
nicknames, generic device names, multiple interviewers, renames, silent
observers. Rules break on these. My approach is weak-signal fusion with a
confidence score, not a rule engine."

## 2. Architecture walkthrough (1:30)
Show `architecture.svg` / README diagram. Walk top to bottom:
- Platform events + external metadata as the two input streams
- Ingestion layer keeps per-participant state
- Four families of weak signals, each a pure function
- Log-odds fusion → softmax → confidence + status + explanation
- Status feeds downstream detectors and a dashboard

Emphasize: "each signal is simple and independently explainable; the
intelligence is in combining many weak, individually-fallible signals
rather than trusting one strong-but-brittle rule."

## 3. Live demo (3-4 min)
Run `python3 simulate/run_demo.py` scenario by scenario, narrating:

- `baseline` — show it locking fast on a clean case, point out the
  ranked explanation output.
- `generic_device_wrong_name_multi_interviewer` — the meatiest one. Show
  the candidate joining as "MacBook Pro", the ATS record for candidate
  name being wrong, two interviewers on the call, and the system still
  correctly locking on the right person by elimination + speech pattern.
  Read out the confidence bars.
- `mid_call_rename` — show the exact moment the `NAME_CHANGE` event fires
  and confidence doesn't reset or dip.
- `silent_observer` — show the observer pinned near 0% the whole time.
- `genuinely_ambiguous` — show the system explicitly refusing to guess
  and reporting `AMBIGUOUS`, "flagging for manual confirmation rather than
  guessing" in the explanation text.

Optionally also show `server.py` + a couple of curl calls streaming into
the SSE endpoint, to demonstrate the real-time serving shape.

## 4. Code tour (1-2 min)
Briefly open `signals.py` to show one or two detectors (e.g.
`calendar_email_match`, `transcript_role_pattern`) — point out each
returns an LLR *and* a plain-English explanation string, not just a
number. Open `fusion.py` to show the ~10 lines of actual math. Open
`tests/test_scenarios.py`, run `pytest -v`, show green.

## 5. Trade-offs (1 min)
- Hand-tuned weights vs. a learned model (explicitly called out as the
  biggest next step)
- Naive-Bayes independence assumption — good approximation for
  heterogeneous weak signals, not perfectly calibrated
- In-memory single-process per meeting — fine for a prototype, needs a
  queue + worker pool per meeting at real scale
- Heuristic transcript classifier by default (zero dependencies) vs. the
  LLM-backed one in `llm_classifier.py` for production quality

## 6. What's next (0:30)
Learn weights from labeled data, add vision signals (face consistency,
lip-sync), support panel interviews with multiple candidates, active
learning loop from human corrections in the dashboard.

## Closing line
"The goal wasn't to hard-code the six examples in the brief — it's a
general mechanism where each new failure mode becomes one new signal
function, not a new special case."
