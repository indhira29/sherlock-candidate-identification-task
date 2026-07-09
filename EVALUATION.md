# Evaluation

## How I tested

Since no real labeled interview-call dataset was available for this
exercise, testing is via **synthetic scenario simulation**
(`simulate/scenarios.py`) — each scenario is a hand-built sequence of
`MeetingEvent`s (joins, renames, transcript turns, speaking ticks) plus
ground-truth `ExternalMetadata`, with a known correct answer. The engine
processes events one at a time, exactly as it would in production, and the
final (and intermediate) state is checked against expectations.

This is deliberately adversarial: each scenario is built to stress
*one specific failure mode* named in the challenge brief, not to be easy.

Run them:
```bash
python3 simulate/run_demo.py        # human-readable timeline + pass/fail
python3 -m pytest tests/ -v         # same scenarios as CI-style assertions
```

## Scenarios (6, all passing)

| Scenario | Stresses | Result |
|---|---|---|
| `baseline` | Simple correct-name case (sanity check) | Locks on correct candidate after 1 utterance exchange |
| `generic_device_wrong_name_multi_interviewer` | Unauthenticated "MacBook Pro" join, typo'd candidate name in ATS, 2 interviewers | Locks on correct candidate via elimination + speech pattern, despite name-match signal being nearly useless |
| `mid_call_rename` | Candidate joins under a nickname, renames mid-call | Confidence transfers to new name instantly, no re-identification lag |
| `silent_observer` | Third participant joins, never speaks, generic device name | Not confused with candidate; correctly stays at ~0% |
| `genuinely_ambiguous` | No calendar data at all, two symmetric generic-named participants | Correctly reports `AMBIGUOUS` rather than a confident coin-flip guess |
| (`test_leaving_participant_...` in pytest) | Participant leaves mid-call | Excluded from the *relative* decision pool immediately, but their accumulated evidence isn't discarded (in case they rejoin) |

`test_probabilities_sum_to_one_when_participants_present` and
`test_no_participants_does_not_crash` cover basic invariants (the softmax
distribution is a valid probability distribution; the engine doesn't
throw on a meeting with zero events).

## Accuracy

On this synthetic suite: **6/6 scenarios reach the intended outcome**
(5 correct-identification cases + 1 correctly-flagged-ambiguous case),
**8/8 pytest assertions pass**.

This number should be read cautiously — synthetic scenarios written by
the same person who wrote the detection logic are not an unbiased
accuracy estimate. They demonstrate that the *mechanism* works as
designed for the *named edge cases in the brief*, not a general accuracy
rate on real calls. See "Limitations" below.

## What real evaluation would look like

1. **Labeled call corpus.** Record (or obtain, with consent) real
   interview calls across platforms, label the true candidate per call,
   and hold out a test set.
2. **Metrics**: precision/recall of the `LOCKED` decision (did it lock,
   and was it right?), calibration curve (when the system says 85%
   confident, is it right ~85% of the time?), time-to-lock (how many
   seconds/events until the system commits), and false-lock rate
   specifically on `AMBIGUOUS`-shaped calls (does it ever overconfidently
   lock when it shouldn't?).
3. **Adversarial set**: calls specifically designed to break each signal
   (e.g. an interviewer who asks very few questions and mostly narrates,
   a candidate who is unusually terse) to find where the naive-Bayes
   independence assumption breaks down.
4. **A/B the weights**: compare hand-tuned LLRs (current) vs. logistic
   regression coefficients learned from the labeled corpus.

## Known limitations

- **Weights are hand-tuned, not learned.** They encode reasonable
  intuition (an exact email match is much stronger evidence than a fuzzy
  name match) but the exact magnitudes are guesses. This is the single
  biggest thing a real deployment would fix first.
- **Naive independence assumption.** Signals like "external email domain"
  and "generic unauthenticated device name" are correlated in reality (an
  unauthenticated guest is more likely to also have no company email on
  file). Log-odds summation slightly overstates confidence when correlated
  signals agree. In practice this mostly affects *how fast* the system
  locks, not *whether* it eventually picks correctly — but it's worth
  calibrating.
- **Single-candidate assumption.** Panel-style interviews with two
  candidates being interviewed together aren't handled; the engine
  currently optimizes for "exactly one candidate among N participants."
- **Speaking-time signal is cumulative, not windowed.** A candidate who
  goes silent for a long stretch (e.g. during a take-home review or live
  coding exercise where the interviewer talks more) could see their
  speaking-share signal weaken over a long call. A windowed/recent-weighted
  version would be more robust — noted in README "What I'd improve next."
- **Heuristic (not LLM) transcript classifier by default**, to keep the
  prototype dependency-free and instantly runnant. It will misclassify
  utterances that don't match its keyword patterns (e.g. a candidate who
  answers with a question: "should I assume production scale?"). The LLM
  fallback (`llm_classifier.py`) is more robust but wasn't benchmarked
  head-to-head here for lack of a labeled corpus.
- **No vision signals implemented** (face consistency, lip-sync), despite
  webcam streams being listed as available — text/audio-adjacent signals
  were prioritized to cover the specific edge cases in the brief within
  the scope of a prototype.
