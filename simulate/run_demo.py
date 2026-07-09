"""
Run this to see the engine process events one-by-one, exactly as it would
during a live call, printing the evolving confidence + explanation.

    python simulate/run_demo.py                     # runs all scenarios
    python simulate/run_demo.py baseline             # run one scenario
"""

import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from sherlock_id.engine import CandidateIdentifier
from scenarios import ALL_SCENARIOS


def fmt_bar(prob: float, width: int = 24) -> str:
    filled = int(round(prob * width))
    return "█" * filled + "░" * (width - filled)


def run_scenario(name: str, fn, live: bool = False):
    meta, events, expected = fn()
    engine = CandidateIdentifier(meta)
    print("\n" + "=" * 78)
    print(f"SCENARIO: {name}")
    print(f"expected candidate (ground truth for eval): {expected}")
    print("=" * 78)

    last_status = None
    for ev in events:
        snap = engine.process_event(ev)
        if live:
            time.sleep(0.15)
        if snap.status != last_status or ev is events[-1]:
            print(f"\n[t={ev.ts:>4.0f}s] event={ev.type.value:<16} participant={ev.participant_id}  -> status: {snap.status}")
            for ps in snap.participants:
                marker = "  <-- TOP" if ps.participant_id == snap.top_candidate_id else ""
                print(f"    {ps.participant_id} ({ps.display_name!r:22}) {fmt_bar(ps.probability)} {ps.probability*100:5.1f}%{marker}")
            print(f"    explanation: {snap.explanation}")
            last_status = snap.status

    final = engine.history[-1]
    print("\n--- FINAL STATE ---")
    for ps in final.participants:
        print(f"  {ps.participant_id} ({ps.display_name}): {ps.probability*100:.1f}%")
        for r in ps.top_reasons:
            print(f"      - {r}")
    print(f"  status: {final.status}")
    print(f"  explanation: {final.explanation}")

    correct = (
        (expected is None and final.status == "AMBIGUOUS")
        or (expected is not None and final.top_candidate_id == expected)
    )
    print(f"  RESULT: {'PASS' if correct else 'FAIL'}")
    return correct


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else None
    results = {}
    for name, fn in ALL_SCENARIOS.items():
        if target and name != target:
            continue
        results[name] = run_scenario(name, fn)

    print("\n" + "#" * 78)
    print("SUMMARY")
    for name, ok in results.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    n_pass = sum(results.values())
    print(f"\n{n_pass}/{len(results)} scenarios passed")
