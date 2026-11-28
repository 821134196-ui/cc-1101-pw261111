"""Randomised stress across every feature; run as a script, not a unit test."""

from __future__ import annotations

import os
import random
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from interval_merge import (  # noqa: E402
    Event,
    check_against_serial,
    merge_partition_traces,
    normalize_events,
    partition_events,
)
from interval_merge.worker import load_spilled  # noqa: E402


def gen(rng: random.Random, prefix: str) -> list[Event]:
    events: list[Event] = []
    for i, src in enumerate(rng.sample(["a", "b", "c", "d", "e", "f"], k=rng.randint(0, 5))):
        source = f"{prefix}{src}{i}"
        weight = round(rng.uniform(0.1, 9.0), 1)
        priority = rng.randint(0, 4)
        is_open = False
        for _ in range(rng.randint(0, 10)):
            ts = rng.randint(0, 30)
            if is_open and rng.random() < 0.6:
                events.append(Event(ts, "end", source, weight, priority))
                is_open = False
            else:
                events.append(Event(ts, "start", source, weight, priority))
                is_open = True
    return events


def main() -> int:
    rng = random.Random(1)
    trials = 400
    for trial in range(trials):
        traces = {"t": gen(rng, "t"), "u": gen(rng, "u")}
        all_events = normalize_events(e for evs in traces.values() for e in evs)
        if not all_events:
            continue
        n = rng.choice([1, 2, 3, 4, 6, 9, 17, 40])
        threshold = rng.choice([0, 1, 3, 100])
        spill_index = rng.randrange(max(1, len(partition_events(all_events, n))))
        workers = rng.choice([1, 2, 3])
        with tempfile.TemporaryDirectory() as tmp:
            result = merge_partition_traces(
                traces,
                partitions=n,
                workers=workers,
                spill_threshold=threshold,
                spill_dir=tmp,
                spill_index=spill_index,
            )
            report = check_against_serial(result, all_events)
            if not report.ok:
                print(f"FAIL trial={trial} n={n} workers={workers}")
                print("\n".join(report.diff_lines()))
                return 1
            for spilled in result.spilled:
                recovered = load_spilled(spilled.spill_path)
                fresh = [p for p in result.partitions if p.index == spilled.index][0]
                if recovered.pieces != fresh.pieces or recovered.outgoing != fresh.outgoing:
                    print(f"FAIL spill recovery trial={trial} partition={spilled.index}")
                    return 1
    print(f"OK: {trials} randomised trials matched the serial oracle")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
