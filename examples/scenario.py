"""End-to-end walkthrough of the brief's scenario.

Run with:  PYTHONPATH=src python3 examples/scenario.py

Shows, in order:
1. a trace whose spans cross several partition boundaries;
2. same-instant starts/stops taking effect together (half-open rule);
3. a partition whose slice contains only an end event;
4. one partition spilling its result and being recovered from disk;
5. a single-threaded sweep checking the merged result;
6. communication volume and recovery cost: boundary summary vs full activity.
"""

from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from interval_merge import (  # noqa: E402
    Event,
    boundary_summary,
    check_against_serial,
    merge_partition_traces,
    partition_events,
    serial_sweep,
)
from interval_merge.partition import compare_transfer_modes  # noqa: E402
from interval_merge.worker import load_spilled  # noqa: E402

EVENTS = [
    # ts  op     source  weight priority
    (0,  "start", "audio", 1.0, 1),   # spans partitions 0 and 1
    (2,  "start", "pump",  5.0, 3),   # spans all three partitions
    (3,  "end",   "audio", 1.0, 1),
    (3,  "start", "audio", 2.0, 1),   # off+on at t=3: two touching pieces
    (5,  "start", "sync",  9.0, 5),   # highest priority, starts in partition 1
    (7,  "end",   "audio", 2.0, 1),
    (8,  "start", "audio", 4.0, 1),
    # Partition 2 ([9, inf)) holds only end events -- every span it closes was
    # opened in an earlier partition, so it must inherit all their liveness.
    (9,  "end",   "pump",  5.0, 3),
    (12, "end",   "audio", 4.0, 1),
    (13, "end",   "sync",  9.0, 5),
]


def show(title: str) -> None:
    print()
    print(title)
    print("-" * len(title))


def main() -> None:
    events = [Event(*row) for row in EVENTS]
    parts = partition_events(events, 3)

    show("1. partitions")
    for part in parts:
        slice_repr = ", ".join(f"{e.ts}:{e.op}:{e.source}" for e in part.events)
        print(f"  [{part.lo:>4g}, {part.hi:>4g})  {slice_repr}")

    show("2. same-instant rule")
    for interval in serial_sweep(events):
        end = "inf" if interval.end == float("inf") else f"{interval.end:g}"
        print(f"  [{interval.start:g}, {end})  {interval.source}  w={interval.weight}  p={interval.priority}")

    only_end = parts[2]
    show("3. partition with only an end event")
    print(f"  partition 2 slice: {[(e.ts, e.op, e.source) for e in only_end.events]}")
    print(f"  contains no start: {all(e.op == 'end' for e in only_end.events)}")
    print("  -> it inherits every live source from partition 1, so each end closes there")

    with tempfile.TemporaryDirectory() as tmp:
        result = merge_partition_traces(
            {"trace": events},
            partitions=3,
            workers=1,
            spill_threshold=0,   # force the chosen partition to spill
            spill_dir=tmp,
            spill_index=2,
        )

        show("4. spill and recovery")
        for spilled in result.spilled:
            recovered = load_spilled(spilled.spill_path)
            fresh = [p for p in result.partitions if p.index == spilled.index][0]
            print(f"  partition {spilled.index} spilled {spilled.spilled_bytes} bytes to "
                  f"{os.path.basename(spilled.spill_path)}")
            print(f"  recovered pieces equal fresh run: {recovered.pieces == fresh.pieces}")
            print(f"  recovered boundary state equal fresh run: {recovered.outgoing == fresh.outgoing}")

        show("5. merged result vs single-threaded sweep")
        check = check_against_serial(result, events)
        print(f"  agrees: {check.ok}")
        for line in check.diff_lines():
            print("  " + line)

        show("6. transfer-mode cost")
        report = compare_transfer_modes({"trace": events}, partitions=3, workers=1)
        print(f"  boundary summary shipped: {report['summary']['inbound_bytes']} bytes "
              f"(both modes correct: {report['checks']['summary'].ok}, {report['checks']['full'].ok})")
        print(f"  full activity set shipped: {report['full']['inbound_bytes']} bytes")
        print(f"  communication ratio full/summary: "
              f"{report['communication_ratio_full_over_summary']:.2f}x")
        print(f"  recovery per restarted partition: "
              f"{report['recovery']['boundary_summary_bytes']} bytes (summary) vs "
              f"{report['recovery']['full_activity_bytes']} bytes (full activity), "
              f"{report['recovery']['ratio_full_over_summary']:.2f}x")
        summary = boundary_summary(result.partitions)
        print(f"  boundary summary live sources per partition: "
              f"{[p['live_sources'] for p in summary['partitions']]}")


if __name__ == "__main__":
    main()
