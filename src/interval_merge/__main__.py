"""Command-line entry point.

Examples
--------
    python -m interval_merge events.txt --partitions 4 --compare
    python -m interval_merge events.txt --partitions 3 --workers 1 --json
    python -m interval_merge events.txt --spill-threshold 2 --spill-index 0
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from typing import Sequence

from .events import parse_events
from .partition import (
    TRANSFER_MODE_SUMMARY,
    check_against_serial,
    compare_transfer_modes,
    merge_partition_traces,
    summarise_result,
)


def _read(path: str | None) -> list[str]:
    if path in (None, "-"):
        return sys.stdin.readlines()
    with open(path, "r", encoding="utf-8") as handle:
        return handle.readlines()


def _print_intervals(intervals) -> None:
    for interval in intervals:
        end = "inf" if interval.end == float("inf") else f"{interval.end:g}"
        print(
            f"[{interval.start:g}, {end})  {interval.source:<8} "
            f"weight={interval.weight:g}  priority={interval.priority}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="interval_merge", description=__doc__)
    parser.add_argument("path", nargs="?", help="event file ('-' or omitted reads stdin)")
    parser.add_argument("--partitions", type=int, default=4)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--trace-name", default="trace")
    parser.add_argument("--spill-threshold", type=int, default=None)
    parser.add_argument("--spill-index", type=int, default=0)
    parser.add_argument("--spill-dir", default=None)
    parser.add_argument("--compare", action="store_true", help="compare summary vs full transfer")
    parser.add_argument("--json", action="store_true", help="emit a JSON report")
    args = parser.parse_args(argv)

    events = parse_events(_read(args.path))
    traces = {args.trace_name: events}

    spill_dir = args.spill_dir
    if spill_dir is None and args.spill_threshold is not None:
        spill_dir = tempfile.mkdtemp(prefix="interval-merge-")

    if args.compare:
        report = compare_transfer_modes(
            traces,
            partitions=args.partitions,
            workers=args.workers,
            spill_threshold=args.spill_threshold,
            spill_dir=spill_dir,
            spill_index=args.spill_index,
        )
        summary_check = report["checks"]["summary"]
        full_check = report["checks"]["full"]
        if args.json:
            thin = {
                k: v for k, v in report.items() if k != "checks"
            }
            thin["diff"] = {
                "summary": summary_check.diff_lines(),
                "full": full_check.diff_lines(),
            }
            print(json.dumps(thin, indent=2))
        else:
            print("merged intervals (summary mode):")
            _print_intervals(summary_check.actual)
            print()
            print(f"summary mode agrees with serial oracle: {summary_check.ok}")
            print(f"full mode agrees with serial oracle:    {full_check.ok}")
            for line in summary_check.diff_lines() + full_check.diff_lines():
                print("  " + line)
            print()
            print(f"partitions: {report['partitions']}")
            print(f"summary inbound bytes: {report['summary']['inbound_bytes']}")
            print(f"full    inbound bytes: {report['full']['inbound_bytes']}")
            print(
                "communication ratio (full / summary): "
                f"{report['communication_ratio_full_over_summary']:.2f}x"
            )
            print(
                "recovery cost per restarted partition, boundary summary: "
                f"{report['recovery']['boundary_summary_bytes']} bytes vs "
                f"full activity set: {report['recovery']['full_activity_bytes']} bytes "
                f"({report['recovery']['full_activity_events']} events, "
                f"{report['recovery']['ratio_full_over_summary']:.2f}x larger)"
            )
            if report["summary"]["spilled"] or report["full"]["spilled"]:
                print(f"spilled: {report['summary']['spilled'] or report['full']['spilled']}")
        return 0 if summary_check.ok and full_check.ok else 1

    result = merge_partition_traces(
        traces,
        partitions=args.partitions,
        workers=args.workers,
        mode=TRANSFER_MODE_SUMMARY,
        spill_threshold=args.spill_threshold,
        spill_dir=spill_dir,
        spill_index=args.spill_index,
    )
    check = check_against_serial(result, events)
    if args.json:
        payload = summarise_result(result)
        payload["ok"] = check.ok
        payload["diff"] = check.diff_lines()
        print(json.dumps(payload, indent=2))
    else:
        _print_intervals(result.pieces)
        print()
        print(f"agrees with serial oracle: {check.ok}")
        for line in check.diff_lines():
            print("  " + line)
        print(f"partitions: {len(result.partitions)}  inbound bytes: {result.inbound_bytes}")
        if result.spilled:
            print("spilled: " + ", ".join(p.spill_path for p in result.spilled))
    return 0 if check.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
