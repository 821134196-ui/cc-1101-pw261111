"""Coordinator: partition, fan out, merge, verify, and measure transfer modes.

The coordinator does only cheap serial work over the event slices:

1. split the trace into contiguous time regions (``partition_events``);
2. compose each region's transfer function into the boundary liveness at its
   left edge (``compose_states``);
3. merge worker pieces, clip them to their regions and coalesce.

The expensive per-segment sweep runs in worker processes.  In summary mode a
worker receives its own slice plus an O(sources) boundary state; in full mode
it receives the entire activity set and re-sweeps it.  Both must agree with
the serial oracle; the difference is the bytes shipped.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

from .events import Interval, coalesce, normalize_events
from .oracle import serial_sweep
from .worker import (
    PartitionResult,
    State,
    _interval_to_json,
    _state_to_json,
    compose_states,
    encoded_size,
    load_spilled,
    local_transfer,
    run_trace,
)

TRANSFER_MODE_SUMMARY = "summary"
TRANSFER_MODE_FULL = "full"


# --------------------------------------------------------------------------
# Partitioning
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Partition:
    index: int
    lo: float
    hi: float
    events: tuple


def partition_events(events: Iterable, partitions: int) -> list[Partition]:
    """Split events into contiguous half-open time regions.

    Region edges sit on actual event timestamps, and an event at an edge
    belongs to the region on its right (``[lo, hi)``).  Fewer regions than
    requested are returned when the trace has fewer distinct timestamps.
    """

    ordered = normalize_events(events)
    if partitions < 1:
        raise ValueError("partitions must be >= 1")
    stamps = sorted({e.ts for e in ordered})
    if not stamps:
        return []

    count = min(partitions, len(stamps))
    edges = [stamps[(i * len(stamps)) // count] for i in range(count)] + [float("inf")]

    return [
        Partition(
            index=i,
            lo=edges[i],
            hi=edges[i + 1],
            events=tuple(e for e in ordered if edges[i] <= e.ts < edges[i + 1]),
        )
        for i in range(count)
    ]


# --------------------------------------------------------------------------
# Merge
# --------------------------------------------------------------------------


@dataclass
class MergeResult:
    mode: str
    partitions: list[PartitionResult]
    pieces: list[Interval]
    stocks: list[State]
    wall_seconds: float = 0.0
    worker_processes: int = 0

    @property
    def inbound_bytes(self) -> int:
        return sum(p.inbound_bytes for p in self.partitions)

    @property
    def spilled(self) -> list[PartitionResult]:
        return [p for p in self.partitions if p.spilled]


def _payloads(
    parts: Sequence[Partition],
    stocks: Sequence[State],
    mode: str,
    all_events: Sequence,
    spill_threshold: int | None,
    spill_dir: str | None,
    spill_index: int | None,
) -> list[dict]:
    return [
        {
            "index": part.index,
            "events": part.events,
            "lo": part.lo,
            "hi": part.hi,
            "inherited": stock if mode == TRANSFER_MODE_SUMMARY else {},
            "spill_threshold": spill_threshold if part.index == spill_index else None,
            "spill_dir": spill_dir,
            "full_activity": tuple(all_events) if mode == TRANSFER_MODE_FULL else None,
        }
        for part, stock in zip(parts, stocks)
    ]


def _run(payloads: Sequence[dict], workers: int | None) -> list[PartitionResult]:
    workers = max(1, min(workers or (os.cpu_count() or 1), len(payloads)))
    if workers == 1 or len(payloads) == 1:
        return [run_trace(p) for p in payloads]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(run_trace, payloads))


def _merge_pieces(parts: Sequence[Partition], results: Sequence[PartitionResult]) -> list[Interval]:
    """Clip each piece to its partition, concatenate in order, coalesce."""

    by_index = {p.index: p for p in parts}
    collected: list[Interval] = []
    for result in sorted(results, key=lambda r: r.index):
        part = by_index[result.index]
        for piece in result.pieces:
            clipped = piece.overlap(part.lo, part.hi)
            if clipped is not None:
                collected.append(clipped)
    return coalesce(collected)


def merge_partition_traces(
    traces: Mapping[str, Sequence],
    *,
    partitions: int = 4,
    workers: int | None = None,
    mode: str = TRANSFER_MODE_SUMMARY,
    spill_threshold: int | None = None,
    spill_dir: str | None = None,
    spill_index: int | None = 0,
) -> MergeResult:
    """Merge weighted event traces across partitioned workers.

    ``traces`` maps a name to its events; all traces are merged into one global
    timeline (partitions are time regions, not traces).  Set
    ``spill_threshold`` to make ``spill_index`` write its result to disk
    instead of keeping it in memory.
    """

    if mode not in (TRANSFER_MODE_SUMMARY, TRANSFER_MODE_FULL):
        raise ValueError(f"unknown mode {mode!r}")

    all_events = normalize_events(e for events in traces.values() for e in events)
    parts = partition_events(all_events, partitions)
    if not parts:
        return MergeResult(mode=mode, partitions=[], pieces=[], stocks=[])

    stocks = compose_states([local_transfer(part.events) for part in parts])
    payloads = _payloads(parts, stocks, mode, all_events, spill_threshold, spill_dir, spill_index)

    started = time.perf_counter()
    results = _run(payloads, workers)
    wall = time.perf_counter() - started

    return MergeResult(
        mode=mode,
        partitions=results,
        pieces=_merge_pieces(parts, results),
        stocks=stocks,
        wall_seconds=wall,
        worker_processes=max(1, min(workers or (os.cpu_count() or 1), len(payloads))),
    )


# --------------------------------------------------------------------------
# Verification
# --------------------------------------------------------------------------


@dataclass
class CheckReport:
    ok: bool
    expected: list[Interval]
    actual: list[Interval]
    only_expected: list[Interval] = field(default_factory=list)
    only_actual: list[Interval] = field(default_factory=list)

    def diff_lines(self) -> list[str]:
        lines = []
        for label, items in (
            ("only in serial", self.only_expected),
            ("only in merged", self.only_actual),
        ):
            for item in items:
                lines.append(
                    f"{label}: [{item.start}, {item.end}) {item.source} "
                    f"w={item.weight} p={item.priority}"
                )
        return lines


def check_against_serial(
    result: MergeResult | Sequence[Interval], events: Iterable
) -> CheckReport:
    """Compare merged output with the single-threaded oracle.

    Both sides are coalesced first, then compared exactly on
    ``(start, end, source, weight, priority)``.
    """

    actual = coalesce(result.pieces if isinstance(result, MergeResult) else result)
    expected = coalesce(serial_sweep(events))
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    return CheckReport(
        ok=expected == actual,
        expected=expected,
        actual=actual,
        only_expected=missing,
        only_actual=extra,
    )


# --------------------------------------------------------------------------
# Transfer-mode accounting
# --------------------------------------------------------------------------


def boundary_summary(nodes: Sequence[PartitionResult]) -> dict:
    """Compact description of every partition's outgoing boundary state.

    This is what a downstream stage needs to resume: which sources are live at
    each boundary and their earliest live start event.  Size is
    O(boundaries * sources) regardless of how many events a partition saw.
    """

    summaries = [
        {
            "index": node.index,
            "lo": node.lo,
            "hi": node.hi,
            "live_sources": len(node.outgoing),
            "state": _state_to_json(node.outgoing),
            "events_seen": node.event_count,
            "pieces": len(node.pieces),
        }
        for node in sorted(nodes, key=lambda n: n.index)
    ]
    return {"partitions": summaries, "bytes": encoded_size(summaries)}


def _event_set_bytes(events: Sequence) -> int:
    return encoded_size([[e.ts, e.op, e.source, e.weight, e.priority] for e in events])


def compare_transfer_modes(
    traces: Mapping[str, Sequence],
    *,
    partitions: int = 4,
    workers: int | None = None,
    spill_threshold: int | None = None,
    spill_dir: str | None = None,
    spill_index: int | None = 0,
) -> dict:
    """Run both transfer modes on the same input and report their costs.

    Communication volume is the bytes each mode ships into the workers (JSON
    proxy).  Recovery cost is the bytes a restarted stage re-reads to rebuild
    a boundary: full activity set versus boundary summary.
    """

    events = normalize_events(e for evs in traces.values() for e in evs)

    def mode_spill_dir(name: str) -> str | None:
        # Give each mode its own subdirectory so the two runs cannot clobber
        # each other's spill file for the same partition index.
        if spill_dir is None:
            return None
        path = os.path.join(spill_dir, name)
        os.makedirs(path, exist_ok=True)
        return path

    summary = merge_partition_traces(
        traces, partitions=partitions, workers=workers,
        mode=TRANSFER_MODE_SUMMARY, spill_threshold=spill_threshold,
        spill_dir=mode_spill_dir("summary"), spill_index=spill_index,
    )
    full = merge_partition_traces(
        traces, partitions=partitions, workers=workers,
        mode=TRANSFER_MODE_FULL, spill_threshold=spill_threshold,
        spill_dir=mode_spill_dir("full"), spill_index=spill_index,
    )

    summary_check = check_against_serial(summary, events)
    full_check = check_against_serial(full, events)
    report = boundary_summary(summary.partitions)

    # Recovery is per restarted partition. In full mode the restarted worker
    # must be handed the whole activity set; in summary mode it only needs its
    # own left-boundary state. Report the worst case over partitions.
    full_bytes = _event_set_bytes(events)
    summary_state_bytes = [encoded_size(_state_to_json(s)) for s in summary.stocks]
    recovery_full = full_bytes
    recovery_summary = max(summary_state_bytes, default=0)

    return {
        "partitions": len(summary.partitions),
        "summary": {
            "ok": summary_check.ok,
            "inbound_bytes": summary.inbound_bytes,
            "wall_seconds": summary.wall_seconds,
            "spilled": [p.spill_path for p in summary.spilled],
            "boundary_summary_bytes": report["bytes"],
        },
        "full": {
            "ok": full_check.ok,
            "inbound_bytes": full.inbound_bytes,
            "wall_seconds": full.wall_seconds,
            "spilled": [p.spill_path for p in full.spilled],
        },
        "communication_ratio_full_over_summary": (
            full.inbound_bytes / summary.inbound_bytes
            if summary.inbound_bytes
            else float("inf")
        ),
        "recovery": {
            "full_activity_bytes": recovery_full,
            "boundary_summary_bytes": recovery_summary,
            "full_activity_events": len(events),
            "ratio_full_over_summary": (
                recovery_full / recovery_summary
                if recovery_summary
                else float("inf")
            ),
        },
        "checks": {"summary": summary_check, "full": full_check},
    }


# --------------------------------------------------------------------------
# Recovery and helpers
# --------------------------------------------------------------------------


def recover_spilled(path: str) -> PartitionResult:
    """Rebuild one partition from its spill file."""

    return load_spilled(path)


def summarise_result(result: MergeResult) -> dict:
    return {
        "mode": result.mode,
        "partitions": len(result.partitions),
        "pieces": len(result.pieces),
        "inbound_bytes": result.inbound_bytes,
        "spill_files": [p.spill_path for p in result.spilled],
        "wall_seconds": result.wall_seconds,
        "worker_processes": result.worker_processes,
        "live_at_boundaries": [
            {source: len(starts) for source, starts in sorted(state.items())}
            for state in result.stocks
        ],
    }


def fingerprint(intervals: Sequence[Interval]) -> str:
    """Stable digest used to compare a recovered partition to a fresh run."""

    payload = json.dumps([_interval_to_json(i) for i in intervals], separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
