"""Partition worker: local sweep, composable transfer, optional spill.

Every worker is a pure function of ``(local event slice, inherited boundary
state, region bounds)``; that is what makes the partition step parallel and a
single partition restartable without touching the rest.

State representation
--------------------
Per source, a **stack** of live start events (earliest first; the top is the
most recent start).  An end closes the most recent unmatched start (LIFO:
"off closes the span that was switched on last").  For ordinary on/off traces
a source has at most one live start, so the state is O(sources) -- that is the
whole point of the boundary-summary transfer mode.

Composable transfer
-------------------
Sweeping a slice with an *empty* inherited state already tells us everything
the next partition needs:

* ``deficit`` -- how many ends found the local stack empty.  Given inherited
  liveness, exactly those ends pop the inherited stack (LIFO) instead.
* ``unmatched_starts`` -- the local stack that survives the slice.

The inherited stack sits entirely *below* the local starts, so pops that fall
through to it are independent of the local pushes.  Hence the state after the
slice is simply ``inherited[:len - deficit] + unmatched_starts``: the transfer
function composes with O(sources) work and no knowledge of past event volume.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from typing import Mapping, Sequence

from .events import END, Event, Interval

State = dict[str, list[Event]]  # source -> live start events, earliest first


# --------------------------------------------------------------------------
# Serialisation (also the communication-size proxy)
# --------------------------------------------------------------------------


def _state_to_json(state: Mapping[str, Sequence[Event]]) -> dict[str, list[list]]:
    return {
        source: [[e.ts, e.weight, e.priority] for e in starts]
        for source, starts in state.items()
        if starts
    }


def _state_from_json(raw: Mapping[str, Sequence[Sequence[float]]]) -> State:
    return {
        source: [Event(float(ts), "start", source, float(w), int(p)) for ts, w, p in starts]
        for source, starts in raw.items()
    }


def _interval_to_json(interval: Interval) -> list:
    return [interval.start, interval.end, interval.source, interval.weight, interval.priority]


def _interval_from_json(raw: Sequence) -> Interval:
    start, end, source, weight, priority = raw
    return Interval(float(start), float(end), str(source), float(weight), int(priority))


def _event_to_json(event: Event) -> list:
    return [event.ts, event.op, event.source, event.weight, event.priority]


def encoded_size(payload: object) -> int:
    """Wire-size proxy: compact JSON byte length."""

    return len(json.dumps(payload, separators=(",", ":")).encode("utf-8"))


# --------------------------------------------------------------------------
# Ranking and sweep
# --------------------------------------------------------------------------


def representative(starts: Sequence[Event]) -> Event:
    """The source's current activation: the most recently opened span (top)."""

    return starts[-1]


def choose_winner(live: Mapping[str, Sequence[Event]]) -> Event | None:
    """Highest priority live source; ties go to the smallest source name.

    Each source is represented by its most recent open start, matching the
    LIFO rule: the latest "on" defines the source's effective weight and
    priority until it is switched off and the previous span resumes.
    """

    best: Event | None = None
    for starts in live.values():
        if not starts:
            continue
        rep = representative(starts)
        if best is None or rep.priority > best.priority or (
            rep.priority == best.priority and rep.source < best.source
        ):
            best = rep
    return best


def sweep_region(
    events: Sequence[Event],
    lo: float,
    hi: float,
    inherited: Mapping[str, Sequence[Event]] | None = None,
) -> tuple[list[Interval], State]:
    """Sweep a slice within ``[lo, hi)`` starting from ``inherited`` liveness.

    Returns the winner intervals inside the region and the state at ``hi``.
    Events exactly at ``lo`` belong here and are applied before the first
    segment; events at ``hi`` belong to the next region.
    """

    live: dict[str, list[Event]] = {s: list(starts) for s, starts in (inherited or {}).items()}
    local = sorted(e for e in events if lo <= e.ts < hi)
    out: list[Interval] = []

    def apply(event: Event) -> None:
        starts = live.setdefault(event.source, [])
        if event.op == END:
            if starts:
                starts.pop()  # LIFO: off closes the most recent open span
        else:
            starts.append(event)

    i, n = 0, len(local)
    while i < n and local[i].ts == lo:
        apply(local[i])
        i += 1

    prev_ts = lo
    prev_best = choose_winner(live)
    while i < n:
        ts = local[i].ts
        if prev_best is not None and ts > prev_ts:
            out.append(Interval(prev_ts, ts, prev_best.source, prev_best.weight, prev_best.priority))
        while i < n and local[i].ts == ts:
            apply(local[i])
            i += 1
        prev_ts = ts
        prev_best = choose_winner(live)
    if prev_best is not None and hi > prev_ts:
        out.append(Interval(prev_ts, hi, prev_best.source, prev_best.weight, prev_best.priority))

    outgoing: State = {s: list(starts) for s, starts in live.items() if starts}
    return out, outgoing


# --------------------------------------------------------------------------
# Composable transfer
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Transfer:
    """What a slice does to inherited liveness, computed from the slice alone."""

    deficit: dict[str, int]
    unmatched_starts: dict[str, tuple[Event, ...]]


def local_transfer(events: Sequence[Event]) -> Transfer:
    """Sweep the slice with empty inherited state and report its net effect."""

    live: dict[str, list[Event]] = {}
    deficit: dict[str, int] = {}
    for event in sorted(events):
        starts = live.setdefault(event.source, [])
        if event.op == END:
            if starts:
                starts.pop()
            else:
                deficit[event.source] = deficit.get(event.source, 0) + 1
        else:
            starts.append(event)
    unmatched = {s: tuple(starts) for s, starts in live.items() if starts}
    return Transfer(deficit, unmatched)


def apply_transfer(state: Mapping[str, Sequence[Event]], transfer: Transfer) -> State:
    """Compose one slice's transfer onto an inherited state."""

    out: State = {}
    sources = set(state) | set(transfer.deficit) | set(transfer.unmatched_starts)
    for source in sources:
        inherited = list(state.get(source, ()))
        dropped = min(len(inherited), transfer.deficit.get(source, 0))
        kept = inherited[: len(inherited) - dropped]
        merged = kept + list(transfer.unmatched_starts.get(source, ()))
        if merged:
            out[source] = merged
    return out


def compose_states(
    transfers: Sequence[Transfer],
    initial: Mapping[str, Sequence[Event]] | None = None,
) -> list[State]:
    """Fold transfers into the live state at each partition's left boundary.

    ``states[i]`` is the inherited state for partition ``i``; the final state
    after the last partition is dropped (the caller can extend the list if it
    needs the right edge too).
    """

    state: State = {s: list(v) for s, v in (initial or {}).items() if v}
    states: list[State] = []
    for transfer in transfers:
        states.append({s: list(v) for s, v in state.items() if v})
        state = apply_transfer(state, transfer)
    return states


# --------------------------------------------------------------------------
# Worker entry point
# --------------------------------------------------------------------------


@dataclass
class PartitionResult:
    index: int
    lo: float
    hi: float
    pieces: list[Interval]
    outgoing: State
    spilled: bool = False
    spill_path: str | None = None
    spilled_bytes: int = 0
    inbound_bytes: int = 0
    event_count: int = 0


def _spill_path(spill_dir: str, index: int) -> str:
    return os.path.join(spill_dir, f"partition-{index:04d}.jsonl")


def partition_trace(
    index: int,
    events: Sequence[Event],
    lo: float,
    hi: float,
    inherited: Mapping[str, Sequence[Event]] | None = None,
    *,
    spill_threshold: int | None = None,
    spill_dir: str | None = None,
    full_activity: Sequence[Event] | None = None,
) -> PartitionResult:
    """Run one partition.

    ``full_activity`` switches the worker to full-activity-set mode: it ignores
    its slice for computation and re-sweeps the entire event set, then clips to
    ``[lo, hi)``.  That is the communication-heavy reference behaviour.
    """

    if full_activity is not None:
        from .oracle import serial_sweep

        pieces = [
            clipped
            for piece in serial_sweep(full_activity)
            for clipped in [piece.overlap(lo, hi)]
            if clipped is not None
        ]
        _, outgoing = sweep_region(events, lo, hi, inherited)
        inbound = encoded_size([_event_to_json(e) for e in full_activity])
    else:
        pieces, outgoing = sweep_region(events, lo, hi, inherited)
        inbound = encoded_size([_event_to_json(e) for e in events]) + encoded_size(
            _state_to_json(inherited or {})
        )

    result = PartitionResult(
        index=index,
        lo=lo,
        hi=hi,
        pieces=pieces,
        outgoing=outgoing,
        inbound_bytes=inbound,
        event_count=len(events),
    )

    heavy = spill_threshold is not None and (
        len(events) > spill_threshold or len(pieces) > spill_threshold
    )
    if heavy:
        directory = spill_dir or tempfile.mkdtemp(prefix="interval-merge-")
        os.makedirs(directory, exist_ok=True)
        path = _spill_path(directory, index)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "index": index,
                        "lo": lo,
                        "hi": hi,
                        "pieces": [_interval_to_json(p) for p in pieces],
                        "outgoing": _state_to_json(outgoing),
                    },
                    separators=(",", ":"),
                )
            )
            handle.write("\n")
        result.spilled = True
        result.spill_path = path
        result.spilled_bytes = os.path.getsize(path)

    return result


def load_spilled(path: str) -> PartitionResult:
    """Recover a partition result from its spill file (restart path)."""

    with open(path, "r", encoding="utf-8") as handle:
        raw = json.loads(handle.readline())
    return PartitionResult(
        index=int(raw["index"]),
        lo=float(raw["lo"]),
        hi=float(raw["hi"]),
        pieces=[_interval_from_json(p) for p in raw["pieces"]],
        outgoing=_state_from_json(raw["outgoing"]),
        spilled=True,
        spill_path=path,
        spilled_bytes=os.path.getsize(path),
    )


def run_trace(payload: dict) -> PartitionResult:
    """Picklable wrapper used by ``ProcessPoolExecutor``."""

    return partition_trace(
        index=payload["index"],
        events=payload["events"],
        lo=payload["lo"],
        hi=payload["hi"],
        inherited=payload.get("inherited"),
        spill_threshold=payload.get("spill_threshold"),
        spill_dir=payload.get("spill_dir"),
        full_activity=payload.get("full_activity"),
    )
