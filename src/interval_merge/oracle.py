"""Single-threaded reference implementation.

``serial_sweep`` shares nothing with the partition machinery except the event
model: it folds a flat, globally sorted event stream and emits one interval
per distinct winner.  Its output is the reference the parallel merge is
checked against.

The composable-transfer scheme in ``worker`` exploits two *local* facts: a
source's liveness depends only on its own events, and the winner among live
sources depends only on their priority and name.  ``serial_sweep`` embodies
the same semantics sequentially so the two can be compared directly.
"""

from __future__ import annotations

from typing import Iterable

from .events import END, Event, Interval, normalize_events


def _better(a: Event, b: Event) -> bool:
    """True when ``a`` outranks ``b``: higher priority, then smaller source."""

    if a.priority != b.priority:
        return a.priority > b.priority
    return a.source < b.source


def serial_sweep(events: Iterable[Event]) -> list[Interval]:
    """Fold every event in timestamp order and emit the winner per segment.

    Between two neighbouring distinct timestamps the winner is constant; the
    sweep emits ``[ts_i, ts_{i+1})`` whenever a source is live at ``ts_i``.
    End events at a timestamp are applied before start events (``Event`` sorts
    END before START), matching the pointwise same-instant convention.
    """

    ordered = normalize_events(events)
    live: dict[str, list[Event]] = {}  # source -> stack of open starts
    out: list[Interval] = []
    prev_ts: float | None = None
    prev_best: Event | None = None

    def best_live() -> Event | None:
        best: Event | None = None
        for starts in live.values():
            if not starts:
                continue
            rep = starts[-1]  # most recent open span represents the source
            if best is None or _better(rep, best):
                best = rep
        return best

    i, n = 0, len(ordered)
    while i < n:
        ts = ordered[i].ts
        if prev_ts is not None and prev_best is not None:
            out.append(
                Interval(prev_ts, ts, prev_best.source, prev_best.weight, prev_best.priority)
            )

        while i < n and ordered[i].ts == ts:
            event = ordered[i]
            starts = live.setdefault(event.source, [])
            if event.op == END:
                if starts:
                    starts.pop()  # LIFO: close the most recent open span
            else:
                starts.append(event)
            i += 1

        prev_ts = ts
        prev_best = best_live()

    if prev_ts is not None and prev_best is not None:
        out.append(
            Interval(prev_ts, float("inf"), prev_best.source, prev_best.weight, prev_best.priority)
        )
    return out
