"""Event model, normalisation and coalescing.

Tie-break convention
--------------------
For one source, spans are tracked as a stack of open start events.  Within a
single timestamp **all ends are applied before any starts** (``Event`` sorts
``"end"`` before ``"start"``).  Consequences:

* A source that stops at ``t`` and another that starts at ``t`` are applied at
  the same instant; because intervals are half-open they do not share ``t``.
* A source whose span ends at ``t`` and immediately restarts at ``t`` closes
  the old span and opens a new one: ``[.., t)`` then ``[t, ..)``, touching but
  not overlapping, each with its own weight.
* A bare start and end for the same source at the *same* instant with nothing
  open before it is read as "off, then on": the end finds nothing to close and
  the start opens a span.  A zero-length pulse is not expressible this way.

The resulting intervals are **half-open** ``[start, end)``: live from the start
instant up to but excluding the end instant.

When several sources are live, the winner is the one with the highest
priority; equal priorities go to the lexicographically smallest source name.
Only the winner contributes weight, so emitted weight is the winner's weight,
not a sum over live sources.

Input contract
--------------
For a given ``(timestamp, op, source)`` the ``weight`` and ``priority`` must
agree across duplicate events; otherwise the winner would depend on input
order.  ``normalize_events`` rejects conflicts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

START = "start"
END = "end"


@dataclass(frozen=True, slots=True, order=True)
class Event:
    """A weighted start/end event for one source.

    Field order is deliberate: events sort by timestamp, then ``op`` (so
    ``"end"`` precedes ``"start"`` at the same instant), then source.
    """

    ts: float
    op: str
    source: str
    weight: float = 0.0
    priority: int = 0

    def __post_init__(self) -> None:
        if self.op not in (START, END):
            raise ValueError(f"op must be {START!r} or {END!r}, got {self.op!r}")


@dataclass(frozen=True, slots=True, order=True)
class Interval:
    """A merged half-open interval ``[start, end)`` carrying its winner."""

    start: float
    end: float
    source: str
    weight: float
    priority: int

    def overlap(self, lo: float, hi: float) -> "Interval | None":
        """Clip to ``[lo, hi)``; return ``None`` when the result is empty."""

        start = max(self.start, lo)
        end = min(self.end, hi)
        if end <= start:
            return None
        return Interval(start, end, self.source, self.weight, self.priority)


def _promote(raw: Event | Mapping[str, object] | Sequence[object]) -> Event:
    if isinstance(raw, Event):
        return raw
    if isinstance(raw, Mapping):
        return Event(**raw)  # type: ignore[arg-type]
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        fields = list(raw)
        if len(fields) < 3:
            raise ValueError(f"expected at least (ts, op, source), got {fields!r}")
        weight = fields[3] if len(fields) > 3 else 0.0
        priority = fields[4] if len(fields) > 4 else 0
        return Event(fields[0], fields[1], fields[2], weight, priority)  # type: ignore[arg-type]
    raise TypeError(f"cannot interpret {raw!r} as an Event")


def normalize_events(
    events: Iterable[Event | Mapping[str, object] | Sequence[object]],
) -> tuple[Event, ...]:
    """Validate, de-duplicate and sort events into canonical fold order."""

    seen: dict[tuple[float, str, str], Event] = {}
    for raw in events:
        event = _promote(raw)
        key = (float(event.ts), event.op, str(event.source))
        promoted = Event(key[0], key[1], key[2], float(event.weight), int(event.priority))
        existing = seen.get(key)
        if existing is None:
            seen[key] = promoted
        elif (existing.weight, existing.priority) != (promoted.weight, promoted.priority):
            raise ValueError(
                f"conflicting weight/priority for {promoted.op} of {promoted.source!r} "
                f"at t={promoted.ts}: {(existing.weight, existing.priority)} vs "
                f"{(promoted.weight, promoted.priority)}"
            )
    return tuple(sorted(seen.values()))


def coalesce(intervals: Iterable[Interval]) -> list[Interval]:
    """Merge touching intervals that share the same winner, weight and priority.

    Comparing merged output on coalesced intervals keeps a winner that stays
    put across intermediate event timestamps from being reported as fragments.
    """

    out: list[Interval] = []
    for interval in sorted(intervals):
        if out:
            last = out[-1]
            if (
                last.end == interval.start
                and last.source == interval.source
                and last.weight == interval.weight
                and last.priority == interval.priority
            ):
                out[-1] = Interval(
                    last.start, interval.end, last.source, last.weight, last.priority
                )
                continue
        out.append(interval)
    return out


def parse_events(lines: Iterable[str]) -> list[Event]:
    """Parse ``ts op source weight priority`` lines (``#`` starts a comment)."""

    events: list[Event] = []
    for line in lines:
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) < 3:
            raise ValueError(f"expected at least 'ts op source', got {line!r}")
        ts = float(fields[0])
        op = fields[1]
        source = fields[2]
        weight = float(fields[3]) if len(fields) > 3 else 0.0
        priority = int(fields[4]) if len(fields) > 4 else 0
        events.append(Event(ts, op, source, weight, priority))
    return events
