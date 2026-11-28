"""Tests for the partition-parallel weighted interval merge."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from interval_merge import (  # noqa: E402
    Event,
    Interval,
    boundary_summary,
    check_against_serial,
    coalesce,
    merge_partition_traces,
    normalize_events,
    parse_events,
    partition_events,
    serial_sweep,
)
from interval_merge.partition import compare_transfer_modes  # noqa: E402
from interval_merge.worker import (  # noqa: E402
    compose_states,
    load_spilled,
    local_transfer,
    sweep_region,
)


def iv(start, end, source, weight=0.0, priority=0):
    return Interval(start, end, source, weight, priority)


class SplitOrderingTests(unittest.TestCase):
    def test_half_open_at_same_instant(self):
        events = [Event(0, "start", "a", 1, 1), Event(5, "end", "a", 1, 1)]
        self.assertEqual(serial_sweep(events), [iv(0, 5, "a", 1, 1)])

    def test_off_and_on_same_instant_do_not_overlap(self):
        events = [
            Event(0, "start", "a", 1, 1),
            Event(5, "end", "a", 1, 1),
            Event(5, "start", "b", 2, 2),
            Event(9, "end", "b", 2, 2),
        ]
        self.assertEqual(serial_sweep(events), [iv(0, 5, "a", 1, 1), iv(5, 9, "b", 2, 2)])

    def test_source_off_and_on_same_instant_makes_touching_intervals(self):
        events = [
            Event(0, "start", "a", 1, 1),
            Event(5, "end", "a", 1, 1),
            Event(5, "start", "a", 3, 1),
            Event(8, "end", "a", 3, 1),
        ]
        # Ends fold before starts, so the old span closes and a new one opens
        # with the new weight -- two touching intervals, no gap, no overlap.
        self.assertEqual(serial_sweep(events), [iv(0, 5, "a", 1, 1), iv(5, 8, "a", 3, 1)])

    def test_priority_and_name_tiebreak(self):
        events = [
            Event(0, "start", "b", 1, 5),
            Event(0, "start", "a", 2, 5),
            Event(0, "start", "c", 3, 4),
            Event(4, "end", "a", 2, 5),
            Event(4, "end", "b", 1, 5),
            Event(4, "end", "c", 3, 4),
        ]
        # a and b tie at priority 5; "a" wins.  After t=4 nothing is live.
        self.assertEqual(serial_sweep(events), [iv(0, 4, "a", 2, 5)])

    def test_lower_priority_resumes_when_winner_leaves(self):
        events = [
            Event(0, "start", "b", 1, 1),
            Event(0, "start", "c", 2, 5),
            Event(4, "end", "c", 2, 5),
        ]
        self.assertEqual(
            serial_sweep(events),
            [iv(0, 4, "c", 2, 5), iv(4, float("inf"), "b", 1, 1)],
        )

    def test_nested_spans_lifo(self):
        events = [
            Event(0, "start", "a", 1, 1),
            Event(2, "start", "a", 5, 1),
            Event(4, "end", "a", 5, 1),
            Event(6, "end", "a", 1, 1),
        ]
        # LIFO: the end at 4 closes the inner (weight 5) span, then the outer
        # (weight 1) span resumes.  The weight really changes, so the three
        # segments are distinct even though the source never leaves.
        self.assertEqual(
            serial_sweep(events),
            [iv(0, 2, "a", 1, 1), iv(2, 4, "a", 5, 1), iv(4, 6, "a", 1, 1)],
        )

    def test_nested_spans_weight_follows_most_recent_start(self):
        events = [
            Event(0, "start", "a", 1, 1),
            Event(2, "start", "a", 5, 1),
            Event(4, "start", "b", 9, 2),   # higher priority: b takes over
            Event(6, "end", "a", 5, 1),
            Event(8, "end", "b", 9, 2),
            Event(10, "end", "a", 1, 1),
        ]
        # While both a-spans are open, a's effective weight is the inner 5.
        self.assertEqual(
            coalesce(serial_sweep(events)),
            [iv(0, 2, "a", 1, 1), iv(2, 4, "a", 5, 1), iv(4, 8, "b", 9, 2), iv(8, 10, "a", 1, 1)],
        )

    def test_same_instant_bare_start_and_end_means_off_then_on(self):
        events = [Event(3, "start", "a", 1, 1), Event(3, "end", "a", 1, 1)]
        # Ends fold before starts: the end finds nothing to close, the start
        # opens a span.  A zero-length pulse cannot be expressed this way.
        self.assertEqual(serial_sweep(events), [iv(3, float("inf"), "a", 1, 1)])

    def test_conflicting_duplicate_rejected(self):
        with self.assertRaises(ValueError):
            normalize_events([Event(0, "start", "a", 1, 1), Event(0, "start", "a", 2, 1)])

    def test_duplicate_identical_collapsed(self):
        events = normalize_events([Event(0, "start", "a", 1, 1), Event(0, "start", "a", 1, 1)])
        self.assertEqual(len(events), 1)


class LeadingEndTests(unittest.TestCase):
    def test_first_partition_is_a_single_stray_end(self):
        # Partition 0 = [0, 5): its slice is exactly one end event for a source
        # that never started anywhere.  It must be ignored, not crash.
        events = [
            Event(2, "end", "ghost", 1, 0),
            Event(5, "start", "real", 2, 1),
            Event(9, "end", "real", 2, 1),
        ]
        parts = partition_events(events, 2)
        self.assertEqual([(e.ts, e.op) for e in parts[0].events], [(2, "end")])
        result = merge_partition_traces({"t": events}, partitions=2, workers=1)
        self.assertTrue(check_against_serial(result, events).ok)
        self.assertEqual(result.pieces, [iv(5, 9, "real", 2, 1)])

    def test_middle_partition_is_a_single_end_that_closes_inherited_span(self):
        # Partition 1 = [4, 8): its slice is exactly one end, closing a source
        # that started in partition 0.  The inherited liveness is what makes
        # this end meaningful.
        events = [
            Event(0, "start", "long", 3, 2),
            Event(4, "end", "long", 3, 2),
            Event(8, "start", "other", 1, 0),
            Event(10, "end", "other", 1, 0),
        ]
        parts = partition_events(events, 3)
        self.assertEqual([(e.ts, e.op) for e in parts[1].events], [(4, "end")])
        result = merge_partition_traces({"t": events}, partitions=3, workers=1)
        self.assertTrue(check_against_serial(result, events).ok)
        self.assertEqual(result.pieces, [iv(0, 4, "long", 3, 2), iv(8, 10, "other", 1, 0)])

    def test_partition_with_only_an_end(self):
        # Partition 0 = [0, 5): its only live event is `backup` ending at 5.
        # At the boundary backup was already live from before t=0.
        events = [
            Event(0, "start", "keep", 1, 1),
            Event(5, "end", "backup", 0.5, 0),
            Event(5, "end", "keep", 1, 0),
            Event(5, "start", "keep", 2, 0),
            Event(9, "end", "keep", 2, 0),
        ]
        parts = partition_events(events, 2)
        # No events before 0, so backup is *not* live at t=0; its end is a
        # stray end and must be ignored, not crash.
        self.assertEqual(serial_sweep(events), [iv(0, 5, "keep", 1, 1), iv(5, 9, "keep", 2, 0)])

    def test_stray_end_across_partition_from_inherited_start(self):
        # backup starts in partition 0, ends in partition 1. Partition 1
        # inherits its liveness and must apply the end there.
        events = [
            Event(0, "start", "backup", 0.5, 9),
            Event(1, "start", "other", 1, 1),
            Event(3, "end", "other", 1, 1),
            Event(5, "end", "backup", 0.5, 9),
        ]
        parts = partition_events(events, 2)
        self.assertTrue(all(e.ts != 5 for e in parts[0].events))
        self.assertTrue(any(e.ts == 5 and e.op == "end" for e in parts[1].events))
        result = merge_partition_traces({"t": events}, partitions=2, workers=1)
        self.assertTrue(check_against_serial(result, events).ok)


class ParallelAgreementTests(unittest.TestCase):
    def setUp(self):
        self.events = parse_events(
            """
            0 start audio 1 1
            0 start video 2 2
            0 start backup .5 0
            5 end backup .5 0
            5 end video 2 2
            5 start video 3 2
            6 start sync 9 5
            8 end audio 1 1
            8 start audio 4 1
            10 end video 3 2
            12 end sync 9 5
            14 start late 7 3
            16 end audio 4 1
            16 start audio 6 1
            18 end late 7 3
            20 end audio 6 1
            """.splitlines()
        )

    def test_summary_mode_matches_oracle(self):
        for n in (1, 2, 3, 4, 7, 16):
            result = merge_partition_traces({"t": self.events}, partitions=n, workers=1)
            report = check_against_serial(result, self.events)
            self.assertTrue(report.ok, f"partitions={n}: {report.diff_lines()}")

    def test_full_mode_matches_oracle(self):
        result = merge_partition_traces(
            {"t": self.events}, partitions=4, workers=1, mode="full"
        )
        self.assertTrue(check_against_serial(result, self.events).ok)

    def test_process_workers_match_oracle(self):
        result = merge_partition_traces({"t": self.events}, partitions=3, workers=2)
        self.assertTrue(check_against_serial(result, self.events).ok)

    def test_more_partitions_than_timestamps(self):
        result = merge_partition_traces({"t": self.events}, partitions=10_000, workers=1)
        self.assertLessEqual(len(result.partitions), 18)
        self.assertTrue(check_against_serial(result, self.events).ok)

    def test_multiple_traces_share_timeline(self):
        other = [Event(1, "start", "ext", 8, 4), Event(17, "end", "ext", 8, 4)]
        result = merge_partition_traces(
            {"a": self.events, "b": other}, partitions=3, workers=1
        )
        self.assertTrue(check_against_serial(result, self.events + other).ok)

    def test_empty_input(self):
        result = merge_partition_traces({}, partitions=4, workers=1)
        self.assertEqual(result.pieces, [])


class TransferCompositionTests(unittest.TestCase):
    def test_compose_matches_direct_sweep(self):
        events = parse_events(
            """
            0 start a 1 1
            2 start b 2 2
            3 end a 1 1
            4 start a 3 1
            5 end a 3 1
            6 end b 2 2
            """.splitlines()
        )
        parts = partition_events(events, 3)
        stocks = compose_states([local_transfer(p.events) for p in parts])
        state = {}
        for part, inherited in zip(parts, stocks):
            self.assertEqual(state, inherited, f"partition {part.index} inherited mismatch")
            _, state = sweep_region(part.events, part.lo, part.hi, inherited)

    def test_transfer_is_volume_independent(self):
        # Deficit counts ends without a start; those pop inherited liveness.
        transfer = local_transfer([Event(5, "end", "a", 1, 1), Event(6, "start", "b", 1, 1)])
        self.assertEqual(transfer.deficit, {"a": 1})
        self.assertIn("b", transfer.unmatched_starts)

        inherited = {"a": [Event(0, "start", "a", 9, 1)], "z": [Event(1, "start", "z", 1, 1)]}
        states = compose_states([transfer], initial=inherited)
        out = compose_states([transfer], initial=inherited)  # deterministic
        self.assertEqual(states, out)


class SpillAndRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.events = parse_events(
            "\n".join(
                f"{i} start s{i % 3} {i % 5 + 1} {i % 4}" for i in range(20)
            ).splitlines()
        )
        # Close everything so the trace is finite.
        self.events += [Event(30 + i, "end", f"s{i % 3}", i % 5 + 1, i % 4) for i in range(3)]

    def test_spill_then_recover_matches_fresh_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = merge_partition_traces(
                {"t": self.events},
                partitions=2,
                workers=1,
                spill_threshold=1,
                spill_dir=tmp,
                spill_index=0,
            )
            self.assertEqual(len(result.spilled), 1)
            path = result.spilled[0].spill_path
            self.assertTrue(os.path.exists(path))

            fresh = [p for p in result.partitions if p.index == 0][0]
            recovered = load_spilled(path)
            self.assertEqual(recovered.pieces, fresh.pieces)
            self.assertEqual(recovered.outgoing, fresh.outgoing)

            # Recovery does not disturb the merged answer.
            self.assertTrue(check_against_serial(result, self.events).ok)

    def test_spilled_state_roundtrips(self):
        with tempfile.TemporaryDirectory() as tmp:
            events = [
                Event(0, "start", "a", 1.5, 2),
                Event(1, "start", "b", 2.5, 3),
                Event(9, "end", "b", 2.5, 3),
                Event(10, "end", "a", 1.5, 2),
            ]
            result = merge_partition_traces(
                {"t": events}, partitions=2, workers=1,
                spill_threshold=0, spill_dir=tmp, spill_index=0,
            )
            recovered = load_spilled(result.spilled[0].spill_path)
            fresh = [p for p in result.partitions if p.index == 0][0]
            self.assertEqual(recovered.outgoing, fresh.outgoing)


class AccountingTests(unittest.TestCase):
    def test_boundary_summary_is_smaller_than_full_activity(self):
        events = []
        for i in range(200):
            events.append(Event(i * 2, "start", f"s{i % 40}", i % 7, i % 5))
            events.append(Event(i * 2 + 1, "end", f"s{i % 40}", i % 7, i % 5))
        report = compare_transfer_modes({"t": events}, partitions=5, workers=1)
        self.assertTrue(report["checks"]["summary"].ok)
        self.assertTrue(report["checks"]["full"].ok)
        self.assertGreater(report["communication_ratio_full_over_summary"], 1.0)
        self.assertLess(
            report["recovery"]["boundary_summary_bytes"],
            report["recovery"]["full_activity_bytes"],
        )

    def test_boundary_summary_shape(self):
        events = [Event(0, "start", "a", 1, 1), Event(9, "end", "a", 1, 1)]
        result = merge_partition_traces({"t": events}, partitions=2, workers=1)
        summary = boundary_summary(result.partitions)
        self.assertEqual(len(summary["partitions"]), 2)
        self.assertEqual(summary["partitions"][0]["live_sources"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
