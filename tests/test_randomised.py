"""Randomised agreement tests: parallel merge vs single-threaded oracle."""

from __future__ import annotations

import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from interval_merge import (
    Event,
    check_against_serial,
    merge_partition_traces,
    serial_sweep,
)
from interval_merge.partition import compare_transfer_modes


def random_trace(rng: random.Random) -> list[Event]:
    """Random well-formed trace: each source's spans never go negative."""

    events: list[Event] = []
    for source in rng.sample(["a", "b", "c", "d", "e"], k=rng.randint(1, 4)):
        weight = round(rng.uniform(0.1, 9.9), 1)
        priority = rng.randint(0, 4)
        open_span = False
        for _ in range(rng.randint(1, 8)):
            ts = rng.randint(0, 20)
            if open_span and rng.random() < 0.55:
                events.append(Event(ts, "end", source, weight, priority))
                open_span = False
            else:
                events.append(Event(ts, "start", source, weight, priority))
                open_span = True
    return events


class RandomisedAgreementTests(unittest.TestCase):
    def test_random_traces_across_partition_counts(self):
        rng = random.Random(20261129)
        for trial in range(120):
            events = random_trace(rng)
            if not events:
                continue
            n = rng.choice([1, 2, 3, 4, 5, 8, 13])
            result = merge_partition_traces({"t": events}, partitions=n, workers=1)
            report = check_against_serial(result, events)
            self.assertTrue(report.ok, f"trial={trial} partitions={n}: {report.diff_lines()}")

    def test_random_traces_both_modes_agree_and_match(self):
        rng = random.Random(7)
        for trial in range(40):
            events = random_trace(rng)
            if not events:
                continue
            report = compare_transfer_modes({"t": events}, partitions=rng.choice([2, 3, 5]), workers=1)
            self.assertTrue(report["checks"]["summary"].ok, f"trial={trial} summary")
            self.assertTrue(report["checks"]["full"].ok, f"trial={trial} full")

    def test_random_unsorted_input_is_normalised(self):
        rng = random.Random(99)
        for _ in range(40):
            events = random_trace(rng)
            shuffled = events[:]
            rng.shuffle(shuffled)
            self.assertEqual(serial_sweep(events), serial_sweep(shuffled))


if __name__ == "__main__":
    unittest.main(verbosity=2)
