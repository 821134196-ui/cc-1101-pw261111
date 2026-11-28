"""Partition-parallel merge of weighted interval events.

Public API
----------
merge_partition_traces(traces, ...)   -- partition a trace, sweep regions in
                                         worker processes, merge the pieces
compare_transfer_modes(traces, ...)   -- run summary vs full transfer modes and
                                         report communication / recovery cost
serial_sweep(events)                  -- single-threaded oracle
check_against_serial(result, events)  -- compare merged output to the oracle
boundary_summary(nodes)               -- compact, merge-complete state summary
"""

from .events import (
    END,
    START,
    Event,
    Interval,
    coalesce,
    normalize_events,
    parse_events,
)
from .oracle import serial_sweep
from .partition import (
    TRANSFER_MODE_FULL,
    TRANSFER_MODE_SUMMARY,
    Partition,
    boundary_summary,
    check_against_serial,
    compare_transfer_modes,
    merge_partition_traces,
    partition_events,
    summarise_result,
)
from .worker import (
    PartitionResult,
    compose_states,
    load_spilled,
    local_transfer,
    partition_trace,
    run_trace,
    sweep_region,
)

__all__ = [
    "END",
    "START",
    "Event",
    "Interval",
    "Partition",
    "PartitionResult",
    "TRANSFER_MODE_FULL",
    "TRANSFER_MODE_SUMMARY",
    "boundary_summary",
    "check_against_serial",
    "coalesce",
    "compare_transfer_modes",
    "compose_states",
    "load_spilled",
    "local_transfer",
    "merge_partition_traces",
    "normalize_events",
    "parse_events",
    "partition_events",
    "partition_trace",
    "run_trace",
    "serial_sweep",
    "summarise_result",
    "sweep_region",
]
