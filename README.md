# interval_merge

Partition-parallel merge of weighted start/end events. Given one or more event
traces, produce a timeline of half-open intervals where each interval carries
the weight and source of the **highest-priority live source**. Spans may cross
any number of data partitions; work is split into time regions swept by worker
processes and stitched back together by a cheap coordinator.

```
ts   op      source  weight  priority
0    start   audio   1.0     1
0    start   video   2.0     2
5    end     video   2.0     2
5    start   video   3.0     2
6    start   sync    9.0     5
10   end     video   3.0     2
12   end     sync    9.0     5
```

```console
$ PYTHONPATH=src python3 -m interval_merge examples/demo_events.txt --partitions 3 --compare
```

## Semantics

**Time model.** Intervals are half-open `[start, end)`. A source is live from
its start instant up to but not including its end instant.

**Same-instant starts and stops** are applied together, ends before starts:

* a source switching off at `t` and another switching on at `t` do not share
  the point `t`;
* a source that stops and restarts at `t` yields two touching intervals
  (`[.., t)` then `[t, ..)`), each with its own weight;
* a lone start and end for the same source at `t` with nothing open reads as
  "off, then on".

**Spans per source** are a stack (LIFO): an end closes the most recently opened
span, and a source's effective weight is that of its most recent open start.
Nested spans therefore unwind correctly.

**Winner selection.** Among live sources the highest `priority` wins; equal
priorities go to the lexicographically smallest source name, so output is
deterministic. Only the winner contributes weight — emitted weight is the
winner's weight, not a sum over live sources.

**Input contract.** For a given `(ts, op, source)` the weight and priority must
agree across duplicate events; conflicts are rejected (otherwise the result
would depend on input order). Identical duplicates are collapsed.

`serial_sweep(events)` is the single-threaded oracle implementing this exactly;
everything else must agree with it.

## How the parallel merge works

1. **Partition.** `partition_events` splits the timeline into contiguous
   regions `[lo, hi)` on real event timestamps; events at an edge go right.
2. **Compose transfer functions.** Each region's effect on boundary liveness
   is computed from the region alone (`local_transfer`): how many ends had no
   local start to close (`deficit`) and which starts stayed open. Folding these
   gives the inherited liveness at every region's left edge (`compose_states`)
   in O(sources) per boundary — no re-reading past events.
3. **Sweep in parallel.** Each worker gets its slice plus an O(sources)
   boundary state and emits the winner intervals for its region
   (`sweep_region`, run via `ProcessPoolExecutor`).
4. **Merge.** The coordinator clips each region's pieces to its bounds, orders
   them, and coalesces adjacent pieces with the same winner.

A partition whose slice contains **only an end event** is handled by step 2:
the end consumes inherited liveness rather than crashing or being dropped. A
stray end with no start anywhere (including at the very start of the trace) is
ignored.

## Spill and recovery

Setting `spill_threshold` makes one partition (`spill_index`) write its result
to a JSONL spill file instead of holding it in memory. `load_spilled(path)`
rebuilds the `PartitionResult` (pieces + outgoing boundary state) exactly, so a
restarted partition reproduces the fresh run byte for byte.

## Transfer modes: full activity vs boundary summary

Two ways to give a worker what it needs:

| mode | worker receives | recovery after restart |
|------|-----------------|------------------------|
| `summary` | its slice + O(sources) boundary state | boundary state only |
| `full` | the entire activity set; re-sweeps and clips | the whole activity set |

Both produce the oracle's answer. `compare_transfer_modes` reports, for the
same input:

* **communication volume** — bytes shipped into all workers;
* **recovery cost** — bytes a single restarted partition re-reads.

The summary mode's advantage grows with event volume and partition count,
because its per-boundary payload depends on the number of *live sources*, not
on how many events passed through. On the demo scenario the full mode ships
~2× the bytes and re-reads ~4× more to recover one partition; on long traces
the gap widens sharply.

## Layout

```
src/interval_merge/
  events.py     event model, normalisation, half-open intervals, coalescing
  oracle.py     serial_sweep -- the single-threaded reference
  worker.py     region sweep, composable transfer, spill/load (picklable)
  partition.py  partitioning, fan-out, merge, verification, cost accounting
  __main__.py   CLI
tests/
  test_interval_merge.py   unit + agreement + spill + accounting tests
  test_randomised.py       property tests against the oracle
  stress.py                heavier randomised run incl. process pools
examples/
  demo_events.txt          sample input
  scenario.py              end-to-end walkthrough
```

## Tests

pytest is not required; the suite uses `unittest`:

```console
$ PYTHONPATH=src python3 -m unittest discover -s tests -v
$ PYTHONPATH=src python3 tests/stress.py
```
