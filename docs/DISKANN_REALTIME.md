# Realtime updates for the DiskANN index (alayalite.diskann.RealtimeIndex)

`diskann.Index` updates the on-disk graph synchronously: every `insert` runs a
disk beam search and then rewrites up to R neighbor records, and all updates
share one lock. That path is built for batch throughput, so a single insert
costs milliseconds and concurrent writers queue behind each other.

`diskann.RealtimeIndex` (C++: `alaya::diskann::RealtimeDiskANNIndex`,
`include/index/graph/diskann/realtime/`) keeps the disk graph off the write
path, the way Milvus growing segments, FreshDiskANN and LSM-style engines do:

| Step | What happens |
|---|---|
| insert / upsert | append to a write-ahead log, then add to an in-memory HNSW (the memtable); searchable as soon as the call returns |
| delete | tombstone in the memtable, or hide the disk record from searches |
| merge (background) | freeze a full memtable and fold it into the disk graph with the batched in-place update path (`DiskANNIndex::batch_insert` / `batch_remove_by_labels`) |
| checkpoint | every `checkpoint_every_merges` merges, and on `merge()` / `close()`: flush the disk index, record it in the manifest, delete the covered WAL files |
| search | disk beam search plus every memtable, merged by distance; each label is answered by the copy that currently owns it |

## Usage

```python
import numpy as np
from alayalite import diskann

build = diskann.BuildParams()
build.R, build.L, build.pq_n_chunks = 64, 100, 32
diskann.RealtimeIndex.build("idx", base_vectors, base_ids, build)
# or: diskann.RealtimeIndex.create("idx", dim, build)            # start empty
# or: diskann.RealtimeIndex.from_disk_index("idx", "old_diskann_dir", build)

params = diskann.RealtimeParams()
params.load.num_threads = 16          # concurrent disk searches
params.memtable_capacity = 65536
params.wal_sync = diskann.WalSync.PERIODIC

with diskann.RealtimeIndex.open("idx", params) as index:
    index.insert(vec, 42)              # returns in ~50 us, visible immediately
    index.upsert(new_vec, 42)
    index.remove(7)
    labels, distances = index.search(query, 10)
    index.batch_insert(vectors, ids, num_threads=4)
    index.sync()                       # make every write so far durable
    index.merge()                      # fold everything into the disk graph now
    print(index.stats())
```

`insert` raises `ValueError` for an existing label and `remove` raises
`KeyError` for a missing one; `upsert` replaces silently.

## Parameters

| `RealtimeParams` field | Default | Meaning |
|---|---|---|
| `load` | `LoadParams()` | disk index load parameters; `num_threads` bounds concurrent disk searches |
| `memtable_capacity` | 65536 | vectors per memtable before it is frozen and queued for merging |
| `max_frozen_memtables` | 2 | writers block once this many memtables await merging (backpressure) |
| `memtable` | M=16, ef_construction=128 | memtable HNSW parameters |
| `wal_sync` | `PERIODIC` | `NONE`: survives a process crash; `PERIODIC`: also fsync every `wal_sync_interval_ms`; `ALWAYS`: group-committed fsync before each write returns |
| `wal_sync_interval_ms` | 50 | fsync interval for `PERIODIC` |
| `merge_threads` | 8 | workers per merge; merges share cores with queries |
| `checkpoint_every_merges` | 4 | disk checkpoint frequency |
| `merge_batch_size` | 128 | `batch_insert` chunk size during a merge |
| `merge_interval_ms` | 0 | also freeze a non-empty memtable this old (0 = size only) |
| `background_merge` | True | False: merges run only inside `merge()` |

`RealtimeSearchParams` holds the disk `SearchParams`, `memtable_ef` (default
64) and `disk_overfetch` (default automatic: extra disk results to replace
deleted ones).

## Durability and recovery

Every write is in the WAL before it reaches the memtable. On `open`, the last
checkpoint is loaded and every newer WAL generation is replayed (inserts as
upserts, deletes as delete-if-present), so all writes that were durable under
the chosen `wal_sync` mode survive a crash. A torn record at the end of a WAL
file is discarded. `close()` checkpoints merged data but does not merge the
memtables; their contents stay in the WAL and are replayed by the next `open`.

Disk pages written by merges after the last checkpoint can disagree with that
checkpoint's metadata after a crash. This costs graph quality only: the disk
search bounds-checks neighbor ids and skips free slots, and every label
touched after the checkpoint is hidden or replaced by the replay.

## Performance

SIFT1M (980k base vectors, 128-d, R=64, PQ 32 chunks, whole graph cached,
L=100), replaying a random delete+insert trace one operation at a time on 32
cores (`tests/diskann/bench_diskann_realtime.cpp`, single runs). The 1-writer
rows replay 2,000 deletes and 2,000 inserts; the 4-writer row replays 10,000 of
each into 4,096-vector memtables, so background merges run during the replay.

| | `Index` (synchronous) | `RealtimeIndex` |
|---|---|---|
| insert latency, mean / p99 | 3.23 ms / 7.10 ms | 40 us / 71 us |
| delete latency, mean | 129 us | 2.4 us |
| delete+insert ops/s, 1 writer | 587 | 29,519 |
| delete+insert ops/s, 4 writers | (serialized) | 63,802 |
| found by an immediate self-search | 100% | 100% |
| recall@10 after the ops are merged | 0.9659 | 0.9659 |

With `wal_sync=ALWAYS` an insert costs about 110 to 120 us at the median (one
group-committed fdatasync per batch of concurrent writers).

Search throughput with 8 query threads, 10,000 queries per pass, around
10,000 deletes and 10,000 inserts:

| | `Index` | `RealtimeIndex` |
|---|---|---|
| freshly loaded | 31.7k QPS | 32.2k QPS |
| after the writes, before merging | 27.7k | 26.5k (writes in one memtable) |
| during the merge / flush | 28.2k | 26.0k, slowest query 6 ms |
| after the merge / flush | 28.5k | 28.7k |

The realtime merge here took 4.4 s plus a 5.2 s checkpoint while the 8
threads searched. After the writes both paths serve about 10% fewer queries
than the freshly loaded index; that loss is in the shared disk index, not in
the realtime layer.

## Limits

- Sustained ingest is bounded by merge throughput: in the run above a merge
  folded 10k inserts and 10k deletes into the disk graph in 4.4 s with 8 merge
  threads. Above that rate the memtables fill up and writers block until a
  merge frees one.
- Every memtable adds an HNSW search to each query, about 30 us for a
  10k-vector memtable at `memtable_ef=64`. Frozen memtables waiting for a merge
  add up: with three memtables queries ran at 20.9k QPS instead of 26.5k.
- One process per index directory; the index is not shared across processes.
