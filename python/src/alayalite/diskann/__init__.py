"""Python bindings for the standalone updatable DiskANN index.

``Index`` updates the on-disk graph synchronously on every call. ``RealtimeIndex``
puts a write-ahead log and an in-memory graph in front of it: writes return in
sub-millisecond time and are searchable immediately, while a background thread
merges them into the disk graph in batches.
"""

from alayalite._alayalitepy import diskann as _diskann_module  # type: ignore[attr-defined]

BuildParams = _diskann_module.BuildParams
Index = _diskann_module.Index
LoadParams = _diskann_module.LoadParams
MemtableParams = _diskann_module.MemtableParams
RealtimeIndex = _diskann_module.RealtimeIndex
RealtimeParams = _diskann_module.RealtimeParams
RealtimeSearchParams = _diskann_module.RealtimeSearchParams
SearchParams = _diskann_module.SearchParams
UpdateIO = _diskann_module.UpdateIO
WalSync = _diskann_module.WalSync

__all__ = [
    "BuildParams",
    "Index",
    "LoadParams",
    "MemtableParams",
    "RealtimeIndex",
    "RealtimeParams",
    "RealtimeSearchParams",
    "SearchParams",
    "UpdateIO",
    "WalSync",
]
