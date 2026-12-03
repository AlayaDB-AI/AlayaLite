"""Tests for the realtime (WAL + memtable + background merge) DiskANN index."""

import numpy as np
import pytest
from alayalite import diskann

DIM = 16


def _build_params():
    params = diskann.BuildParams()
    params.R = 16
    params.L = 32
    return params


def _realtime_params(memtable_capacity=64):
    params = diskann.RealtimeParams()
    params.load.update_io = diskann.UpdateIO.BLOCKING
    params.load.num_threads = 4
    params.load.update_insert_threads = 2
    params.load.update_reconnect_threads = 2
    params.memtable_capacity = memtable_capacity
    params.wal_sync = diskann.WalSync.NONE
    return params


def _top1(index, vector):
    labels, _ = index.search(vector, 1)
    return int(labels[0]) if len(labels) else None


@pytest.fixture(name="built")
def fixture_built(tmp_path):
    rng = np.random.default_rng(42)
    vectors = rng.random((200, DIM), dtype=np.float32)
    ids = np.arange(1000, 1200, dtype=np.uint64)
    path = tmp_path / "rt"
    diskann.RealtimeIndex.build(str(path), vectors, ids, _build_params())
    return path, vectors


def test_writes_are_visible_and_survive_reopen(built):
    path, vectors = built
    fresh = np.random.default_rng(7).random((150, DIM), dtype=np.float32)
    replacement = np.random.default_rng(8).random(DIM, dtype=np.float32)
    with diskann.RealtimeIndex.open(str(path), _realtime_params()) as index:
        assert index.size == 200
        for i, vector in enumerate(fresh):
            index.insert(vector, 5000 + i)
            assert _top1(index, vector) == 5000 + i
        index.remove(1003)
        index.remove(5001)
        index.upsert(replacement, 1010)
        assert not index.contains(1003)
        assert not index.contains(5001)
        assert _top1(index, replacement) == 1010
        assert _top1(index, vectors[3]) != 1003
        with pytest.raises(KeyError, match="1003"):
            index.remove(1003)
        with pytest.raises(ValueError, match="already exists"):
            index.insert(fresh[0], 5000)
        index.sync()
        assert index.size == 200 + 150 - 2
    assert not index.is_open

    reopened = diskann.RealtimeIndex.open(str(path), _realtime_params())
    assert reopened.size == 348
    assert not reopened.contains(1003)
    assert _top1(reopened, fresh[10]) == 5010
    reopened.merge()
    stats = reopened.stats()
    assert stats["memtable_labels"] == 0
    assert stats["hidden_disk_labels"] == 0
    assert stats["disk_live_count"] == 348
    assert _top1(reopened, replacement) == 1010
    reopened.close()


def test_batch_apis_and_empty_start(tmp_path):
    path = tmp_path / "empty"
    diskann.RealtimeIndex.create(str(path), DIM, _build_params())
    vectors = np.random.default_rng(3).random((300, DIM), dtype=np.float32)
    ids = np.arange(300, dtype=np.uint64)
    with diskann.RealtimeIndex.open(str(path), _realtime_params(memtable_capacity=128)) as index:
        index.batch_insert(vectors, ids, num_threads=4)
        assert index.size == 300
        labels, distances = index.batch_search(vectors[:20], 5, num_threads=2)
        assert labels.shape == (20, 5)
        assert distances.shape == (20, 5)
        assert (labels[:, 0] == ids[:20]).mean() >= 0.95
        index.batch_remove(np.array([0, 1, 2], dtype=np.uint64))
        with pytest.raises(KeyError):
            index.batch_remove(np.array([0], dtype=np.uint64))
        index.merge()
        assert index.stats()["disk_live_count"] == 297
        assert _top1(index, vectors[50]) == 50
