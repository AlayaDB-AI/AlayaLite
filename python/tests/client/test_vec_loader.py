# SPDX-FileCopyrightText: 2025 AlayaDB.AI
#
# SPDX-License-Identifier: AGPL-3.0-only

"""Tests for vector loader utilities."""

import json
import os
import tempfile
import unittest

import numpy as np
from alayalite.utils import load_fvecs, load_ivecs, load_npy_jsonl_dataset


class TestVectorLoaders(unittest.TestCase):
    """Test cases for fvecs and ivecs loader functions."""

    def test_load_fvecs(self):
        expected = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)

        with tempfile.NamedTemporaryFile(delete=False) as tmpfile:
            for vec in expected:
                dim = len(vec)
                tmpfile.write(dim.to_bytes(4, byteorder="little"))
                tmpfile.write(vec.tobytes())

        result = load_fvecs(tmpfile.name)
        np.testing.assert_array_equal(result, expected)
        os.unlink(tmpfile.name)

    def test_load_ivecs(self):
        expected = np.array([[1, 2], [3, 4]], dtype=np.int32)

        with tempfile.NamedTemporaryFile(delete=False) as tmpfile:
            for vec in expected:
                dim = len(vec)
                tmpfile.write(dim.to_bytes(4, byteorder="little"))
                tmpfile.write(vec.tobytes())

        result = load_ivecs(tmpfile.name)
        np.testing.assert_array_equal(result, expected)
        os.unlink(tmpfile.name)

    def test_empty_file(self):
        with tempfile.NamedTemporaryFile(delete=False) as tmpfile:
            pass

        result_f = load_fvecs(tmpfile.name)
        self.assertEqual(result_f.shape, (0,))

        result_i = load_ivecs(tmpfile.name)
        self.assertEqual(result_i.shape, (0,))

        os.unlink(tmpfile.name)


class TestNpyJsonlDataset(unittest.TestCase):
    """Test cases for load_npy_jsonl_dataset."""

    VECTORS = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)

    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
        self.addCleanup(self._dir.cleanup)

    def _load(self, payload_lines, vectors=VECTORS, **kwargs):
        vectors_path = os.path.join(self._dir.name, "vectors.npy")
        payloads_path = os.path.join(self._dir.name, "payloads.jsonl")
        np.save(vectors_path, vectors)
        with open(payloads_path, "w", encoding="utf-8") as payloads:
            payloads.writelines((line if isinstance(line, str) else json.dumps(line)) + "\n" for line in payload_lines)
        return load_npy_jsonl_dataset(vectors_path, payloads_path, mmap_mode=None, **kwargs)

    def test_generates_row_ids(self):
        dataset = self._load([{"label": "A", "price": 10}, {"label": "B", "price": 20}])

        np.testing.assert_array_equal(np.asarray(dataset.vectors), self.VECTORS)
        self.assertEqual(dataset.item_ids, ["0", "1"])
        self.assertEqual(dataset.documents, ["", ""])
        self.assertEqual(dataset.metadata_list, [{"label": "A", "price": 10}, {"label": "B", "price": 20}])

    def test_extracts_id_and_document_fields(self):
        dataset = self._load(
            [{"item_id": "a", "document": "Doc A", "label": "A"}, {"item_id": 7, "document": None, "label": "B"}],
            item_id_field="item_id",
            document_field="document",
        )

        self.assertEqual(dataset.item_ids, ["a", "7"])
        self.assertEqual(dataset.documents, ["Doc A", ""])
        self.assertEqual(dataset.metadata_list, [{"label": "A"}, {"label": "B"}])

    def test_keeps_only_selected_metadata_fields(self):
        dataset = self._load(
            [{"item_id": "a", "score": 10, "group": "x"}, {"item_id": "b", "score": 20, "group": "y"}],
            item_id_field="item_id",
            metadata_fields=["score"],
        )

        self.assertEqual(dataset.item_ids, ["a", "b"])
        self.assertEqual(dataset.metadata_list, [{"score": 10}, {"score": 20}])

    def test_skips_blank_lines_without_shifting_row_ids(self):
        dataset = self._load(["", {"score": 10}, "", {"score": 20}])

        self.assertEqual(dataset.item_ids, ["0", "1"])
        self.assertEqual(dataset.metadata_list, [{"score": 10}, {"score": 20}])

    def test_limit_truncates_vectors_and_payloads(self):
        dataset = self._load([{"score": 10}, {"score": 20}], limit=1)

        np.testing.assert_array_equal(np.asarray(dataset.vectors), self.VECTORS[:1])
        self.assertEqual(dataset.metadata_list, [{"score": 10}])

    def test_rejects_malformed_inputs(self):
        cases = {
            "limit must be greater than 0": ([{}, {}], {"limit": 0}),
            "2D numpy array": ([{}], {"vectors": np.zeros(2, dtype=np.float32)}),
            "must be an object": ([[1, 2], {}], {}),
            "Missing item_id field: id": ([{}, {}], {"item_id_field": "id"}),
            "Missing document field: text": ([{}, {}], {"document_field": "text"}),
            "2 vectors vs 1 payloads": ([{}], {}),
        }
        for message, (lines, kwargs) in cases.items():
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self._load(lines, **kwargs)


if __name__ == "__main__":
    unittest.main()
