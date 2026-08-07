import json
import tempfile
import unittest
from pathlib import Path

from intent_construction.intent_extraction.generate import load_task_ids


class SweTaskSelectionTests(unittest.TestCase):
    def test_compact_index_removes_internal_task_prefix(self):
        payload = {
            "task_ids": [
                "extracted-swe_bench_verified-test-django__django-10914",
                "extracted-swe_bench_verified-test-sympy__sympy-15599",
            ]
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ids.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            self.assertEqual(
                load_task_ids(str(path)),
                {"django__django-10914", "sympy__sympy-15599"},
            )

    def test_metadata_index_uses_original_ids(self):
        payload = {"samples": [{"original_id": "astropy__astropy-13236"}]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ids.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            self.assertEqual(load_task_ids(str(path)), {"astropy__astropy-13236"})


if __name__ == "__main__":
    unittest.main()
