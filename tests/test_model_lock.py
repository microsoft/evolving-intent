import os
import unittest

from intent_construction.intent_extraction.core.llm_utils import validate_model_lock


class ModelLockTests(unittest.TestCase):
    def setUp(self):
        self.previous = os.environ.get("EVOLVING_INTENT_ALLOWED_MODEL")
        os.environ["EVOLVING_INTENT_ALLOWED_MODEL"] = "gpt-5.4-mini"

    def tearDown(self):
        if self.previous is None:
            os.environ.pop("EVOLVING_INTENT_ALLOWED_MODEL", None)
        else:
            os.environ["EVOLVING_INTENT_ALLOWED_MODEL"] = self.previous

    def test_matching_request_and_served_model(self):
        validate_model_lock("gpt-5.4-mini", "gpt-5.4-mini")

    def test_request_mismatch(self):
        with self.assertRaises(ValueError):
            validate_model_lock("gpt-5.1")

    def test_served_mismatch(self):
        with self.assertRaises(RuntimeError):
            validate_model_lock("gpt-5.4-mini", "fallback-model")


if __name__ == "__main__":
    unittest.main()
