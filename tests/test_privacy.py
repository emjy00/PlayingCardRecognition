"""Check privacy filters using fictitious account and device names."""
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from privacy import redact


class PrivacyTests(unittest.TestCase):
    @patch.dict(os.environ, USERNAME="demo_account", COMPUTERNAME="demo_machine")
    def test_build_and_exception_output(self):
        for value in [r"C:\Users\DEMO_ACCOUNT\project", r"C:\\Users\\demo_account\\project",
                      OSError("//Demo_Machine/shared/folder")]:
            self.assertNotIn("demo_", redact(value).lower())
            self.assertIn("[private]", redact(value))

    def test_public_message(self):
        self.assertEqual(redact("Model missing"), "Model missing")
