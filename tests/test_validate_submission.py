"""Checks of the submission format rules (evaluation/possession_metrics.py) and their command line.

A file the validator wrongly accepts is dropped by the organisers, and one it wrongly rejects costs
a submission, so every rule gets a table that breaks only that rule.
"""

import os
import subprocess
import sys
import tempfile
import unittest

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "evaluation"))
sys.path.insert(0, ROOT)

import possession_metrics as pm  # noqa: E402

SCRIPT = os.path.join(ROOT, "evaluation", "validate_submission.py")


def table(labels, frames=None):
    return pd.DataFrame({"frame": list(range(len(labels))) if frames is None else frames,
                         "label": pd.Series(labels, dtype="object")})


class ValidationRules(unittest.TestCase):
    def reason(self, frame, rows=4):
        return pm.validate_submission(frame, rows)

    def test_accepts_every_label_in_any_case_and_spacing(self):
        self.assertIsNone(self.reason(table(list(pm.LABELS)), len(pm.LABELS)))
        self.assertIsNone(self.reason(table(["h", " A ", "x", "H"])))

    def test_rejects_a_wrong_row_count(self):
        self.assertIn("row count 3 != 4", self.reason(table(["H", "H", "A"])))

    def test_rejects_frames_that_start_at_one_repeat_or_are_shuffled(self):
        for frames in ([1, 2, 3, 4], [0, 1, 1, 3], [0, 2, 1, 3]):
            with self.subTest(frames=frames):
                self.assertIn("not 0..3 in order", self.reason(table(["H"] * 4, frames)))

    def test_rejects_fractional_frames(self):
        self.assertIn("not integer", self.reason(table(["H"] * 4, [0.0, 1.0, 2.0, 3.0])))

    def test_reports_blank_labels_instead_of_reading_them_as_abstentions(self):
        self.assertIn("empty label in 2 rows", self.reason(table(["H", None, None, "A"])))

    def test_names_the_unknown_labels(self):
        self.assertIn("HOME", self.reason(table(["H", "HOME", "A", "X"])))


class CommandLine(unittest.TestCase):
    def run_on(self, text, rows):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "entry.csv")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text)
            return subprocess.run([sys.executable, SCRIPT, path, "--rows", str(rows)],
                                  capture_output=True, text=True)

    def test_valid_file_exits_zero(self):
        result = self.run_on("Frame, Label\n0,H\n1,H\n2,A\n", 3)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("reports 2 possessions", result.stdout)

    def test_bad_files_exit_one_with_the_reason(self):
        for text, reason in (("frame,label\n0,H\n1,\n2,A\n", "empty label in 1 rows"),
                             ("frame,team\n0,H\n1,H\n2,A\n", "expected columns")):
            with self.subTest(reason=reason):
                result = self.run_on(text, 3)
                self.assertEqual(result.returncode, 1)
                self.assertIn(reason, result.stdout)

    def test_missing_file_exits_one(self):
        result = subprocess.run([sys.executable, SCRIPT, "no-such-file.csv"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn("no such file", result.stdout)


if __name__ == "__main__":
    unittest.main()
