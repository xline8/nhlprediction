"""Smoke tests that need no NHL data.

The model scripts run top to bottom on import, so they cannot be imported
in a test. What can be checked cheaply: every script parses, the frozen
constants the README quotes still match the code, and no personal paths
or slip-repricing code creep back in.
"""

import ast
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS = sorted((ROOT / "models").glob("*.py")) + sorted((ROOT / "scripts").glob("*.py"))


class TestSmoke(unittest.TestCase):
    def test_scripts_parse(self):
        self.assertTrue(SCRIPTS)
        for path in SCRIPTS:
            with self.subTest(path=path.name):
                ast.parse(path.read_text(encoding="utf-8"))

    def test_no_personal_paths_or_slip_code(self):
        for path in SCRIPTS:
            text = path.read_text(encoding="utf-8")
            with self.subTest(path=path.name):
                self.assertNotIn("/home/", text)
                self.assertNotIn("SLIP", text)

    def test_frozen_constants_match_readme(self):
        v4 = (ROOT / "models/model_v4.py").read_text(encoding="utf-8")
        self.assertRegex(v4, r"P1_SHARE\s*=\s*0\.295")
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("29.5%", readme)
        self.assertIn("0.6846", readme)

    def test_no_em_dashes(self):
        for path in SCRIPTS + [ROOT / "README.md"]:
            with self.subTest(path=path.name):
                self.assertNotIn("\u2014", path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
