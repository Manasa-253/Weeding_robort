import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

try:
    import cv2
    import numpy as np

    from scripts import field_kit
except ImportError:
    np = None


def texture(seed, size=(800, 1300)):
    return np.random.default_rng(seed).integers(60, 190, (*size, 3)).astype(np.uint8)


@unittest.skipIf(np is None, "AI dependencies are not installed")
class FieldKitTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "field"
        self.addCleanup(self.temp.cleanup)

    def run_kit(self, *args):
        with redirect_stdout(StringIO()) as out:
            code = field_kit.main(["--root", str(self.root), *args])
        return code, out.getvalue()

    def session(self, row="row1", height="60"):
        self.run_kit("new", "--row", row, "--date", "2026-11-25", "--camera-height-cm", height)
        return self.root / f"2026-11-25_{row}"

    def test_sessions_are_not_overwritten_and_names_are_checked(self):
        self.session()
        for row in ("row1", "Row 2", "../x"):
            with self.assertRaises(SystemExit):
                self.run_kit("new", "--row", row, "--date", "2026-11-25")

    def test_import_copies_without_touching_originals(self):
        folder, source = self.session(), Path(self.temp.name) / "sd"
        source.mkdir()
        cv2.imwrite(str(source / "a.png"), texture(1))
        (source / "b.HEIC").write_bytes(b"x")
        (source / "._a.png").write_bytes(b"x")
        before = (source / "a.png").read_bytes()
        for expected in (1, 2):
            code, _ = self.run_kit("import", "--session", str(folder), "--source", str(source))
            self.assertEqual((code, len(list((folder / "images").iterdir()))), (0, expected))
        self.assertEqual((source / "a.png").read_bytes(), before)

    def test_import_needs_a_session(self):
        with self.assertRaises(SystemExit):
            self.run_kit("import", "--session", str(self.root), "--source", self.temp.name)

    def test_check_flags_blur_duplicates_dark_and_unreadable(self):
        images = self.session() / "images"
        base = texture(1)
        for name, frame in (("a", base), ("b", texture(2)), ("c", texture(3)), ("dup", base),
                            ("blur", cv2.GaussianBlur(texture(4), (0, 0), 9)),
                            ("dark", (texture(5) * 0.1).astype(np.uint8))):
            cv2.imwrite(str(images / f"{name}.png"), frame)
        (images / "bad.png").write_bytes(b"not an image")
        rows, problems = field_kit.check_sessions(self.root)
        issues = {r["image"]: r["issues"] for r in rows}
        self.assertEqual((issues["a.png"], issues["b.png"]), ("", ""))
        self.assertIn("near_duplicate_of:a.png", issues["dup.png"])
        self.assertIn("blurred", issues["blur.png"])
        self.assertNotEqual(issues["dark.png"], "")
        self.assertEqual(issues["bad.png"], "unreadable")
        self.assertTrue(any("rows with good images" in p for p in problems))

    def test_check_passes_with_enough_rows_and_reports_height_change(self):
        for k, row in enumerate(("row1", "row2", "row3")):
            images = self.session(row) / "images"
            for i in range(10):
                cv2.imwrite(str(images / f"{row}_{i}.png"), texture(100 * k + i, (700, 1024)))
        self.assertEqual(self.run_kit("check")[0], 0)
        self.assertTrue((self.root / "check.csv").exists())
        self.session("row4", height="90")
        _, problems = field_kit.check_sessions(self.root)
        self.assertTrue(any("different camera heights" in p for p in problems))

    def test_check_without_sessions_fails(self):
        self.assertEqual(self.run_kit("check")[0], 1)


if __name__ == "__main__":
    unittest.main()
