import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from scripts import onion_data as od
from scripts.onion_video import make_masks


class OnionDataTests(unittest.TestCase):
    def test_roles(self):
        self.assertEqual(od.guess_role("Oignon"), "onion")
        self.assertEqual(od.guess_role("onion weed"), "weed")
        self.assertIsNone(od.guess_role("crop"))
        self.assertEqual(od.roles_for(["crop", "weed"], ["crop=onion"]), {0: "onion", 1: "weed"})
        with self.assertRaises(SystemExit):
            od.roles_for(["crop"], [])
        with self.assertRaises(SystemExit):
            od.roles_for(["crop"], ["crop=banana"])

    def test_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a.txt"
            path.write_text("0 0.5 0.5 0.2 0.2\n1 0 0 1 0 1 1\n")
            labels = od.read_labels(path, 2)
            self.assertEqual([len(p) for _, p in labels], [2, 3])
            for bad in ("2 0.5 0.5 0.1 0.1", "0 0.5 0.5 0.1", "0 nan 0 1 0 1 1"):
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    od.read_labels(path, 2)

    def test_unsafe_zip_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.zip"
            with zipfile.ZipFile(path, "w") as z:
                z.writestr("../evil.txt", "x")
            with self.assertRaises(SystemExit):
                od.extract(path, Path(folder) / "out")
            self.assertFalse((Path(folder).parent / "evil.txt").exists())

    def test_mask_keeps_unlabelled_green_out_of_soil(self):
        frame = np.full((200, 400, 3), (70, 90, 110), np.uint8)
        frame[40:80, 40:80] = (30, 170, 40)  # labelled onion
        frame[120:160, 300:340] = (30, 170, 40)  # nobody labelled this one
        box = np.array([[0.08, 0.15], [0.22, 0.45]])
        empty = np.array([[0.5, 0.1], [0.6, 0.3]])  # box on bare soil
        mask = od.make_mask(frame, [(0, box), (0, empty)], {0: "onion"})
        self.assertEqual(mask[60, 60], od.ONION)
        self.assertEqual(mask[140, 320], od.IGNORE)
        self.assertEqual(mask[40, 220], od.IGNORE)
        self.assertEqual(mask[180, 100], 0)

    def test_overlapping_onion_and_weed_is_ignored(self):
        frame = np.full((100, 100, 3), (70, 90, 110), np.uint8)
        a = np.array([[0.2, 0.2], [0.6, 0.2], [0.6, 0.6], [0.2, 0.6]])
        mask = od.make_mask(frame, [(0, a), (1, a + 0.2)], {0: "onion", 1: "weed"})
        self.assertEqual((mask[30, 30], mask[50, 50], mask[70, 70]), (1, od.IGNORE, 2))

    def test_copies_and_runs_stay_together(self):
        self.assertEqual(od.source_name(Path("IMG_7_jpg.rf.abc123.jpg")), "IMG_7")
        names = ["IMG_7", "IMG_7", "frame_1", "frame_2", "frame_90", "solo", "solo2x"]
        far = [0x1111111111111111 * k for k in range(7)]
        g = od.group_frames(names, far)
        self.assertEqual(g[0], g[1])
        self.assertEqual(g[2], g[3])
        self.assertNotEqual(g[2], g[4])
        near = list(far)
        near[5] = far[4] ^ 1
        g = od.group_frames(names, near)
        self.assertEqual(g[4], g[5])

    def test_split_never_cuts_a_group(self):
        groups = [i // 3 for i in range(120)]
        names = [f"n{i}" for i in range(120)]
        splits = od.assign_splits(groups, names)
        for g in set(groups):
            self.assertEqual(len({s for s, k in zip(splits, groups) if k == g}), 1)
        for s in ("val", "test"):
            self.assertTrue(15 <= splits.count(s) <= 24)

    def test_video_masks_drop_specks_and_doubt(self):
        p = np.zeros((3, 100, 100), np.float32)
        p[0] = 1
        p[:, 10:30, 10:30] = np.array([0, 1, 0], np.float32)[:, None, None]
        p[:, 60, 60] = (0, 1, 0)  # one-pixel speck
        p[:, 70:90, 70:90] = np.array([0.3, 0.3, 0.4], np.float32)[:, None, None]
        (onion, onions), (weed, weeds) = make_masks(p, 1.0, 0.5)
        self.assertEqual((onions, weeds), (1, 0))
        self.assertEqual(int(onion.sum()), 400)


if __name__ == "__main__":
    unittest.main()
