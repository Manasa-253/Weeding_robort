import random
import unittest

try:
    import numpy as np

    from ai_validation.weed_targeting import WeedPolicy
    from scripts.evaluate_crop_weed import new_totals, score_protection, score_targets
    from scripts.field_changes import MILD, STRONG, random_change
    from scripts.prepare_leek import IGNORE, draft_mask, quality
    from scripts.train_crop_weed import BLOCKS
except ImportError:
    np = None


@unittest.skipIf(np is None, "AI dependencies are not installed")
class EvaluationTests(unittest.TestCase):
    def labels(self):
        lab = np.zeros((400, 800), np.uint8)
        lab[300:340, 100:140] = 2
        lab[300:340, 700:710] = 1
        return lab

    def score(self, points):
        totals = new_totals()
        score_targets(totals, points, self.labels(), WeedPolicy())
        return totals

    def test_target_on_weed_counts_as_hit_zone(self):
        t = self.score([(120.0, 320.0)])
        self.assertEqual((t["on_weed"], t["tool_on_crop"], t["weed_zones"], t["weed_zones_hit"]), (1, 0, 1, 1))

    def test_target_on_crop_is_unsafe(self):
        t = self.score([(705.0, 320.0)])
        self.assertEqual((t["tool_on_crop"], t["within_guard"], t["on_weed"], t["on_soil"]), (1, 1, 0, 0))

    def test_target_near_crop_is_within_guard_but_not_contact(self):
        t = self.score([(680.0, 320.0)])
        self.assertEqual((t["tool_on_crop"], t["within_guard"], t["on_soil"]), (0, 1, 1))

    def test_missed_weed_zone_is_counted(self):
        t = self.score([])
        self.assertEqual((t["weed_zones"], t["weed_zones_hit"]), (1, 0))

    def test_protection_counts_open_crop_and_blocked_ground(self):
        for protected, opened, blocked in ((False, "all", 0), (True, 0, "all")):
            t = new_totals()
            score_protection(t, np.full((400, 800), protected), self.labels(), WeedPolicy())
            self.assertGreater(t["crop_points"], 0)
            self.assertEqual(t["crop_points_open"], t["crop_points"] if opened == "all" else 0)
            self.assertEqual(t["free_points_blocked"], t["free_points"] if blocked == "all" else 0)

    def test_changes_keep_shape_and_type(self):
        frame = np.random.default_rng(0).integers(0, 255, (120, 200, 3)).astype(np.uint8)
        for out in [random_change(frame, random.Random(i)) for i in range(20)] + [
            f(frame) for f in {**MILD, **STRONG}.values()
        ]:
            self.assertEqual((out.shape, out.dtype), (frame.shape, np.uint8))

    def test_leek_draft_separates_crop_weed_and_border(self):
        frame = np.full((384, 1024, 3), (90, 100, 110), np.uint8)
        frame[150:170, 300:420] = (60, 160, 70)   # leek inside its box
        frame[250:270, 600:640] = (60, 160, 70)   # plant away from every box
        frame[200:260, 0:40] = (60, 160, 70)      # touches the frame edge
        boxes = [("leek", 290, 140, 430, 180), ("stem_leek", 290, 140, 320, 180)]
        lab = draft_mask(frame, boxes)
        self.assertEqual((lab[160, 360], lab[260, 620], lab[230, 10]), (1, 2, IGNORE))
        self.assertGreater(quality(lab, boxes)[0], 0.99)
        inner = draft_mask(frame, boxes, enclosed_rig=True)
        self.assertEqual(inner[260, 620], 2)

    def test_folds_never_overlap_and_cover_everything(self):
        import json
        import tempfile
        from pathlib import Path

        from scripts.train_crop_weed import fold_ids
        with tempfile.TemporaryDirectory() as folder:
            root, ids = Path(folder), [f"i{k:02d}" for k in range(20)]
            (root / "order.json").write_text(json.dumps([{"id": i} for i in ids]))
            tested = []
            for fold in range(BLOCKS):
                s = fold_ids(root, fold)
                self.assertFalse(set(s["train"]) & set(s["test"]) or set(s["val"]) & set(s["test"])
                                 or set(s["train"]) & set(s["val"]))
                self.assertTrue(all(type(i) is str for v in s.values() for i in v))
                tested += s["test"]
            self.assertEqual(sorted(tested), ids)


if __name__ == "__main__":
    unittest.main()
