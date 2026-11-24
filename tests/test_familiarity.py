import unittest

try:
    import numpy as np
    import torch

    from ai_validation import familiarity as fam
    from ai_validation.segmentation import CropWeedNet, Segmenter
    from ai_validation.weed_targeting import TargetingResult, WeedTarget
except ImportError:
    np = None


def make_segmenter(seed=0):
    torch.manual_seed(seed)
    segmenter = Segmenter.__new__(Segmenter)
    segmenter.device, segmenter.meta = "cpu", {}
    segmenter.model = CropWeedNet().eval()
    return segmenter


def soil(seed):
    return np.random.default_rng(seed).integers(90, 130, (320, 1216, 3)).astype(np.uint8)


@unittest.skipIf(np is None, "AI dependencies are not installed")
class FamiliarityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.segmenter = make_segmenter()
        cls.state = fam.build_state(cls.segmenter, [soil(1), soil(2)], [soil(3)])
        cls.check = fam.FamiliarityCheck(cls.segmenter, cls.state)
        cls.result = TargetingResult(
            [WeedTarget(0, 10.0, 10.0, 0.9, 200, 50.0)], None, None
        )

    def run_frame(self, frame, result=None):
        self.segmenter.predict(frame)
        return self.check.apply(result or self.result)

    def test_similar_frame_keeps_targets(self):
        after, score = self.run_frame(soil(4))
        self.assertLessEqual(score, 1)
        self.assertEqual((len(after.targets), after.hold_reason), (1, None))

    def test_different_frame_drops_targets_and_holds(self):
        stripes = np.zeros((320, 1216, 3), np.uint8)
        stripes[:, ::16] = 255
        after, score = self.run_frame(stripes)
        self.assertGreater(score, 1)
        self.assertEqual((after.targets, after.hold_reason), ([], "unfamiliar_scene"))

    def test_existing_hold_reason_is_kept(self):
        held = TargetingResult([], None, None, "vegetation_too_dense")
        after, _ = self.run_frame(np.zeros((320, 1216, 3), np.uint8), held)
        self.assertEqual(after.hold_reason, "vegetation_too_dense")

    def test_frame_smaller_than_a_tile_is_unfamiliar(self):
        after, score = self.run_frame(soil(5)[:96])
        self.assertEqual((score, after.targets), (float("inf"), []))

    def test_non_finite_features_are_unfamiliar(self):
        self.segmenter.predict(soil(6))
        self.check.tap.maps[0] = self.check.tap.maps[0] * float("nan")
        self.assertEqual(self.check.score(), float("inf"))

    def test_file_for_another_model_is_refused(self):
        with self.assertRaises(ValueError):
            fam.FamiliarityCheck(make_segmenter(seed=9), self.state)

    def test_bad_limit_is_refused(self):
        for limit in (0.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                fam.FamiliarityCheck(self.segmenter, {**self.state, "limit": limit})

    def test_distances_match_brute_force(self):
        rng = np.random.default_rng(0)
        a, b = rng.normal(size=(4, 7)).astype(np.float32), rng.normal(size=(9, 7)).astype(np.float32)
        brute = np.sort(np.sqrt(((a[:, None] - b[None]) ** 2).mean(2)), axis=1)[:, 2]
        np.testing.assert_allclose(fam.tile_distances(a, b), brute, rtol=1e-5)

    def test_build_requires_validation_frames(self):
        with self.assertRaises(ValueError):
            fam.build_state(self.segmenter, [soil(1)], [])


if __name__ == "__main__":
    unittest.main()
