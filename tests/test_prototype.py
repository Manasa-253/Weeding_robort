import unittest

try:
    import numpy as np

    from ai_validation.extraction_controller import ControllerConfig, DryRunController
    from ai_validation.weed_targeting import (
        TargetingResult,
        WeedPolicy,
        find_weed_targets,
    )
except ImportError:
    np = None


def scene(height=400, width=800):
    p = np.zeros((3, height, width), np.float32)
    p[0] = 1
    return p


def paint(p, channel, y0, y1, x0, x1, value=0.95):
    p[:, y0:y1, x0:x1] = (1 - value) / 2
    p[channel, y0:y1, x0:x1] = value


@unittest.skipIf(np is None, "AI dependencies are not installed")
class WeedTargetingTests(unittest.TestCase):
    def test_bare_soil_produces_no_target(self):
        self.assertEqual(find_weed_targets(scene()).targets, [])

    def test_crop_alone_produces_no_target(self):
        p = scene()
        paint(p, 1, 250, 300, 100, 150)
        self.assertEqual(find_weed_targets(p).targets, [])

    def test_isolated_weed_is_targeted_in_its_zone(self):
        p = scene()
        paint(p, 2, 250, 290, 450, 490)
        (target,) = find_weed_targets(p).targets
        self.assertEqual(target.zone_index, 2)
        self.assertTrue(450 <= target.x < 490 and 250 <= target.y < 290)

    def test_weed_inside_crop_guard_is_not_targeted(self):
        p = scene()
        paint(p, 2, 250, 270, 450, 470)
        paint(p, 1, 250, 270, 480, 490)
        self.assertEqual(find_weed_targets(p).targets, [])

    def test_weed_above_working_region_is_ignored(self):
        p = scene()
        paint(p, 2, 10, 60, 450, 490)
        self.assertEqual(find_weed_targets(p).targets, [])

    def test_low_confidence_weed_is_ignored(self):
        p = scene()
        paint(p, 2, 250, 290, 450, 490, value=0.65)
        self.assertEqual(find_weed_targets(p).targets, [])

    def test_weak_crop_evidence_still_protects(self):
        p = scene()
        paint(p, 2, 250, 270, 450, 470)
        paint(p, 1, 250, 270, 475, 485, value=0.30)
        self.assertEqual(find_weed_targets(p).targets, [])

    def test_invalid_prediction_holds(self):
        p = scene()
        p[0, 0, 0] = np.nan
        self.assertEqual(find_weed_targets(p).hold_reason, "invalid_prediction")

    def test_dense_vegetation_holds(self):
        p = scene()
        paint(p, 2, 0, 400, 0, 800)
        result = find_weed_targets(p)
        self.assertEqual((result.targets, result.hold_reason), ([], "vegetation_too_dense"))

    def test_fixed_tool_ignores_weed_out_of_lateral_reach(self):
        p = scene()
        paint(p, 2, 250, 290, 410, 450)
        self.assertEqual(len(find_weed_targets(p).targets), 1)
        self.assertEqual(find_weed_targets(p, WeedPolicy(lateral_reach_px=30)).targets, [])

    def test_edge_guard_refuses_weed_beside_any_frame_edge(self):
        policy = WeedPolicy(protect_frame_edges=True, working_roi_top=0.0)
        for box in ((200, 230, 0, 20), (200, 230, 780, 800), (0, 20, 400, 440), (380, 400, 400, 440)):
            p = scene()
            paint(p, 2, *box)
            self.assertEqual(find_weed_targets(p, policy).targets, [], box)
            off = WeedPolicy(protect_frame_edges=False, working_roi_top=0.0)
            self.assertEqual(len(find_weed_targets(p, off).targets), 1, box)

    def test_edge_guard_keeps_central_targets_and_clearance(self):
        p = scene()
        paint(p, 2, 250, 290, 450, 490)
        (a,) = find_weed_targets(p, WeedPolicy(protect_frame_edges=False)).targets
        (b,) = find_weed_targets(p, WeedPolicy(protect_frame_edges=True)).targets
        self.assertEqual((a.x, a.y), (b.x, b.y))
        self.assertAlmostEqual(b.crop_clearance_px, 400 - b.y, delta=3)

    def test_edge_guard_trims_large_weed_touching_edge(self):
        p = scene()
        paint(p, 2, 200, 300, 0, 120)
        (t,) = find_weed_targets(p, WeedPolicy(protect_frame_edges=True)).targets
        self.assertGreater(t.x, WeedPolicy().guard_px)

    def test_clearance_always_exceeds_guard(self):
        rng = np.random.default_rng(0)
        for _ in range(10):
            p = scene()
            for _ in range(25):
                y, x = rng.integers(0, 360), rng.integers(0, 760)
                paint(p, int(rng.integers(1, 3)), y, y + 30, x, x + 30)
            for target in find_weed_targets(p).targets:
                self.assertGreater(target.crop_clearance_px, WeedPolicy().guard_px)


@unittest.skipIf(np is None, "AI dependencies are not installed")
class ControllerTests(unittest.TestCase):
    def result(self):
        p = scene()
        paint(p, 2, 250, 290, 450, 490)
        return find_weed_targets(p)

    def test_event_fires_once_after_delay(self):
        c = DryRunController(ControllerConfig())
        first = c.step(0.0, 0.0, 120, self.result(), 400)
        self.assertEqual(len(first["queued"]), 1)
        self.assertEqual(c.step(0.1, 0.0, 120, self.result(), 400)["queued"], [])
        due = first["queued"][0]["fire_at"]
        empty = TargetingResult([], None, None)
        self.assertEqual(len(c.step(due + 0.01, due, 120, empty, 400)["fired"]), 1)
        self.assertEqual(c.step(due + 0.02, due, 120, empty, 400)["fired"], [])

    def check_fault(self, reason, *args):
        c = DryRunController()
        c.step(0.0, 0.0, 120, self.result(), 400)
        out = c.step(*args)
        self.assertEqual((out["stop"], out["cancelled"], c.queue), (reason, 1, []))

    def test_camera_loss_cancels_queue(self):
        self.check_fault("camera_lost", 0.1, None, None, None)

    def test_stale_frame_cancels_queue(self):
        self.check_fault("stale_frame", 1.0, 0.0, 120, self.result(), 400)

    def test_dark_frame_cancels_queue(self):
        self.check_fault("unusable_exposure", 0.1, 0.1, 5, self.result(), 400)

    def test_targeting_hold_cancels_queue(self):
        held = TargetingResult([], None, None, "vegetation_too_dense")
        self.check_fault("vegetation_too_dense", 0.1, 0.1, 120, held, 400)

    def test_poll_fires_between_frames_and_watchdog_cancels(self):
        c = DryRunController(ControllerConfig(tool_offset_mm=0, speed_mm_s=1000))
        c.step(0.0, 0.0, 120, self.result(), 400)
        self.assertEqual(len(c.poll(0.1)["fired"]), 1)
        c = DryRunController()
        c.step(0.0, 0.0, 120, self.result(), 400)
        out = c.poll(1.0)
        self.assertEqual((out["stop"], out["cancelled"]), ("stale_frame", 1))

    def test_poll_before_any_frame_is_stopped(self):
        self.assertEqual(DryRunController().poll(0.0)["stop"], "stale_frame")

    def test_zero_speed_is_rejected(self):
        with self.assertRaises(ValueError):
            DryRunController(ControllerConfig(speed_mm_s=0))


if __name__ == "__main__":
    unittest.main()
