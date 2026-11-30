import numpy as np

from ai_validation.frame_checks import decide, uncertain_share
from ai_validation.safety import Hazard
from ai_validation.vision_quality import FrameQuality
from ai_validation.weed_targeting import TargetingResult

GOOD = FrameQuality(brightness=120, shadow_ratio=0.05, highlight_ratio=0.01, blur_score=500)
EMPTY = np.zeros((4, 4), bool)
CLEAR = TargetingResult([], EMPTY, EMPTY)


def test_clean_frame_is_go():
    assert decide(GOOD, 0.0, CLEAR, 0.5, []).state == "GO"


def test_hazard_stops_even_on_a_good_frame():
    hazard = Hazard("person", 0.9, (0, 0, 10, 10))
    decision = decide(GOOD, 0.0, CLEAR, 0.5, [hazard])
    assert decision.state == "STOP" and "person" in decision.text


def test_each_doubt_holds():
    blurred = FrameQuality(120, 0.05, 0.01, blur_score=10)
    sunlit = FrameQuality(200, 0.0, highlight_ratio=0.3, blur_score=500)
    dense = TargetingResult([], EMPTY, EMPTY, "vegetation_too_dense")
    assert decide(blurred, 0, CLEAR, None, []).reasons == ["blurred"]
    assert decide(sunlit, 0, CLEAR, None, []).reasons == ["harsh sunlight"]
    assert decide(GOOD, 0, CLEAR, 1.4, []).reasons == ["unfamiliar scene"]
    assert decide(GOOD, 0.6, CLEAR, None, []).state == "HOLD"
    assert decide(GOOD, 0, dense, None, []).reasons == ["vegetation too dense"]


def test_uncertain_share_counts_only_green_pixels():
    frame = np.zeros((20, 20, 3), np.uint8)
    frame[:, :10] = (0, 200, 0)  # green half
    probabilities = np.full((3, 20, 20), 1 / 3, np.float32)
    probabilities[:, :, 10:] = (0.1, 0.1, 0.8)[0]  # irrelevant: soil half is ignored
    assert uncertain_share(frame, probabilities, 0.5) == 1.0
    probabilities[2, :, :10] = 0.9
    assert uncertain_share(frame, probabilities, 0.5) == 0.0


def test_borderline_scene_holds_only_inside_the_margin():
    from ai_validation.frame_checks import CheckLimits

    limits = CheckLimits(max_go_unfamiliarity=1 / 1.15)
    assert decide(GOOD, 0, CLEAR, 0.80, [], limits).state == "GO"
    assert decide(GOOD, 0, CLEAR, 0.95, [], limits).reasons == ["borderline scene"]
    assert decide(GOOD, 0, CLEAR, 1.20, [], limits).reasons == ["unfamiliar scene"]
