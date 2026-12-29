import json

import cv2
import numpy as np
import pytest

from scripts import field_kit, field_label as fl


def picture(seed):
    """Brown soil whose texture differs by seed, with two green plants."""
    rng = np.random.default_rng(seed)
    coarse = rng.integers(0, 50, (12, 20, 1)).astype(np.uint8)
    soil = cv2.resize(coarse, (1000, 600), interpolation=cv2.INTER_CUBIC)[..., None]
    frame = np.clip(np.array([70, 90, 120]) + soil.astype(int), 0, 255).astype(np.uint8)
    frame[100:160, 100:160] = (30, 170, 40)
    frame[300:360, 600:660] = (30, 170, 40)
    return frame


def make_session(root, row, seeds, field=""):
    field_kit.main(["--root", str(root), "new", "--row", row, "--date", "2026-12-30", "--field", field])
    folder = root / f"2026-12-30_{row}"
    (folder / "labels").mkdir()
    done = set()
    for seed in seeds:
        path = folder / "images" / f"{folder.name}_{seed:04d}.png"
        cv2.imwrite(str(path), picture(seed))
        canvas = fl.Canvas(fl.load_frame(path))
        canvas.fill((130, 130))
        canvas.value = fl.WEED
        canvas.fill((630, 330))
        cv2.imwrite(str(fl.label_path(folder, path)), canvas.mask)
        done.add(path.stem)
    fl.write_done(folder, done)
    return folder


def run(root, *args):
    return fl.main(["--root", str(root), *map(str, args)])


def test_green_starts_undecided_and_only_a_person_names_it():
    canvas = fl.Canvas(picture(1))
    assert canvas.mask[130, 130] == fl.UNDECIDED and canvas.mask[500, 300] == fl.SOIL
    assert not np.isin(canvas.mask, (fl.ONION, fl.WEED)).any()
    canvas.fill((130, 130))
    assert canvas.mask[130, 130] == fl.ONION and canvas.mask[330, 630] == fl.UNDECIDED
    canvas.undo()
    assert canvas.mask[130, 130] == fl.UNDECIDED


def test_brush_respects_green_only_mode_and_zoom_keeps_position():
    canvas = fl.Canvas(picture(1))
    canvas.brush, canvas.green_only = 12, True
    canvas.stroke((90, 130), (110, 130))
    assert canvas.mask[130, 110] == fl.ONION and canvas.mask[130, 90] == fl.SOIL
    canvas.green_only = False
    canvas.stroke((90, 130), (90, 130))
    assert canvas.mask[130, 90] == fl.ONION
    before = canvas.to_image(640, 400)
    canvas.zoom_at(640, 400, 4)
    assert np.abs(np.subtract(before, canvas.to_image(640, 400))).max() <= 1
    assert canvas.draw().shape == (fl.VIEW[1], fl.VIEW[0], 3)


def test_split_is_final_and_keeps_a_row_together(tmp_path):
    for row in ("row1", "row2", "row3"):
        make_session(tmp_path, row, [])
    run(tmp_path, "split", "--train", "2026-12-30_row1", "--test", "2026-12-30_row3")
    with pytest.raises(SystemExit, match="already test"):
        run(tmp_path, "split", "--train", "2026-12-30_row3")
    field_kit.main(["--root", str(tmp_path), "new", "--row", "row3", "--date", "2026-12-31"])
    with pytest.raises(SystemExit, match="same plants"):
        run(tmp_path, "split", "--train", "2026-12-31_row3")
    assert "2026-12-31_row3" not in json.loads((tmp_path / "splits.json").read_text())


def test_build_writes_a_dataset_train_onion_can_read(tmp_path):
    root, out = tmp_path / "field", tmp_path / "onion" / "field"
    for k, row in enumerate(("row1", "row2", "row3")):
        make_session(root, row, [10 * k + 1, 10 * k + 2])
    with pytest.raises(SystemExit, match="No finished images"):
        run(root, "build", "--out", out)
    run(root, "split", "--train", "2026-12-30_row1", "--val", "2026-12-30_row2", "--test", "2026-12-30_row3")
    assert run(root, "build", "--out", out) == 0
    from types import SimpleNamespace
    from scripts.train_onion import sources

    data = sources(SimpleNamespace(data=out.parent, only=None, lincoln=False))["field"]
    assert [len(data[s]) for s in fl.SPLITS] == [2, 2, 2]
    _, labels = data["test"][0]
    assert set(np.unique(labels)) == {fl.SOIL, fl.ONION, fl.WEED, fl.UNSURE}
    with pytest.raises(SystemExit, match="overwrite"):
        run(root, "build", "--out", out)


def test_build_refuses_the_same_picture_in_two_splits(tmp_path):
    for row, seed in (("row1", 1), ("row2", 2), ("row3", 1)):
        make_session(tmp_path, row, [seed])
    run(tmp_path, "split", "--train", "2026-12-30_row1", "--val", "2026-12-30_row2", "--test", "2026-12-30_row3")
    with pytest.raises(SystemExit, match="same picture"):
        run(tmp_path, "build", "--out", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_unpainted_faint_green_is_not_taught_as_soil_but_counts_in_tests():
    frame = np.full((600, 1000, 3), (70, 90, 120), np.uint8)
    frame[200:206, 100:500] = (72, 100, 118)  # a thin dull leaf
    painted = np.zeros(frame.shape[:2], np.uint8)
    assert fl.training_mask(painted, frame)[203, 300] == fl.UNSURE
    assert fl.training_mask(painted, frame)[500, 300] == fl.SOIL
    assert fl.training_mask(painted)[203, 300] == fl.SOIL
    painted[200:206, 100:500] = fl.ONION
    assert fl.training_mask(painted, frame)[203, 300] == fl.ONION


def test_scores_leave_out_unsure_pixels():
    labels = np.array([[fl.ONION, fl.WEED, fl.WEED, fl.SOIL, fl.UNSURE]], np.uint8)
    predicted = np.array([[fl.WEED, fl.WEED, fl.SOIL, fl.SOIL, fl.WEED]], np.uint8)
    onion, weed = fl.score_image(predicted, labels)
    assert onion.tolist() == [0, 0, 1] and weed.tolist() == [1, 1, 1]
    assert fl.pixel_scores(weed) == {"iou": .3333, "precision": .5, "recall": .5}


def test_evaluate_reports_onion_hits(tmp_path, capsys):
    import torch
    from ai_validation.segmentation import CropWeedNet

    root, out = tmp_path / "field", tmp_path / "data"
    for k, row in enumerate(("row1", "row2", "row3")):
        make_session(root, row, [k + 1])
    run(root, "split", "--train", "2026-12-30_row1", "--val", "2026-12-30_row2", "--test", "2026-12-30_row3")
    run(root, "build", "--out", out)
    net = CropWeedNet()
    torch.nn.init.zeros_(net.head.weight)
    with torch.no_grad():
        net.head.bias.copy_(torch.tensor([0., 0., 5.]))  # everything is weed
    torch.save({"model": net.state_dict()}, tmp_path / "best.pt")
    run(root, "evaluate", "--model", tmp_path / "best.pt", "--data", out, "--device", "cpu",
        "--out", tmp_path / "score.json")
    result = json.loads((tmp_path / "score.json").read_text())
    assert result["all"]["images"] == result["all"]["held_images"] == 1  # vegetation too dense
    assert result["all"]["weed"]["recall"] == 1 and result["all"]["onion"]["recall"] == 0
    assert result["all"]["targets"] == 0 and "only 1 run" in capsys.readouterr().out


def test_video_frames_are_spaced_and_still_frames_skipped(tmp_path):
    folder = make_session(tmp_path, "row1", [])
    path = str(tmp_path / "run.mp4")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (1000, 600))
    for seed in (1, 1, 2):  # the rover stands still for the second interval
        for k in range(10):
            frame = picture(seed)
            frame[::8] = frame[::8] // 2  # fine detail that blur removes
            writer.write(frame if k == 4 else cv2.GaussianBlur(frame, (0, 0), 6))
    writer.release()
    field_kit.main(["--root", str(tmp_path), "video", "--session", str(folder), "--source", path, "--every", "1"])
    assert len(fl.session_images(folder)) == 2
    log = (folder / "import_log.csv").read_text()
    assert "frame 4," in log and "frame 24," in log
