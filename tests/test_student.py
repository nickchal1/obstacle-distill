from pathlib import Path

import pytest
import ultralytics
from PIL import Image

from obstacledistill.student import YoloStudent

ROOT = Path(__file__).resolve().parents[1]
BUS = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"


@pytest.fixture(scope="module")
def student():
    return YoloStudent(str(ROOT / "yolo11n.pt"), device="cpu")


def test_supported_classes(student):
    assert student.supported == [0, 1]
    assert set(student.class_map.values()) == {0, 1}
    assert {student.model.names[k]: v for k, v in student.class_map.items()} == {"car": 0, "person": 1}


def test_drops_unmapped_classes(student):
    img = Image.open(BUS).convert("RGB")
    raw = student.model.predict(img, conf=0.25, device="cpu", verbose=False)[0]
    raw_names = {student.model.names[int(c)] for c in raw.boxes.cls}
    assert "bus" in raw_names
    (det,) = student.predict([img], conf=0.25)
    assert set(det.labels.tolist()) <= {0, 1}
    assert (det.labels == 1).sum() >= 1
    n_kept = sum(1 for c in raw.boxes.cls if int(c) in student.class_map)
    assert len(det.labels) == n_kept


def test_boxes_in_bounds_and_sorted(student):
    img = Image.open(BUS).convert("RGB")
    (det,) = student.predict([img])
    W, H = img.size
    assert (det.boxes[:, [0, 2]] >= 0).all() and (det.boxes[:, [0, 2]] <= W).all()
    assert (det.boxes[:, [1, 3]] >= 0).all() and (det.boxes[:, [1, 3]] <= H).all()
    assert (det.scores[:-1] >= det.scores[1:]).all()


def test_max_det_respected(student):
    img = Image.open(BUS).convert("RGB")
    (det,) = student.predict([img], conf=0.001, max_det=3)
    assert len(det.labels) <= 3
    dets = student.predict([img, img], conf=0.001, max_det=5)
    assert len(dets) == 2 and all(len(d.labels) <= 5 for d in dets)
