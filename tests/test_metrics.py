import pytest
import torch

from obstacledistill.boxes import xyxy_to_yolo, yolo_to_xyxy
from obstacledistill.detections import Detections
from obstacledistill.metrics import evaluate, precision_recall


def _gt():
    return {
        "a": Detections(torch.tensor([[10.0, 10.0, 50.0, 50.0], [100.0, 100.0, 150.0, 200.0]]), torch.ones(2),
                        torch.tensor([0, 1])),
        "b": Detections(torch.tensor([[0.0, 0.0, 30.0, 30.0]]), torch.ones(1), torch.tensor([0])),
    }


def test_perfect_predictions_score_one():
    gt = _gt()
    preds = {k: Detections(v.boxes, torch.full((len(v.labels),), 0.9), v.labels) for k, v in gt.items()}
    r = evaluate(preds, gt, [0, 1], ["car", "pedestrian"])
    assert r["mAP50"] == pytest.approx(1.0)
    assert r["mAP50_95"] == pytest.approx(1.0)
    assert r["precision"] == pytest.approx(1.0)
    assert r["recall"] == pytest.approx(1.0)


def test_wrong_class_is_false_positive():
    gt = _gt()
    preds = {k: Detections(v.boxes, torch.full((len(v.labels),), 0.9), 1 - v.labels) for k, v in gt.items()}
    p, r = precision_recall(preds, gt, conf=0.25)
    assert p == 0.0 and r == 0.0


def test_one_gt_matched_once():
    gt = {"a": Detections(torch.tensor([[0.0, 0.0, 10.0, 10.0]]), torch.ones(1), torch.tensor([0]))}
    preds = {"a": Detections(torch.tensor([[0.0, 0.0, 10.0, 10.0]] * 2), torch.tensor([0.9, 0.8]),
                             torch.tensor([0, 0]))}
    p, r = precision_recall(preds, gt, conf=0.25)
    assert p == pytest.approx(0.5) and r == pytest.approx(1.0)


def test_conf_threshold_drops_low_scores():
    gt = _gt()
    preds = {k: Detections(v.boxes, torch.full((len(v.labels),), 0.1), v.labels) for k, v in gt.items()}
    p, r = precision_recall(preds, gt, conf=0.25)
    assert r == 0.0


def test_yolo_roundtrip():
    b = torch.tensor([[10.0, 20.0, 110.0, 220.0]])
    assert torch.allclose(yolo_to_xyxy(xyxy_to_yolo(b, 1280, 720), 1280, 720), b)
    assert torch.allclose(xyxy_to_yolo(b, 1280, 720), torch.tensor([[60 / 1280, 120 / 720, 100 / 1280, 200 / 720]]))
