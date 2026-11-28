import pytest
import torch
import torchvision

from obstacledistill.boxes import box_iou


def test_identical_boxes():
    a = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    assert box_iou(a, a).item() == pytest.approx(1.0)


def test_disjoint_boxes():
    a = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    b = torch.tensor([[20.0, 20.0, 30.0, 30.0]])
    assert box_iou(a, b).item() == pytest.approx(0.0)


def test_touching_edges_is_zero():
    a = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    b = torch.tensor([[10.0, 0.0, 20.0, 10.0]])
    assert box_iou(a, b).item() == pytest.approx(0.0)


def test_half_overlap():
    a = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    b = torch.tensor([[5.0, 0.0, 15.0, 10.0]])
    assert box_iou(a, b).item() == pytest.approx(50 / 150)


def test_contained_box():
    a = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    b = torch.tensor([[2.0, 2.0, 4.0, 4.0]])
    assert box_iou(a, b).item() == pytest.approx(4 / 100)


def test_pairwise_shape():
    a = torch.rand(3, 2) * 50
    a = torch.cat([a, a + torch.rand(3, 2) * 50 + 1], dim=1)
    b = torch.rand(5, 2) * 50
    b = torch.cat([b, b + torch.rand(5, 2) * 50 + 1], dim=1)
    assert box_iou(a, b).shape == (3, 5)


def test_matches_torchvision():
    torch.manual_seed(0)
    xy = torch.rand(40, 2) * 100
    wh = torch.rand(40, 2) * 60 + 1
    boxes = torch.cat([xy, xy + wh], dim=1)
    a, b = boxes[:15], boxes[15:]
    assert torch.allclose(box_iou(a, b), torchvision.ops.box_iou(a, b), atol=1e-6)
