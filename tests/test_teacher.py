import os
from pathlib import Path

import pytest
import torch
import ultralytics
from PIL import Image
from transformers import AutoProcessor

from obstacledistill.classes import PROMPT_SETS
from obstacledistill.teacher import GroundingDinoTeacher

MODEL_ID = "IDEA-Research/grounding-dino-tiny"
BUS = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"


@pytest.fixture(scope="module")
def bare_teacher():
    t = object.__new__(GroundingDinoTeacher)
    t.processor = AutoProcessor.from_pretrained(MODEL_ID)
    return t


@pytest.mark.parametrize("set_name", sorted(PROMPT_SETS))
def test_prompt_token_spans(bare_teacher, set_name):
    prompt_set = PROMPT_SETS[set_name]
    text, ids = bare_teacher._build_prompt(prompt_set)
    assert text.endswith(".")
    assert len(ids) == len(prompt_set)
    assert all(ids)
    flat = [i for cls in ids for i in cls]
    assert len(flat) == len(set(flat))
    input_ids = bare_teacher.processor.tokenizer(text)["input_ids"]
    for cls, phrases in enumerate(prompt_set):
        decoded = bare_teacher.processor.tokenizer.decode([input_ids[i] for i in ids[cls]])
        assert decoded.split() == " ".join(p.lower() for p in phrases).split()


def test_prompt_rejects_empty_phrase(bare_teacher):
    with pytest.raises(ValueError):
        bare_teacher._build_prompt([["car"], [""]])


@pytest.mark.skipif(os.environ.get("OD_SLOW") != "1", reason="set OD_SLOW=1 to run the real Grounding DINO model")
def test_real_predict_on_bus():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    teacher = GroundingDinoTeacher(MODEL_ID, PROMPT_SETS["basic"], device)
    img = Image.open(BUS).convert("RGB")
    (det,) = teacher.predict([img], score_threshold=0.2)
    W, H = img.size
    assert len(det.labels) > 0
    assert (det.boxes[:, 0] >= 0).all() and (det.boxes[:, 2] <= W).all()
    assert (det.boxes[:, 1] >= 0).all() and (det.boxes[:, 3] <= H).all()
    assert (det.boxes[:, 2] > det.boxes[:, 0]).all() and (det.boxes[:, 3] > det.boxes[:, 1]).all()
    assert ((det.scores >= 0.2) & (det.scores <= 1)).all()
    assert torch.all(det.scores[:-1] >= det.scores[1:])
    assert ((det.labels >= 0) & (det.labels < 3)).all()
    assert (det.labels == 1).sum() >= 1


def test_cross_class_duplicates_removed():
    import torch
    from types import SimpleNamespace

    from obstacledistill.teacher import GroundingDinoTeacher
    from PIL import Image

    t = object.__new__(GroundingDinoTeacher)
    t.device = torch.device("cpu")
    t.fp16 = False
    t.prompt = "car . pedestrian . cyclist"
    t.class_token_ids = [[1], [3], [5]]
    logits = torch.full((1, 3, 256), -10.0)
    logits[0, 0, 3] = 2.0
    logits[0, 1, 5] = 1.5
    logits[0, 2, 1] = 1.0
    boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.4], [0.5, 0.5, 0.2, 0.4], [0.2, 0.2, 0.1, 0.1]]])
    t.processor = lambda **kw: SimpleNamespace(to=lambda d: {})
    t.model = lambda **kw: SimpleNamespace(logits=logits, pred_boxes=boxes)
    d = t.predict([Image.new("RGB", (100, 100))], score_threshold=0.05)[0]
    assert d.labels.tolist() == [1, 0]
