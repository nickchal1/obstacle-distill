import torch
from PIL import Image
from ultralytics import YOLO

from obstacledistill.classes import NAME_TO_CLASS
from obstacledistill.detections import Detections


class YoloStudent:
    def __init__(self, weights: str, device: str, imgsz: int = 640):
        self.model = YOLO(weights)
        self.device = device
        self.imgsz = imgsz
        names = self.model.names
        self.class_map = {i: NAME_TO_CLASS[n] for i, n in names.items() if n in NAME_TO_CLASS}
        self.supported = sorted(set(self.class_map.values()))

    def predict(self, images: list[Image.Image], conf: float = 0.001, iou: float = 0.7, max_det: int = 100) -> list[Detections]:
        results = self.model.predict(
            images, imgsz=self.imgsz, conf=conf, iou=iou, max_det=300, device=self.device, verbose=False
        )
        out = []
        for r in results:
            cls = r.boxes.cls.long().cpu()
            mapped = torch.tensor([self.class_map.get(int(c), -1) for c in cls], dtype=torch.long)
            keep = mapped >= 0
            d = Detections(r.boxes.xyxy.cpu()[keep], r.boxes.conf.cpu()[keep], mapped[keep])
            order = d.scores.argsort(descending=True)[:max_det]
            out.append(d.filter(order))
        return out
