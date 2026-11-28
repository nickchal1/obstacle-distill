import json
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass
class Detections:
    boxes: torch.Tensor
    scores: torch.Tensor
    labels: torch.Tensor

    @staticmethod
    def empty() -> "Detections":
        return Detections(torch.zeros(0, 4), torch.zeros(0), torch.zeros(0, dtype=torch.long))

    def to_json(self) -> dict:
        return {
            "boxes": [[round(v, 2) for v in b] for b in self.boxes.tolist()],
            "scores": [round(s, 4) for s in self.scores.tolist()],
            "labels": self.labels.tolist(),
        }

    @staticmethod
    def from_json(d: dict) -> "Detections":
        if not d["labels"]:
            return Detections.empty()
        return Detections(
            torch.tensor(d["boxes"], dtype=torch.float32),
            torch.tensor(d["scores"], dtype=torch.float32),
            torch.tensor(d["labels"], dtype=torch.long),
        )

    def filter(self, mask: torch.Tensor) -> "Detections":
        return Detections(self.boxes[mask], self.scores[mask], self.labels[mask])


def save_detections(path: Path, dets: dict[str, Detections], meta: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"meta": meta or {}, "images": {k: v.to_json() for k, v in dets.items()}}
    path.write_text(json.dumps(payload))


def load_detections(path: Path) -> dict[str, Detections]:
    payload = json.loads(Path(path).read_text())
    return {k: Detections.from_json(v) for k, v in payload["images"].items()}


def load_manifest(data_dir: Path) -> dict:
    return json.loads((Path(data_dir) / "manifest.json").read_text())


def gt_detections(manifest: dict, split: str) -> dict[str, Detections]:
    out = {}
    for name, labels in manifest["splits"][split].items():
        if labels:
            out[name] = Detections(
                torch.tensor([l[1:] for l in labels], dtype=torch.float32),
                torch.ones(len(labels)),
                torch.tensor([l[0] for l in labels], dtype=torch.long),
            )
        else:
            out[name] = Detections.empty()
    return out
