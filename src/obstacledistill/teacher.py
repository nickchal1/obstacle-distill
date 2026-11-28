import torch
import torchvision
from PIL import Image
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from obstacledistill.detections import Detections


class GroundingDinoTeacher:
    def __init__(self, model_id: str, prompt_set: list[list[str]], device: str, fp16: bool = False):
        self.device = torch.device(device)
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.device).eval()
        self.fp16 = fp16 and self.device.type == "cuda"
        self.prompt, self.class_token_ids = self._build_prompt(prompt_set)

    def _build_prompt(self, prompt_set: list[list[str]]) -> tuple[str, list[list[int]]]:
        text, spans = "", []
        for cls, phrases in enumerate(prompt_set):
            for phrase in phrases:
                start = len(text)
                text += phrase.lower()
                spans.append((cls, start, len(text)))
                text += " . "
        text = text.strip()
        enc = self.processor.tokenizer(text, return_offsets_mapping=True)
        class_token_ids: list[list[int]] = [[] for _ in prompt_set]
        for tok_idx, (s, e) in enumerate(enc["offset_mapping"]):
            if e <= s:
                continue
            for cls, start, end in spans:
                if s >= start and e <= end:
                    class_token_ids[cls].append(tok_idx)
        if any(not ids for ids in class_token_ids):
            raise ValueError(f"a class has no tokens in prompt {text!r}")
        return text, class_token_ids

    @torch.inference_mode()
    def predict(
        self,
        images: list[Image.Image],
        score_threshold: float = 0.05,
        nms_iou: float = 0.7,
        agnostic_iou: float = 0.9,
        max_det: int = 100,
    ) -> list[Detections]:
        inputs = self.processor(images=images, text=[self.prompt] * len(images), return_tensors="pt").to(self.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.fp16):
            outputs = self.model(**inputs)
        probs = outputs.logits.float().sigmoid()
        class_scores = torch.stack([probs[..., ids].max(dim=-1).values for ids in self.class_token_ids], dim=-1)
        scores, labels = class_scores.max(dim=-1)
        cx, cy, w, h = outputs.pred_boxes.float().unbind(-1)
        rel = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1).clamp(0, 1)

        results = []
        for i, img in enumerate(images):
            W, H = img.size
            boxes = rel[i] * torch.tensor([W, H, W, H], device=rel.device)
            keep = scores[i] >= score_threshold
            b, s, l = boxes[keep], scores[i][keep], labels[i][keep]
            valid = (b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])
            b, s, l = b[valid], s[valid], l[valid]
            keep = torchvision.ops.batched_nms(b, s, l, nms_iou)
            b, s, l = b[keep], s[keep], l[keep]
            keep = torchvision.ops.nms(b, s, agnostic_iou)[:max_det]
            results.append(Detections(b[keep].cpu(), s[keep].cpu(), l[keep].cpu()))
        return results
