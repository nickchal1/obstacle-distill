import torch
from torchmetrics.detection import MeanAveragePrecision

from obstacledistill.boxes import box_iou
from obstacledistill.detections import Detections


def _restrict(d: Detections, classes: list[int]) -> Detections:
    return d.filter(torch.isin(d.labels, torch.tensor(classes, dtype=torch.long)))


def precision_recall(
    preds: dict[str, Detections], gts: dict[str, Detections], conf: float, iou: float = 0.5
) -> tuple[float, float]:
    tp = fp = n_gt = 0
    for name, gt in gts.items():
        pred = preds.get(name, Detections.empty())
        pred = pred.filter(pred.scores >= conf)
        n_gt += len(gt.labels)
        order = pred.scores.argsort(descending=True)
        matched = torch.zeros(len(gt.labels), dtype=torch.bool)
        ious = box_iou(pred.boxes, gt.boxes) if len(gt.labels) and len(pred.labels) else None
        for i in order.tolist():
            if ious is None:
                fp += 1
                continue
            cand = ious[i].clone()
            cand[(gt.labels != pred.labels[i]) | matched] = -1
            j = int(cand.argmax())
            if cand[j] >= iou:
                matched[j] = True
                tp += 1
            else:
                fp += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / n_gt if n_gt else 0.0
    return precision, recall


def evaluate(
    preds: dict[str, Detections],
    gts: dict[str, Detections],
    classes: list[int],
    class_names: list[str],
    conf: float = 0.25,
) -> dict:
    gts = {k: _restrict(v, classes) for k, v in gts.items()}
    preds = {k: _restrict(v, classes) for k, v in preds.items()}
    names = list(gts)
    p_list = [
        {"boxes": preds.get(n, Detections.empty()).boxes, "scores": preds.get(n, Detections.empty()).scores,
         "labels": preds.get(n, Detections.empty()).labels}
        for n in names
    ]
    g_list = [{"boxes": gts[n].boxes, "labels": gts[n].labels} for n in names]

    m_all = MeanAveragePrecision(box_format="xyxy", iou_type="bbox", class_metrics=True, backend="pycocotools")
    m_all.update(p_list, g_list)
    r_all = m_all.compute()
    m_50 = MeanAveragePrecision(box_format="xyxy", iou_type="bbox", class_metrics=True, iou_thresholds=[0.5],
                                backend="pycocotools")
    m_50.update(p_list, g_list)
    r_50 = m_50.compute()

    precision, recall = precision_recall(preds, gts, conf)
    per_class = {}
    present = r_all["classes"].flatten().tolist()
    ap = r_all["map_per_class"].flatten().tolist()
    ap50 = r_50["map_per_class"].flatten().tolist()
    for c in classes:
        if c in present:
            k = present.index(c)
            per_class[class_names[c]] = {"mAP50": ap50[k], "mAP50_95": ap[k]}
    return {
        "mAP50": float(r_50["map"]),
        "mAP50_95": float(r_all["map"]),
        "precision": precision,
        "recall": recall,
        "per_class": per_class,
        "n_images": len(names),
        "n_gt": int(sum(len(g.labels) for g in gts.values())),
    }
