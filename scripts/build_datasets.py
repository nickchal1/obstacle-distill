import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import torch
import yaml

from obstacledistill.boxes import clip_xyxy, xyxy_to_yolo
from obstacledistill.classes import CLASSES
from obstacledistill.detections import Detections, gt_detections, load_detections, load_manifest
from obstacledistill.metrics import precision_recall


def link(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def write_label(path: Path, det: Detections, w: int, h: int, min_size: float) -> int:
    boxes = clip_xyxy(det.boxes, w, h) if len(det.labels) else det.boxes
    keep = ((boxes[:, 2] - boxes[:, 0]) >= min_size) & ((boxes[:, 3] - boxes[:, 1]) >= min_size) if len(det.labels) else None
    lines = []
    if keep is not None:
        yolo = xyxy_to_yolo(boxes[keep], w, h)
        for c, b in zip(det.labels[keep].tolist(), yolo.tolist()):
            lines.append(f"{c} " + " ".join(f"{v:.6f}" for v in b))
    path.write_text("\n".join(lines) + ("\n" if lines else ""))
    return len(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/bdd_subset"))
    ap.add_argument("--pseudo", type=Path, default=Path("preds/dino_basic/night_train.json"))
    ap.add_argument("--out", type=Path, default=Path("data/datasets"))
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.3, 0.5, 0.7])
    ap.add_argument("--min-box", type=float, default=2.0)
    args = ap.parse_args()

    manifest = load_manifest(args.data)
    sizes = manifest["sizes"]
    gt = {s: gt_detections(manifest, s) for s in ["day_train", "day_extra", "day_val", "night_train"]}
    pseudo = load_detections(args.pseudo) if args.pseudo.exists() else None
    if pseudo is None:
        print(f"no pseudo-labels at {args.pseudo}; building only supervised and oracle datasets")

    runs: dict[str, list[tuple[str, dict[str, Detections]]]] = {
        "sup_day": [("day_train", gt["day_train"])],
        "sup_day_x2": [("day_train", gt["day_train"]), ("day_extra", gt["day_extra"])],
        "oracle": [("day_train", gt["day_train"]), ("night_train", gt["night_train"])],
    }
    stats = {"runs": {}, "pseudo_quality": {}}
    if pseudo is not None:
        missing = set(gt["night_train"]) - set(pseudo)
        if missing:
            raise ValueError(f"{len(missing)} night_train images have no pseudo-label entry")
        for t in args.thresholds:
            filt = {n: d.filter(d.scores >= t) for n, d in pseudo.items()}
            runs[f"pseudo_t{round(t * 100)}"] = [("day_train", gt["day_train"]), ("night_train", filt)]
            p, r = precision_recall(filt, gt["night_train"], conf=t)
            stats["pseudo_quality"][str(t)] = {
                "precision": p,
                "recall": r,
                "n_pseudo_boxes": int(sum(len(d.labels) for d in filt.values())),
                "n_gt_boxes": int(sum(len(d.labels) for d in gt["night_train"].values())),
            }
            print(f"pseudo t={t}: precision={p:.3f} recall={r:.3f} vs night_train GT")

    for run, parts in runs.items():
        root = args.out / run
        if root.exists():
            shutil.rmtree(root)
        counts: Counter = Counter()
        n_imgs = 0
        for sub, sources in [("train", parts), ("val", [("day_val", gt["day_val"])])]:
            img_dir, lab_dir = root / "images" / sub, root / "labels" / sub
            img_dir.mkdir(parents=True)
            lab_dir.mkdir(parents=True)
            for split, dets in sources:
                for name, det in dets.items():
                    link(args.data / "images" / split / name, img_dir / name)
                    w, h = sizes[name]
                    write_label(lab_dir / f"{Path(name).stem}.txt", det, w, h, args.min_box)
                    if sub == "train":
                        n_imgs += 1
                        counts.update(CLASSES[c] for c in det.labels.tolist())
        cfg = {"path": str(root.resolve()), "train": "images/train", "val": "images/val",
               "names": dict(enumerate(CLASSES))}
        (root / "data.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        stats["runs"][run] = {"train_images": n_imgs, "boxes": {c: counts[c] for c in CLASSES}}
        print(f"{run:12s} train_images={n_imgs:5d} " + " ".join(f"{c}={counts[c]}" for c in CLASSES))

    (args.out / "stats.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
