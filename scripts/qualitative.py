import argparse
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.patches import Rectangle
from PIL import Image

from obstacledistill.boxes import box_iou
from obstacledistill.classes import CLASSES
from obstacledistill.detections import Detections, gt_detections, load_detections, load_manifest

CLASS_COLORS = ["#257de0", "#f47230", "#00b894"]
LABELS = {
    "yolo11n_pretrained": "YOLO11n (COCO)",
    "sup_day": "Supervised day",
    "sup_day_x2": "Supervised day ×2",
    "pseudo_t30": "Pseudo τ=0.3",
    "pseudo_t50": "Pseudo τ=0.5",
    "pseudo_t70": "Pseudo τ=0.7",
    "oracle": "Oracle (night GT)",
}


def label(tag: str) -> str:
    return LABELS.get(tag, "Grounding DINO" if tag.startswith("dino_") else tag)


def missed(pred: Detections, gt: Detections, conf: float, iou: float = 0.5) -> int:
    if not len(gt.labels):
        return 0
    pred = pred.filter(pred.scores >= conf)
    if not len(pred.labels):
        return len(gt.labels)
    ious = box_iou(gt.boxes, pred.boxes)
    ious[gt.labels[:, None] != pred.labels[None, :]] = 0
    return int((ious.max(dim=1).values < iou).sum())


def draw(ax, img: Image.Image, dets: Detections, scale: float, title: str | None, show_scores: bool) -> None:
    ax.imshow(img)
    ax.set_axis_off()
    for box, cls, score in zip(dets.boxes.tolist(), dets.labels.tolist(), dets.scores.tolist()):
        x1, y1, x2, y2 = (v * scale for v in box)
        color = CLASS_COLORS[cls % len(CLASS_COLORS)]
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color, linewidth=1.2))
        text = f"{CLASSES[cls]} {score:.2f}" if show_scores else CLASSES[cls]
        ax.text(x1, y1 - 2, text, fontsize=5, color="white", va="bottom",
                bbox={"facecolor": color, "edgecolor": "none", "pad": 0.6, "alpha": 0.85})
    if title:
        ax.set_title(title, fontsize=9, color="#191919", loc="left")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="night_test")
    ap.add_argument("--models", nargs="*", default=["yolo11n_pretrained", "sup_day", "pseudo_t50", "oracle", "dino_basic"])
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pick", choices=["random", "worst"], default="random")
    ap.add_argument("--data", type=Path, default=Path("data/bdd_subset"))
    ap.add_argument("--preds", type=Path, default=Path("preds"))
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    manifest = load_manifest(args.data)
    gts = gt_detections(manifest, args.split)
    preds = {}
    for tag in args.models:
        p = args.preds / tag / f"{args.split}.json"
        if p.exists():
            preds[tag] = load_detections(p)
        else:
            print(f"skip {tag}: {p} not found")
    if not preds:
        raise SystemExit("no prediction files found")

    names = sorted(n for n, g in gts.items() if len(g.labels))
    if args.pick == "worst":
        pseudo = [t for t in preds if t.startswith("pseudo_")]
        ref = "oracle" if "oracle" in preds else None
        if not pseudo:
            raise SystemExit("--pick worst needs at least one pseudo_* model")

        def gap(n: str) -> int:
            worst_pseudo = min(missed(preds[t].get(n, Detections.empty()), gts[n], args.conf) for t in pseudo)
            base = missed(preds[ref].get(n, Detections.empty()), gts[n], args.conf) if ref else 0
            return worst_pseudo - base

        names = sorted(names, key=lambda n: (-gap(n), n))[: args.n]
    else:
        names = random.Random(args.seed).sample(names, min(args.n, len(names)))

    cols = ["GT"] + list(preds)
    probe = Image.open(args.data / "images" / args.split / names[0])
    aspect = probe.height / probe.width
    fig, axes = plt.subplots(len(names), len(cols), figsize=(2.6 * len(cols), 2.6 * aspect * len(names) + 0.4),
                             squeeze=False)
    for r, name in enumerate(names):
        img = Image.open(args.data / "images" / args.split / name).convert("RGB")
        scale = args.width / img.width
        small = img.resize((args.width, round(img.height * scale)))
        for c, col in enumerate(cols):
            if col == "GT":
                dets, scores = gts[name], False
            else:
                d = preds[col].get(name, Detections.empty())
                dets, scores = d.filter(d.scores >= args.conf), True
            draw(axes[r][c], small, dets, scale, label(col) if col != "GT" and r == 0 else ("Ground truth" if r == 0 else None),
                 scores)
    fig.suptitle(f"{args.split}: predictions at confidence ≥ {args.conf} ({args.pick} images)", fontsize=10,
                 x=0.01, ha="left", color="#191919")
    fig.tight_layout()
    out = args.out or Path("results/figures") / f"qualitative_{args.split}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
