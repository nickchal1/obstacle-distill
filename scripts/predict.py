import argparse
import time
from pathlib import Path

import torch
from PIL import Image

from obstacledistill.classes import PROMPT_SETS
from obstacledistill.detections import load_manifest, save_detections

YOLO_TAGS = ["yolo11n_pretrained", "sup_day", "sup_day_x2", "pseudo_t30", "pseudo_t50", "pseudo_t70", "oracle"]


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def weights_for(tag: str, runs_dir: Path) -> str:
    return "yolo11n.pt" if tag == "yolo11n_pretrained" else str(runs_dir / tag / "weights" / "last.pt")


def load_model(tag: str, args):
    if tag.startswith("dino_"):
        from obstacledistill.teacher import GroundingDinoTeacher

        prompt = tag.removeprefix("dino_")
        teacher = GroundingDinoTeacher(args.dino_model_id, PROMPT_SETS[prompt], args.device, fp16=args.fp16)
        meta = {"model": args.dino_model_id, "prompt": teacher.prompt, "supported_classes": [0, 1, 2]}
        return (lambda imgs: teacher.predict(imgs, score_threshold=args.dino_min_score)), meta
    from obstacledistill.student import YoloStudent

    w = weights_for(tag, args.runs_dir)
    if not Path(w).exists() and tag != "yolo11n_pretrained":
        raise FileNotFoundError(w)
    student = YoloStudent(w, args.device, imgsz=args.imgsz)
    meta = {"model": w, "imgsz": args.imgsz, "supported_classes": student.supported}
    return (lambda imgs: student.predict(imgs)), meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--splits", nargs="+", default=["day_test", "night_test"])
    ap.add_argument("--data", type=Path, default=Path("data/bdd_subset"))
    ap.add_argument("--runs-dir", type=Path, default=Path("runs/train"))
    ap.add_argument("--out", type=Path, default=Path("preds"))
    ap.add_argument("--device", default=default_device())
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--dino-model-id", default="IDEA-Research/grounding-dino-tiny")
    ap.add_argument("--dino-min-score", type=float, default=0.05)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    manifest = load_manifest(args.data)
    for tag in args.models:
        todo = [s for s in args.splits if args.overwrite or not (args.out / tag / f"{s}.json").exists()]
        if not todo:
            print(f"{tag}: predictions exist, skipping")
            continue
        predict_fn, meta = load_model(tag, args)
        for split in todo:
            names = list(manifest["splits"][split])
            dets, t0 = {}, time.perf_counter()
            for i in range(0, len(names), args.batch):
                chunk = names[i:i + args.batch]
                imgs = [Image.open(args.data / "images" / split / n).convert("RGB") for n in chunk]
                for n, d in zip(chunk, predict_fn(imgs)):
                    dets[n] = d
                done = i + len(chunk)
                if (i // args.batch) % 10 == 0 or done == len(names):
                    rate = done / (time.perf_counter() - t0)
                    eta = (len(names) - done) / rate
                    print(f"{tag} {split}: {done}/{len(names)} {rate:.1f} img/s eta {eta / 60:.1f} min", flush=True)
            dt = time.perf_counter() - t0
            save_detections(args.out / tag / f"{split}.json", dets, {**meta, "split": split, "seconds": dt})
            print(f"{tag} {split}: {len(names)} images in {dt:.1f}s -> {args.out / tag / f'{split}.json'}")
        del predict_fn
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
