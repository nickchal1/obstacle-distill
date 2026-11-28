import argparse
import json
from pathlib import Path

from obstacledistill.classes import CLASSES
from obstacledistill.detections import gt_detections, load_detections, load_manifest
from obstacledistill.metrics import evaluate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/bdd_subset"))
    ap.add_argument("--preds", type=Path, default=Path("preds"))
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--splits", nargs="+", default=["day_test", "night_test"])
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", type=Path, default=Path("results/metrics.json"))
    args = ap.parse_args()

    manifest = load_manifest(args.data)
    models = args.models or sorted(p.name for p in args.preds.iterdir() if p.is_dir())
    results = json.loads(args.out.read_text()) if args.out.exists() else {}
    for tag in models:
        for split in args.splits:
            f = args.preds / tag / f"{split}.json"
            if not f.exists():
                print(f"missing {f}, skipping")
                continue
            supported = json.loads(f.read_text())["meta"].get("supported_classes", [0, 1, 2])
            preds, gts = load_detections(f), gt_detections(manifest, split)
            entry = {
                "all": evaluate(preds, gts, [0, 1, 2], CLASSES, args.conf) if supported == [0, 1, 2] else None,
                "car_ped": evaluate(preds, gts, [0, 1], CLASSES, args.conf),
            }
            results.setdefault(tag, {})[split] = entry
            a, cp = entry["all"], entry["car_ped"]
            print(f"{tag:20s} {split:11s} "
                  + (f"mAP50={a['mAP50']:.3f} mAP50-95={a['mAP50_95']:.3f} " if a else "mAP50=  n/a  mAP50-95=  n/a ")
                  + f"| car+ped mAP50={cp['mAP50']:.3f} P={cp['precision']:.3f} R={cp['recall']:.3f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
