import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--datasets", type=Path, default=Path("data/datasets"))
    ap.add_argument("--project", type=Path, default=Path("runs/train"))
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache", default=False)
    ap.add_argument("--fraction", type=float, default=1.0)
    args = ap.parse_args()

    last = args.project / args.run / "weights" / "last.pt"
    if last.exists():
        try:
            YOLO(str(last)).train(resume=True)
            return
        except AssertionError as e:
            print(f"not resuming ({e}); {last} is already finished")
            return

    YOLO(args.weights).train(
        data=str(args.datasets / args.run / "data.yaml"),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        seed=args.seed,
        deterministic=True,
        optimizer="SGD",
        lr0=0.01,
        cache=args.cache,
        fraction=args.fraction,
        project=str(args.project.resolve()),
        name=args.run,
        exist_ok=True,
        plots=True,
    )


if __name__ == "__main__":
    main()
