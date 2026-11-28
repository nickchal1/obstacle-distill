import argparse
import csv
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import torch

YOLO_TAGS = ["yolo11n_pretrained", "sup_day", "sup_day_x2", "pseudo_t30", "pseudo_t50", "pseudo_t70", "oracle"]


def weights_for(tag: str, runs: Path) -> Path:
    return Path("yolo11n.pt") if tag == "yolo11n_pretrained" else runs / tag / "weights" / "last.pt"


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if device.type == "mps":
        return f"Apple MPS ({platform.machine()})"
    return platform.processor() or platform.machine()


def time_fn(fn, device: torch.device, warmup: int, iters: int) -> dict:
    for _ in range(warmup):
        fn()
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    times = []
    for _ in range(iters):
        sync(device)
        t0 = time.perf_counter()
        fn()
        sync(device)
        times.append((time.perf_counter() - t0) * 1e3)
    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
    return {
        "p50_ms": float(np.percentile(times, 50)),
        "p99_ms": float(np.percentile(times, 99)),
        "mean_ms": statistics.fmean(times),
        "throughput_img_s": 1e3 / statistics.fmean(times),
        "peak_mem_mb": peak,
    }


def bench_yolo(tag: str, weights: Path, device: torch.device, args) -> list[dict]:
    from ultralytics import YOLO

    yolo = YOLO(str(weights))
    model = yolo.model.fuse().eval().to(device)
    dtype = torch.float16 if args.fp16 and device.type == "cuda" else torch.float32
    model = model.to(dtype)
    x = torch.rand(1, 3, args.imgsz, args.imgsz, device=device, dtype=dtype)
    params = sum(p.numel() for p in model.parameters())

    with torch.inference_mode():
        stats = time_fn(lambda: model(x), device, args.warmup, args.iters)
    rows = [{"model": tag, "mode": "forward", "input": f"1x3x{args.imgsz}x{args.imgsz}", "params": params, **stats}]

    if args.e2e_image:
        dev_arg = 0 if device.type == "cuda" else device.type
        extra = {"half": True} if args.fp16 else {}
        run = lambda: yolo.predict(args.e2e_image, imgsz=args.imgsz, device=dev_arg, verbose=False, **extra)
        e2e = time_fn(run, device, min(args.warmup, 20), min(args.iters, 100))
        rows.append({"model": tag, "mode": "end_to_end", "input": f"{Path(args.e2e_image).name}@{args.imgsz}",
                     "params": params, **e2e})
    return rows


def bench_dino(tag: str, device: torch.device, args) -> list[dict]:
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    from obstacledistill.classes import PROMPT_SETS

    prompt_set = PROMPT_SETS[tag.removeprefix("dino_")]
    prompt = " . ".join(p.lower() for phrases in prompt_set for p in phrases) + " ."
    processor = AutoProcessor.from_pretrained(args.dino_model_id)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(args.dino_model_id).to(device).eval()
    params = sum(p.numel() for p in model.parameters())
    text = processor.tokenizer([prompt], return_tensors="pt").to(device)
    use_amp = args.fp16 and device.type == "cuda"

    rows = []
    for size in args.dino_sizes.split(","):
        h, w = (int(v) for v in size.split("x"))
        pixel_values = torch.rand(1, 3, h, w, device=device)
        pixel_mask = torch.ones(1, h, w, dtype=torch.long, device=device)

        def run():
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                return model(pixel_values=pixel_values, pixel_mask=pixel_mask, input_ids=text["input_ids"],
                             attention_mask=text["attention_mask"], token_type_ids=text.get("token_type_ids"))

        with torch.inference_mode():
            stats = time_fn(run, device, args.warmup, args.iters)
        rows.append({"model": tag, "mode": "forward", "input": f"1x3x{h}x{w}", "params": params, **stats})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--runs", type=Path, default=Path("runs/train"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--dino-model-id", default="IDEA-Research/grounding-dino-tiny")
    ap.add_argument("--dino-sizes", default="640x640,800x1333")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--e2e-image")
    ap.add_argument("--out", type=Path, default=Path("results/benchmark.json"))
    args = ap.parse_args()

    device = torch.device(args.device)
    tags = args.models or [t for t in YOLO_TAGS if weights_for(t, args.runs).exists()] + ["dino_basic"]

    rows = []
    for tag in tags:
        if tag.startswith("dino_"):
            print(f"benchmarking {tag}")
            rows += bench_dino(tag, device, args)
            continue
        w = weights_for(tag, args.runs)
        if tag != "yolo11n_pretrained" and not w.exists():
            print(f"skip {tag}: {w} not found")
            continue
        print(f"benchmarking {tag} ({w})")
        rows += bench_yolo(tag, w, device, args)

    for r in rows:
        mem = f"{r['peak_mem_mb']:.0f} MB" if r["peak_mem_mb"] is not None else "n/a"
        print(f"{r['model']:20s} {r['mode']:10s} {r['input']:18s} p50 {r['p50_ms']:8.2f} ms  "
              f"p99 {r['p99_ms']:8.2f} ms  params {r['params'] / 1e6:6.2f}M  mem {mem}")

    meta = {"device": device_name(device), "device_type": device.type, "torch": torch.__version__,
            "fp16": args.fp16, "warmup": args.warmup, "iters": args.iters, "batch": 1}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"meta": meta, "rows": rows}, indent=2))
    if not rows:
        return
    with open(args.out.with_suffix(".csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) + list(meta))
        writer.writeheader()
        for r in rows:
            writer.writerow({**r, **meta})
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
