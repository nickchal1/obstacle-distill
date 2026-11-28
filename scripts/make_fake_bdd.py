import argparse
import io
import json
import random
import zipfile
from pathlib import Path

import numpy as np
import ultralytics
from PIL import Image, ImageOps
from ultralytics import YOLO

W, H = 1280, 720
ASSETS = Path(ultralytics.__file__).parent / "assets"
COCO_TO_BDD = {"person": "pedestrian", "car": "car", "bus": "bus", "truck": "truck"}


def make_image(base: Image.Image, rng: random.Random, night: bool) -> Image.Image:
    bw, bh = base.size
    scale = max(W / bw, H / bh) * rng.uniform(1.0, 1.3)
    img = base.resize((int(bw * scale) + 1, int(bh * scale) + 1), Image.BILINEAR)
    x0 = rng.randint(0, img.width - W)
    y0 = rng.randint(0, img.height - H)
    img = img.crop((x0, y0, x0 + W, y0 + H))
    if rng.random() < 0.5:
        img = ImageOps.mirror(img)
    if night:
        arr = np.asarray(img).astype(np.float32) / 255.0
        arr = arr ** rng.uniform(1.8, 2.6) * rng.uniform(0.35, 0.55)
        noise = np.random.default_rng(rng.randint(0, 2**31)).normal(0, 0.02, arr.shape)
        arr = np.clip(arr + noise, 0, 1)
        img = Image.fromarray((arr * 255).astype(np.uint8))
    return img


def detect(model: YOLO, img: Image.Image) -> list[tuple[str, list[float]]]:
    r = model.predict(img, conf=0.4, verbose=False, device="cpu")[0]
    out = []
    for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.cls.long().tolist()):
        out.append((model.names[c], b))
    return out


def to_labels(dets: list[tuple[str, list[float]]], rng: random.Random, start_id: int) -> list[dict]:
    persons = [b for n, b in dets if n == "person"]
    bikes = [b for n, b in dets if n in ("bicycle", "motorcycle")]
    rider_idx = None
    if persons and bikes:
        bx = (bikes[0][0] + bikes[0][2]) / 2
        rider_idx = min(range(len(persons)), key=lambda i: abs((persons[i][0] + persons[i][2]) / 2 - bx))
    labels, pi = [], 0
    for n, b in dets:
        if n == "person":
            cat = "rider" if pi == rider_idx else "pedestrian"
            pi += 1
        elif n in COCO_TO_BDD:
            cat = COCO_TO_BDD[n]
        elif n in ("bicycle", "motorcycle"):
            cat = n
        else:
            continue
        labels.append((cat, b))
    for cat, p in (("car", 0.6), ("rider", 0.3)):
        if rng.random() < p:
            x1, y1 = rng.uniform(0, W - 160), rng.uniform(H / 3, H - 120)
            labels.append((cat, [x1, y1, x1 + rng.uniform(30, 160), y1 + rng.uniform(30, 120)]))
    if rng.random() < 0.5:
        x1, y1 = rng.uniform(0, W - 200), rng.uniform(0, H - 150)
        labels.append(("truck", [x1, y1, x1 + rng.uniform(60, 200), y1 + rng.uniform(40, 150)]))
    if rng.random() < 0.5:
        x1, y1 = rng.uniform(0, W - 40), rng.uniform(0, H / 3)
        labels.append(("traffic sign", [x1, y1, x1 + rng.uniform(10, 40), y1 + rng.uniform(10, 40)]))
    out = []
    for k, (cat, b) in enumerate(labels):
        out.append({
            "id": str(start_id + k),
            "category": cat,
            "attributes": {"occluded": rng.random() < 0.3, "truncated": False, "trafficLightColor": "NA"},
            "box2d": {"x1": round(b[0], 3), "y1": round(b[1], 3), "x2": round(b[2], 3), "y2": round(b[3], 3)},
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-day-train", type=int, default=24)
    ap.add_argument("--n-night-train", type=int, default=16)
    ap.add_argument("--n-day-val", type=int, default=8)
    ap.add_argument("--n-night-val", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--no-zip", action="store_true")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    model = YOLO(args.weights)
    bases = [Image.open(ASSETS / "bus.jpg").convert("RGB"), Image.open(ASSETS / "zidane.jpg").convert("RGB")]

    plan = {
        "train": [("daytime", args.n_day_train), ("night", args.n_night_train), ("dawn/dusk", 2), ("undefined", 1)],
        "val": [("daytime", args.n_day_val), ("night", args.n_night_val), ("dawn/dusk", 1)],
    }
    images: dict[str, bytes] = {}
    labels: dict[str, list[dict]] = {"train": [], "val": []}
    next_id = 0
    for split, groups in plan.items():
        for tod, n in groups:
            for _ in range(n):
                name = f"{rng.getrandbits(32):08x}-{rng.getrandbits(32):08x}.jpg"
                img = make_image(rng.choice(bases), rng, night=tod == "night")
                buf = io.BytesIO()
                img.save(buf, format="JPEG", quality=85)
                images[f"bdd100k/images/100k/{split}/{name}"] = buf.getvalue()
                entry_labels = to_labels(detect(model, img), rng, next_id)
                next_id += len(entry_labels)
                labels[split].append({
                    "name": name,
                    "attributes": {"weather": rng.choice(["clear", "rainy", "overcast"]), "timeofday": tod,
                                   "scene": rng.choice(["city street", "highway", "residential"])},
                    "timestamp": 10000,
                    "labels": None if rng.random() < 0.1 else entry_labels,
                })

    label_files = {
        f"bdd100k/labels/det_20/det_{split}.json": json.dumps(entries).encode() for split, entries in labels.items()
    }
    args.out.mkdir(parents=True, exist_ok=True)
    if args.no_zip:
        for rel, data in {**images, **label_files}.items():
            p = args.out / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
    else:
        for zname, files in (("bdd100k_images_100k.zip", images), ("bdd100k_det_20_labels_trainval.zip", label_files)):
            with zipfile.ZipFile(args.out / zname, "w") as z:
                for rel in sorted(files):
                    z.writestr(zipfile.ZipInfo(rel, date_time=(2020, 1, 1, 0, 0, 0)), files[rel])
    n_lab = sum(len(e["labels"] or []) for es in labels.values() for e in es)
    print(f"wrote {len(images)} images, {n_lab} labels to {args.out}")


if __name__ == "__main__":
    main()
