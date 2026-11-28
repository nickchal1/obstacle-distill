import argparse
import io
import json
import random
import zipfile
from collections import Counter
from pathlib import Path

from PIL import Image

from obstacledistill.classes import BDD_TO_CLASS, CLASSES


class Source:
    def __init__(self, path: Path):
        self.path = path
        self.zip = zipfile.ZipFile(path) if path.suffix == ".zip" else None
        names = self.zip.namelist() if self.zip else [str(p.relative_to(path)) for p in path.rglob("*") if p.is_file()]
        self.names = names

    def find(self, suffix: str) -> str:
        hits = [n for n in self.names if n.endswith(suffix)]
        if len(hits) != 1:
            raise FileNotFoundError(f"expected one entry ending in {suffix!r} in {self.path}, found {hits[:5]}")
        return hits[0]

    def read(self, name: str) -> bytes:
        return self.zip.read(name) if self.zip else (self.path / name).read_bytes()

    def image_index(self, split: str) -> dict[str, str]:
        out = {}
        for n in self.names:
            parts = n.split("/")
            if n.lower().endswith(".jpg") and len(parts) >= 2 and parts[-2] == split:
                out[parts[-1]] = n
        return out


def parse_labels(entry: dict) -> list[list[float]]:
    out = []
    for lab in entry.get("labels") or []:
        cls = BDD_TO_CLASS.get(lab.get("category"))
        box = lab.get("box2d")
        if cls is None or box is None:
            continue
        x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]
        if x2 > x1 and y2 > y1:
            out.append([cls, round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)])
    return out


def load_entries(src: Source, split: str) -> list[dict]:
    hits = [n for n in src.names if n.endswith(f"det_{split}.json")]
    if len(hits) == 1:
        return json.loads(src.read(hits[0]))
    per_image = [n for n in src.names if n.endswith(".json") and n.split("/")[-2:-1] == [split]]
    if not per_image:
        raise FileNotFoundError(f"no det_{split}.json or per-image {split}/*.json labels in {src.path}")
    entries = []
    for n in per_image:
        d = json.loads(src.read(n))
        name = d["name"] if d["name"].endswith(".jpg") else d["name"] + ".jpg"
        frames = d.get("frames") or [{}]
        entries.append({"name": name, "attributes": d.get("attributes", {}), "labels": frames[0].get("objects")})
    return entries


def by_time(entries: list[dict], images: dict[str, str], time: str) -> list[dict]:
    return [e for e in entries if e.get("attributes", {}).get("timeofday") == time and e["name"] in images]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data/bdd_subset"))
    ap.add_argument("--day-train", type=int, default=4000)
    ap.add_argument("--day-extra", type=int, default=4000)
    ap.add_argument("--night-train", type=int, default=4000)
    ap.add_argument("--day-val", type=int, default=500)
    ap.add_argument("--night-val", type=int, default=300)
    ap.add_argument("--day-test", type=int, default=1000)
    ap.add_argument("--night-test", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    img_src, lab_src = Source(args.images), Source(args.labels)
    train_entries = load_entries(lab_src, "train")
    val_entries = load_entries(lab_src, "val")
    train_imgs, val_imgs = img_src.image_index("train"), img_src.image_index("val")
    print(f"official train: {len(train_entries)} labels, {len(train_imgs)} images")
    print(f"official val:   {len(val_entries)} labels, {len(val_imgs)} images")

    rng = random.Random(args.seed)
    pools = {
        "train_day": by_time(train_entries, train_imgs, "daytime"),
        "train_night": by_time(train_entries, train_imgs, "night"),
        "val_day": by_time(val_entries, val_imgs, "daytime"),
        "val_night": by_time(val_entries, val_imgs, "night"),
    }
    for k, v in pools.items():
        v.sort(key=lambda e: e["name"])
        rng.shuffle(v)
        print(f"pool {k}: {len(v)}")

    def take(pool: str, counts: list[int]) -> list[list[dict]]:
        need = sum(counts)
        if need > len(pools[pool]):
            raise ValueError(f"pool {pool} has {len(pools[pool])} images, need {need}")
        out, i = [], 0
        for c in counts:
            out.append(pools[pool][i:i + c])
            i += c
        return out

    day_train, day_extra, day_val = take("train_day", [args.day_train, args.day_extra, args.day_val])
    night_train, night_val = take("train_night", [args.night_train, args.night_val])
    (day_test,) = take("val_day", [args.day_test])
    (night_test,) = take("val_night", [args.night_test])
    splits = {
        "day_train": (day_train, train_imgs),
        "day_extra": (day_extra, train_imgs),
        "day_val": (day_val, train_imgs),
        "night_train": (night_train, train_imgs),
        "night_val": (night_val, train_imgs),
        "day_test": (day_test, val_imgs),
        "night_test": (night_test, val_imgs),
    }

    seen: set[str] = set()
    for name, (entries, _) in splits.items():
        names = {e["name"] for e in entries}
        assert not names & seen, f"leakage: {name} overlaps an earlier split"
        seen |= names

    manifest = {"classes": CLASSES, "seed": args.seed, "splits": {}, "sizes": {}, "attributes": {}}
    for split, (entries, index) in splits.items():
        d = args.out / "images" / split
        d.mkdir(parents=True, exist_ok=True)
        counts: Counter = Counter()
        manifest["splits"][split] = {}
        for e in entries:
            data = img_src.read(index[e["name"]])
            (d / e["name"]).write_bytes(data)
            w, h = Image.open(io.BytesIO(data)).size
            labels = parse_labels(e)
            counts.update(CLASSES[l[0]] for l in labels)
            manifest["splits"][split][e["name"]] = labels
            manifest["sizes"][e["name"]] = [w, h]
            manifest["attributes"][e["name"]] = e.get("attributes", {})
        print(f"{split:12s} {len(entries):5d} images  " + "  ".join(f"{c}={counts[c]}" for c in CLASSES))

    (args.out / "manifest.json").write_text(json.dumps(manifest))
    print(f"wrote {args.out / 'manifest.json'}")


if __name__ == "__main__":
    main()
