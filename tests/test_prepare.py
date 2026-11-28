import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SIZES = ["--day-train", "6", "--day-extra", "6", "--day-val", "3", "--night-train", "8", "--night-val", "3",
         "--day-test", "5", "--night-test", "5"]
DAY = {"day_train", "day_extra", "day_val", "day_test"}
NIGHT = {"night_train", "night_val", "night_test"}
FROM_VAL = {"day_test", "night_test"}


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True)


@pytest.fixture(scope="session")
def fake(tmp_path_factory) -> dict[str, Path]:
    base = tmp_path_factory.mktemp("fake_bdd")
    for mode, extra in (("zip", []), ("dir", ["--no-zip"])):
        r = run("scripts/make_fake_bdd.py", "--out", str(base / mode), "--weights", str(ROOT / "yolo11n.pt"), *extra)
        assert r.returncode == 0, r.stderr
    return {
        "zip_images": base / "zip" / "bdd100k_images_100k.zip",
        "zip_labels": base / "zip" / "bdd100k_det_20_labels_trainval.zip",
        "dir": base / "dir",
    }


def prepare(images: Path, labels: Path, out: Path, seed: int = 0, sizes: list[str] = SIZES) -> dict:
    r = run("scripts/prepare_bdd.py", "--images", str(images), "--labels", str(labels), "--out", str(out),
            "--seed", str(seed), *sizes)
    assert r.returncode == 0, r.stderr
    return json.loads((out / "manifest.json").read_text())


def official(fake_dir: Path) -> dict[str, dict]:
    out = {}
    for split in ("train", "val"):
        for e in json.loads((fake_dir / "bdd100k/labels/det_20" / f"det_{split}.json").read_text()):
            out[e["name"]] = {"split": split, "tod": e["attributes"]["timeofday"]}
    return out


@pytest.fixture(scope="session")
def zip_manifest(fake, tmp_path_factory) -> tuple[dict, Path]:
    out = tmp_path_factory.mktemp("prep_zip")
    return prepare(fake["zip_images"], fake["zip_labels"], out), out


def test_manifest_structure(zip_manifest):
    m, _ = zip_manifest
    assert m["classes"] == ["car", "pedestrian", "cyclist"]
    assert set(m["splits"]) == DAY | NIGHT
    expected = dict(zip(SIZES[0::2], map(int, SIZES[1::2])))
    for split, imgs in m["splits"].items():
        assert len(imgs) == expected["--" + split.replace("_", "-")]
        for name in imgs:
            assert name in m["sizes"] and name in m["attributes"]


def test_splits_disjoint(zip_manifest):
    m, _ = zip_manifest
    seen = set()
    for imgs in m["splits"].values():
        assert not seen & set(imgs)
        seen |= set(imgs)


def test_time_of_day_and_source_split(zip_manifest, fake):
    m, _ = zip_manifest
    truth = official(fake["dir"])
    for split, imgs in m["splits"].items():
        for name in imgs:
            assert truth[name]["tod"] == ("daytime" if split in DAY else "night")
            assert truth[name]["split"] == ("val" if split in FROM_VAL else "train")


def test_images_exist_with_sizes(zip_manifest):
    m, out = zip_manifest
    for split, imgs in m["splits"].items():
        for name in imgs:
            p = out / "images" / split / name
            assert p.is_file()
            assert list(Image.open(p).size) == m["sizes"][name] == [1280, 720]


def test_labels_valid(zip_manifest):
    m, _ = zip_manifest
    n = 0
    for imgs in m["splits"].values():
        for name, labels in imgs.items():
            w, h = m["sizes"][name]
            for cls, x1, y1, x2, y2 in labels:
                n += 1
                assert cls in (0, 1, 2)
                assert x2 > x1 and y2 > y1
                assert -1 <= x1 and x2 <= w + 1 and -1 <= y1 and y2 <= h + 1
    assert n > 0
    classes = {l[0] for imgs in m["splits"].values() for ls in imgs.values() for l in ls}
    assert classes == {0, 1, 2}


def test_dir_input_matches_zip(fake, zip_manifest, tmp_path):
    m_zip, _ = zip_manifest
    m_dir = prepare(fake["dir"], fake["dir"], tmp_path / "prep_dir")
    assert m_dir["splits"] == m_zip["splits"]


def test_deterministic_same_seed(fake, zip_manifest, tmp_path):
    m_zip, _ = zip_manifest
    again = prepare(fake["zip_images"], fake["zip_labels"], tmp_path / "again")
    assert again["splits"] == m_zip["splits"]


def test_different_seed_changes_selection(fake, zip_manifest, tmp_path):
    m_zip, _ = zip_manifest
    other = prepare(fake["zip_images"], fake["zip_labels"], tmp_path / "other", seed=1)
    assert any(set(other["splits"][s]) != set(m_zip["splits"][s]) for s in m_zip["splits"])


def test_pool_too_small_errors(fake, tmp_path):
    sizes = list(SIZES)
    sizes[sizes.index("--night-test") + 1] = "999"
    r = run("scripts/prepare_bdd.py", "--images", str(fake["zip_images"]), "--labels", str(fake["zip_labels"]),
            "--out", str(tmp_path / "bad"), *sizes)
    assert r.returncode != 0
    assert "pool val_night has" in r.stderr


def test_per_image_label_format(tmp_path):
    import io
    import json
    import subprocess
    import sys
    import zipfile
    from pathlib import Path

    from PIL import Image

    repo = Path(__file__).resolve().parents[1]
    buf = io.BytesIO()
    Image.new("RGB", (1280, 720)).save(buf, format="JPEG")
    img_zip, lab_zip = tmp_path / "images.zip", tmp_path / "labels.zip"
    with zipfile.ZipFile(img_zip, "w") as zi, zipfile.ZipFile(lab_zip, "w") as zl:
        for split in ["train", "val"]:
            for i, tod in enumerate(["daytime", "night"] * 3):
                name = f"{split}{i}"
                zi.writestr(f"bdd100k/images/100k/{split}/{name}.jpg", buf.getvalue())
                objs = [
                    {"category": "person", "box2d": {"x1": 10, "y1": 10, "x2": 50, "y2": 90}},
                    {"category": "rider", "box2d": {"x1": 100, "y1": 10, "x2": 150, "y2": 90}},
                    {"category": "car", "box2d": {"x1": 200, "y1": 200, "x2": 400, "y2": 300}},
                    {"category": "lane/road curb", "poly2d": []},
                ]
                zl.writestr(f"100k/{split}/{name}.json", json.dumps(
                    {"name": name, "attributes": {"timeofday": tod}, "frames": [{"objects": objs}]}))
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, str(repo / "scripts/prepare_bdd.py"), "--images", str(img_zip),
                        "--labels", str(lab_zip), "--out", str(out), "--day-train", "1", "--day-extra", "1",
                        "--day-val", "1", "--night-train", "1", "--night-val", "1", "--day-test", "1",
                        "--night-test", "1"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    m = json.loads((out / "manifest.json").read_text())
    labels = next(iter(m["splits"]["night_test"].values()))
    assert sorted(l[0] for l in labels) == [0, 1, 2]
