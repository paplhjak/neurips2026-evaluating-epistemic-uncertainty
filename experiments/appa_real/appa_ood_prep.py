"""OOD image sets for APPA-REAL and their backbone features.

Each set holds N images (--n, default 2,000) sampled with a fixed seed (--seed plus an offset per set):
  laion_ood    LAION-Face crops without an estimable age (281x281 RetinaFace crops in $EUEVAL_FACES/LAION_OOD), given by
               --laion-filter: either a fixed list with columns file,label (the near-OOD set, selected from the labels
               of appa_vlm_label.py), used as it is, or a CSV with a column keep, from whose kept rows N are sampled.
               The selection of LAION-Face crops that forms the near-OOD set is not distributed with this
               repository; for more information on it, please contact the authors.
  laion_id     LAION-Face crops that annotators labeled as a single photographed face ($EUEVAL_FACES/LAION_ID).
  imagenet224  ImageNet validation images from the shards in $EUEVAL_IMAGENET_SHARDS, in the standard ImageNet
               evaluation view (shorter side 256, center crop 224), so the APPA-REAL transform keeps the aspect ratio.
  places365    Places365 validation images, natively 256x256 ($EUEVAL_DATA/val_256).
  imagenet     ImageNet validation images, whole (the APPA-REAL transform squeezes them to 224x224).
  morph        MORPH mugshots from the aligned facebase annotation (eyedea_MORPH_17-May-2018_aligned.json in
               $EUEVAL_FACEBASE, images under $EUEVAL_FACES), cropped like the APPA-REAL face crops: a square around the
               aligned box, rotated with it and enlarged by r, outside pixels black.
The crop ratio r = APPA-REAL crop side / aligned-box side is the median over 500 APPA-REAL test images
(APPA-REAL_aligned.json in $EUEVAL_FACEBASE against the release's X.jpg_face.jpg); it is computed on every call.
Every set goes through the APPA-REAL image transform (Resize 224x224, ImageNet normalization;
probly.datasets.appa_real._DEFAULT_TRANSFORM) and the frozen backbone exactly as extract_features.py does
(_build_backbone + _extract_features_for_split, batch 32), after the backbone sha256 check against backbone_meta.yaml.
Writes <feat>/<set>/test.npz (features, filenames; no targets); <out>/<set>/images/*.jpg for the sets it crops or
extracts (morph, imagenet, imagenet224) and <out>/<set>/manifest.csv for those and places365; <out>/prep_<sets>.json
(crop ratio, n, seed); contact sheets <out>/<set>_sheet.jpg and <out>/appa_test_sheet.jpg for a visual check.
Run inside the APPA venv with PYTHONPATH=<clone>/src:<clone>, CWD = clone.
"""
from __future__ import annotations
import paths as eueval_paths  # experiment paths from environment variables (experiments/common/paths.py)

import argparse
import csv
import hashlib
import io
import json
import math
import pathlib
import tarfile

import numpy as np
import yaml
from PIL import Image

FACES = pathlib.Path(f"{eueval_paths.FACES}")
FB = pathlib.Path(f"{eueval_paths.FACEBASE}")
IMAGENET = pathlib.Path(f"{eueval_paths.IMAGENET_SHARDS}")


def box_geometry(b):
    """facebase aligned_bbox = 4 corners (UL, UR, LR, LL) -> center, side, corners as (4, 2)."""
    c = np.asarray(b, dtype=np.float64).reshape(4, 2)
    sides = np.linalg.norm(np.roll(c, -1, axis=0) - c, axis=1)
    return c.mean(axis=0), float(sides.mean()), c


def calibrate(appa_root: pathlib.Path, n: int, rng) -> float:
    entries = [e for e in json.load(open(FB / "APPA-REAL_aligned.json")) if e["img_path"].startswith("APPA-REAL/test/")]
    ratios = []
    for i in rng.choice(len(entries), size=min(n, len(entries)), replace=False):
        e = entries[i]
        face = appa_root / "test" / (pathlib.Path(e["img_path"]).name + "_face.jpg")
        if not face.exists():
            continue
        _, side, _ = box_geometry(e["aligned_bbox"])
        with Image.open(face) as im:
            ratios.append(im.size[0] / side)
    r = float(np.median(ratios))
    print(f"calibration: {len(ratios)} APPA test crops, crop side / aligned-box side median {r:.3f} "
          f"(IQR {np.quantile(ratios, 0.25):.3f}-{np.quantile(ratios, 0.75):.3f})", flush=True)
    return r


def crop_like_appa(img: Image.Image, bbox, r: float) -> Image.Image:
    centre, side, corners = box_geometry(bbox)
    quad = centre + (corners - centre) * r              # enlarged rotated square, corners UL, UR, LR, LL
    size = max(16, int(round(side * r)))
    ul, ur, lr, ll = quad
    data = (*ul, *ll, *lr, *ur)                          # PIL QUAD order: UL, LL, LR, UR
    return img.transform((size, size), Image.QUAD, data=data, resample=Image.BILINEAR, fillcolor=(0, 0, 0))


def build_morph(out: pathlib.Path, n: int, r: float, rng) -> list[pathlib.Path]:
    entries = json.load(open(FB / "eyedea_MORPH_17-May-2018_aligned.json"))
    entries = [e for e in entries if e.get("img_path") and (FACES / e["img_path"]).is_file()   # skips entries whose
               and len(e.get("aligned_bbox") or []) == 8]                                    # path is a folder
    pick = rng.choice(len(entries), size=n, replace=False)
    (out / "images").mkdir(parents=True, exist_ok=True)
    paths, rows = [], []
    for j, i in enumerate(sorted(pick)):
        e = entries[i]
        with Image.open(FACES / e["img_path"]) as im:
            crop = crop_like_appa(im.convert("RGB"), e["aligned_bbox"], r)
        p = out / "images" / f"{j:05d}_face.jpg"
        crop.save(p, quality=95)
        paths.append(p)
        rows.append({"file": p.name, "source": e["img_path"], "age": e.get("age")})
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "source", "age"])
        w.writeheader(); w.writerows(rows)
    print(f"MORPH: {len(paths)} crops from {len(entries)} available images", flush=True)
    return paths


def eval_view(im: Image.Image) -> Image.Image:
    """Standard ImageNet evaluation view: shorter side 256 (bilinear), center crop 224x224."""
    w, h = im.size
    s = 256 / min(w, h)
    im = im.resize((max(256, round(w * s)), max(256, round(h * s))), Image.BILINEAR)
    w, h = im.size
    left, top = (w - 224) // 2, (h - 224) // 2
    return im.crop((left, top, left + 224, top + 224))


def build_imagenet(out: pathlib.Path, n: int, rng, crop: bool = False) -> list[pathlib.Path]:
    shards = sorted(IMAGENET.glob("imagenet-val-*.tar"))
    members = []
    for s in shards:
        with tarfile.open(s) as t:
            members += [(s, m.name) for m in t.getmembers() if m.name.lower().endswith((".jpg", ".jpeg", ".png"))]
    pick = sorted(rng.choice(len(members), size=n, replace=False))
    by_shard: dict = {}
    for j, i in enumerate(pick):
        by_shard.setdefault(members[i][0], []).append((j, members[i][1]))
    (out / "images").mkdir(parents=True, exist_ok=True)
    paths, rows = [None] * n, []
    for s, items in by_shard.items():
        with tarfile.open(s) as t:
            for j, name in items:
                im = Image.open(io.BytesIO(t.extractfile(name).read())).convert("RGB")
                if crop:
                    im = eval_view(im)
                p = out / "images" / f"{j:05d}.jpg"
                im.save(p, quality=95)
                paths[j] = p
                rows.append({"file": p.name, "source": f"{s.name}:{name}", "age": ""})
    rows.sort(key=lambda r: r["file"])
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "source", "age"])
        w.writeheader(); w.writerows(rows)
    print(f"ImageNet val: {n} images from {len(members)} in {len(shards)} shards", flush=True)
    return paths


def build_places(out: pathlib.Path, n: int, rng) -> list[pathlib.Path]:
    files = sorted(pathlib.Path(f"{eueval_paths.DATA}/val_256").glob("Places365_val_*.jpg"))
    pick = sorted(rng.choice(len(files), size=n, replace=False))
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "source", "age"])
        w.writeheader()
        w.writerows({"file": files[i].name, "source": str(files[i]), "age": ""} for i in pick)
    print(f"Places365 val: {n} images from {len(files)}", flush=True)
    return [files[i] for i in pick]


def build_laion(kind: str, n: int, rng, filter_csv: pathlib.Path | None) -> list[pathlib.Path]:
    """LAION-Face crops (281x281 RetinaFace crops). 'laion_ood' = crops without an estimable age: a fixed list
    (columns file,label) is used as it is; a CSV with a column keep is filtered and sampled. 'laion_id' = crops that
    annotators labeled as a single photographed face, sampled."""
    if kind == "laion_ood":
        with open(filter_csv) as fh:
            rows = list(csv.DictReader(fh))
        if rows and "keep" in rows[0]:          # CSV with a keep column: kept rows, sampled below
            files = sorted(pathlib.Path(f"{eueval_paths.FACES}/LAION_OOD") / r["file"] for r in rows if r["keep"] == "1")
        else:                                   # a fixed list (columns file,label), e.g. the vision-language-model selection
            files = [pathlib.Path(f"{eueval_paths.FACES}/LAION_OOD") / r["file"] for r in rows]
            print(f"{kind}: fixed list of {len(files)} crops from {filter_csv.name}", flush=True)
            return files
    else:
        files = sorted(pathlib.Path(f"{eueval_paths.FACES}/LAION_ID").glob("*.png"))
    pick = sorted(rng.choice(len(files), size=min(n, len(files)), replace=False))
    print(f"{kind}: {len(pick)} of {len(files)} crops", flush=True)
    return [files[i] for i in pick]


class ImageList:
    """Image-only dataset in the AppaReal contract: PIL RGB -> _DEFAULT_TRANSFORM."""

    def __init__(self, paths, transform):
        self.paths, self.transform = list(paths), transform
        self.filenames = [p.name for p in self.paths]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            return self.transform(im.convert("RGB"))


def sheet(paths, dst: pathlib.Path, k: int = 24, tile: int = 112) -> None:
    cols = 8
    canvas = Image.new("RGB", (cols * tile, math.ceil(min(k, len(paths)) / cols) * tile))
    for i, p in enumerate(paths[:k]):
        with Image.open(p) as im:
            canvas.paste(im.convert("RGB").resize((tile, tile)), ((i % cols) * tile, (i // cols) * tile))
    canvas.save(dst, quality=90)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-config", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--feat", type=pathlib.Path, required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sets", nargs="+", default=["morph", "imagenet224", "places365"])
    ap.add_argument("--laion-filter", type=pathlib.Path, default=None, help="appa_laion_filter.py CSV (keep column)")
    a = ap.parse_args()
    from experiments.epistemic_eval.scripts import extract_features as EF  # noqa: PLC0415
    from probly.datasets.appa_real import _DEFAULT_TRANSFORM  # noqa: PLC0415

    cfg = yaml.safe_load(a.dataset_config.read_text())
    appa_root = pathlib.Path(cfg["loader_kwargs"]["root"])
    weights = pathlib.Path(cfg["backbone"]["weights_path"])
    meta = yaml.safe_load((weights.parent / "backbone_meta.yaml").read_text())
    if hashlib.sha256(weights.read_bytes()).hexdigest() != meta["weights_sha256"]:
        raise SystemExit("backbone sha256 mismatch")
    rng = np.random.default_rng(a.seed)
    r = calibrate(appa_root, 500, rng)
    builders = {"morph": lambda: build_morph(a.out / "morph", a.n, r, np.random.default_rng(a.seed + 1)),
                "imagenet": lambda: build_imagenet(a.out / "imagenet", a.n, np.random.default_rng(a.seed + 2)),
                "imagenet224": lambda: build_imagenet(a.out / "imagenet224", a.n, np.random.default_rng(a.seed + 2),
                                                       crop=True),
                "places365": lambda: build_places(a.out / "places365", a.n, np.random.default_rng(a.seed + 3)),
                "laion_ood": lambda: build_laion("laion_ood", a.n, np.random.default_rng(a.seed + 4), a.laion_filter),
                "laion_id": lambda: build_laion("laion_id", a.n, np.random.default_rng(a.seed + 5), None)}
    sets = {k: builders[k]() for k in a.sets}
    appa_test = sorted((appa_root / "test").glob("*_face.jpg"))
    sheet(appa_test, a.out / "appa_test_sheet.jpg")
    backbone = EF._build_backbone(cfg["backbone"]["architecture"], weights)
    for name, paths in sets.items():
        sheet(paths, a.out / f"{name}_sheet.jpg")
        feats, fnames, _ = EF._extract_features_for_split(backbone, ImageList(paths, _DEFAULT_TRANSFORM),
                                                          int(cfg["backbone"]["feature_dim"]))
        (a.feat / name).mkdir(parents=True, exist_ok=True)
        np.savez(a.feat / name / "test.npz", features=feats, filenames=fnames)
        print(f"{name}: features {feats.shape}, mean norm {np.linalg.norm(feats, axis=1).mean():.2f}", flush=True)
    (a.out / f"prep_{'_'.join(a.sets)}.json").write_text(json.dumps({"crop_ratio": r, "n": a.n, "seed": a.seed,
                                                                "sets": a.sets}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
