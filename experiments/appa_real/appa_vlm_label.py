"""Label LAION-Face crops with a local vision-language model, for the near-OOD set of APPA-REAL.

Categories: A = a photographed face with an estimable age (in distribution); C, D, E = no photographed human face
(no estimable age, near OOD); B and F are excluded.
  A  photograph of one real person's face (blurry, turned, occluded, made up, glasses or a medical mask included;
     also when other faces are visible but this one is clearly the main subject and much larger)
  B  photograph with several faces of similar size and no clear main subject
  C  drawing, painting, cartoon, comic or computer-generated face
  D  doll, mannequin, statue, sculpture, or a mask or costume head without a real face
  E  animal
  F  no face visible, or too blurry or dark to tell
One forward pass per crop; the label is the most probable of the six answer letters at the first generated position,
and the six probabilities (renormalized over the letters) are stored. Images are the 281x281 crops as they are.
Writes <out>.csv (file, set, label, p_A..p_F) and contact sheets <out>_<set>_<label>.jpg per (set, label) for the
manual check of the labels. The near-OOD set uses Qwen3-VL-32B-Instruct on every crop of $EUEVAL_FACES/LAION_OOD
(--model Qwen/Qwen3-VL-32B-Instruct --dtype bfloat16 --n 0 --sets LAION_OOD, split over GPUs with --shard/--nshards);
its 2,000 crops are drawn at random from those labeled C, D or E with probability at least 0.9. GPU required.
The selection of LAION-Face crops that forms the near-OOD set is not distributed with this repository; for more
information on it, please contact the authors.
"""
from __future__ import annotations
import paths as eueval_paths  # experiment paths from environment variables (experiments/common/paths.py)

import argparse
import csv
import math
import pathlib

import numpy as np
import torch
from PIL import Image

ROOT = pathlib.Path(f"{eueval_paths.FACES}")
LETTERS = "ABCDEF"
PROMPT = (
    "This image is a crop around a face detection. Which one option describes it best?\n"
    "A. A photograph of one real person's face. Choose A also if the face is blurry, turned away, partly hidden, "
    "made up, or wears glasses or a medical mask, and also if other faces are visible but this face is clearly the "
    "main subject and much larger than them.\n"
    "B. A photograph with several real faces of similar size and no single clear main subject.\n"
    "C. A drawing, painting, cartoon, comic, or computer-generated face.\n"
    "D. A doll, mannequin, statue, sculpture, or a mask or costume head without a real face.\n"
    "E. An animal.\n"
    "F. No face is visible, or the image is too blurry or dark to tell what it shows.\n"
    "Answer with the letter only."
)


def sheet(paths, dst, k=60, tile=110, cols=12):
    paths = list(paths)[:k]
    if not paths:
        return
    canvas = Image.new("RGB", (cols * tile, math.ceil(len(paths) / cols) * tile), "white")
    for i, p in enumerate(paths):
        with Image.open(p) as im:
            canvas.paste(im.convert("RGB").resize((tile - 4, tile - 4)), ((i % cols) * tile + 2, (i // cols) * tile + 2))
    canvas.save(dst, quality=88)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--dtype", default="float16", choices=("float16", "bfloat16"))
    ap.add_argument("--n", type=int, default=500, help="crops per set (0 = all)")
    ap.add_argument("--sets", nargs="+", default=["LAION_OOD", "LAION_ID"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: PLC0415

    items = []
    for k, s in enumerate(a.sets):
        files = sorted((ROOT / s).glob("*.png"))
        if a.n:
            rng = np.random.default_rng(a.seed + k)
            files = [files[i] for i in sorted(rng.choice(len(files), size=min(a.n, len(files)), replace=False))]
        items += [(s, f) for f in files]
    items = items[a.shard::a.nshards]
    proc = AutoProcessor.from_pretrained(a.model)
    proc.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(a.model, torch_dtype=getattr(torch, a.dtype), device_map="cuda",
                                                        attn_implementation="sdpa").eval()
    print(f"model {a.model} ({type(model).__name__}, {a.dtype})", flush=True)
    ids = [proc.tokenizer.encode(c, add_special_tokens=False) for c in LETTERS]
    assert all(len(i) == 1 for i in ids), ids
    letter_ids = torch.tensor([i[0] for i in ids], device="cuda")
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    rows = []
    for start in range(0, len(items), a.batch):
        chunk = items[start:start + a.batch]
        imgs = [Image.open(f).convert("RGB") for _, f in chunk]
        enc = proc(text=[text] * len(chunk), images=imgs, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            logits = model(**enc).logits[:, -1, :].float()
        p = torch.softmax(logits[:, letter_ids], dim=1).cpu().numpy()
        for (s, f), pr in zip(chunk, p):
            rows.append({"file": f.name, "set": s, "label": LETTERS[int(pr.argmax())],
                         **{f"p_{c}": round(float(x), 4) for c, x in zip(LETTERS, pr)}})
        if start % (a.batch * 10) == 0:
            print(f"  {start + len(chunk)}/{len(items)}", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for s in a.sets:
        r = [x for x in rows if x["set"] == s]
        counts = {c: sum(x["label"] == c for x in r) for c in LETTERS}
        print(f"{s}: {len(r)} crops, labels {counts}", flush=True)
        for c in LETTERS:
            sel = [ROOT / s / x["file"] for x in r if x["label"] == c]
            sheet(sel, a.out.parent / f"{a.out.stem}_{s}_{c}.jpg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
