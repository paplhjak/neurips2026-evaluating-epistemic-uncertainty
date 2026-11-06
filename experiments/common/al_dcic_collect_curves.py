"""Per-round test accuracy of the DCIC active-learning runs in the roots below, one CSV per training protocol.

The NAUC needs only (dataset, strategy, seed, round, test_acc), so this script reads only
<root>/prod/<dataset>_<strategy>_seed<s>_n<init>+<acq>x<rounds>/curve.json (directories with 0 acquisition rounds hold
only a round-0 model and are skipped) and writes:
  soft  (annotator distribution): al_dcic_fork_soft (eight benchmark-native methods on the probly fork or upstream
        probly), $EUEVAL_SCRATCH/neurips2026_al/al_dcic_swag_soft (SWAG), $EUEVAL_SCRATCH/neurips2026_al/al_dcic_soft
        (the own-code methods and the random and true-quantity arms on Turkey, Plankton and Benthic)
        -> <out>/al_dcic_soft_20261024/al_dcic_soft_20261024_curves.csv
  one   (one label per image): al_dcic_fork (MFVI and SubEnsemble), al_dcic_swag (SWAG)
        -> <out>/al_dcic_one_reruns_20261024/al_dcic_one_reruns_curves.csv
Roots without a prefix are under $EUEVAL_WORKDIR. Columns: dataset, strategy, seed, round, n_labeled, test_acc, root.
Trajectories with fewer than 9 rounds and duplicate (dataset, strategy, seed) cells (the first one is kept) are listed
in collect_notes.txt next to each CSV. Standard library only.
Run (CPU): python3 al_dcic_collect_curves.py --out /abs/reports
"""
import paths as eueval_paths  # the EUEVAL_* path variables (paths.py)
import argparse
import csv
import json
import pathlib
import re

REB = eueval_paths.WORKDIR
P = pathlib.Path(f"{eueval_paths.SCRATCH}/neurips2026_al")
ROOTS = {"soft": [REB / "al_dcic_fork_soft", P / "al_dcic_swag_soft", P / "al_dcic_soft"],
         "one": [REB / "al_dcic_fork", REB / "al_dcic_swag"]}
OUTS = {"soft": ("al_dcic_soft_20261024", "al_dcic_soft_20261024_curves.csv"),
        "one": ("al_dcic_one_reruns_20261024", "al_dcic_one_reruns_curves.csv")}
DIR_RE = re.compile(r"^(.+)_seed(\d+)_n(\d+)\+(\d+)x(\d+)$")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    if not a.out.is_absolute():
        raise SystemExit("--out must be absolute")
    for proto, roots in ROOTS.items():
        rows, seen, notes = [], {}, []
        for root in roots:
            for d in sorted((root / "prod").glob("*")):
                m = DIR_RE.match(d.name)
                if not m or m.group(5) == "0" or not (d / "curve.json").exists():
                    continue
                c = json.load(open(d / "curve.json"))
                key = (c["dataset"], c["strategy"], int(c["seed"]))
                if key in seen:
                    notes.append(f"duplicate {key}: {seen[key]} and {d}")
                    continue
                seen[key] = str(d)
                pts = sorted(c["curve"], key=lambda p: p["round"])
                if len(pts) != 9:
                    notes.append(f"incomplete {key}: {len(pts)} rounds ({d})")
                for p in pts:
                    rows.append({"dataset": c["dataset"], "strategy": c["strategy"], "seed": int(c["seed"]),
                                 "round": int(p["round"]), "n_labeled": int(p["n_labeled"]),
                                 "test_acc": p["test_acc"], "root": root.name})
        sub, name = OUTS[proto]
        out = a.out / sub
        out.mkdir(parents=True, exist_ok=True)
        with open(out / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        (out / "collect_notes.txt").write_text("\n".join(notes) + "\n")
        print(f"{proto}: {len(seen)} trajectories, {len(rows)} rows -> {out / name}; {len(notes)} notes")
        for n in notes[:20]:
            print("  ", n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
