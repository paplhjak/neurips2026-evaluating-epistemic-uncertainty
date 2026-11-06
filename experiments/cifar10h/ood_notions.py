"""OOD AUROC of the CIFAR-10 checkpoint pool with the epistemic, aleatoric and total scores.

Scores every method of the pool on the benchmark's five OOD pairs (near OOD: cifar100; far OOD: mnist, svhn, textures,
places365, the OpenOOD v1.5 grouping), each an equal-size, leakage-free pair from probly_benchmark.data.get_data_ood,
the flow that produced the AUROCs logged on W&B. One representer pass per batch gives all three scores from the same
quantification (probly.quantification.quantify + probly_benchmark.uncertainty.select_uncertainty); where the benchmark
falls back to another score, the score used is recorded as ``notion_used``.

Methods and constructions (artifact = the W&B pool checkpoint through the canonical builder; representer kwargs = the
ood_detection.num_samples of the method config when present):
  mc_dropout      base artifact with probly dropout(p=0.1) inserted, 20 samples (the construction of the fork's
                  mc_dropout used for the regret task)
  mc_dropout_p05, dropconnect, ensemble, ddu, evidential, laplace, sngp,
  batchensemble, het_net, bayesian, subensemble, postnet, natpn
                  their own artifacts
  swag            the stored posterior of runs/20260728_wandb_swag_cifar10h_seed<s>, redrawn exactly (the SWAG unit of
                  ood_fill.py) and scored with the mutual information, the expected entropy and the entropy of the
                  mean of the same sample logits.

Benchmark env, GPU:
    PYTHONPATH=$EUEVAL_PROBLY_BENCH/src:$EUEVAL_WORKDIR/bridge $EUEVAL_PROBLY_BENCH/.venv/bin/python bridge/ood_notions.py --seed S
Writes reports/ood_notions_seed<S>.json (finished (method, set) rows are skipped on a rerun); --aggregate writes the
summary reports/ood_notions.md.
"""

from __future__ import annotations
import paths as eueval_paths  # experiment paths from environment variables (experiments/common/paths.py)

import argparse
import collections
import json
import pathlib
import sys
import time
import warnings

import numpy as np
import torch

_HERE = pathlib.Path(__file__).resolve().parent
for p in (str(_HERE), str(eueval_paths.PROBLY_BENCH / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import ood_fill as of  # noqa: E402  (benchmark-env helpers: artifacts, OOD pairs, SWAG redraw)
from probly.evaluation.ood import out_of_distribution_detection_auroc  # noqa: E402
from probly.method.dropout import dropout  # noqa: E402
from probly.quantification import quantify  # noqa: E402
from probly.representer import representer  # noqa: E402
from probly_benchmark import utils as bench_utils  # noqa: E402
from probly_benchmark.uncertainty import UncertaintyFallbackWarning, select_uncertainty  # noqa: E402

REB = eueval_paths.WORKDIR
NOTIONS = ("epistemic", "aleatoric", "total")
#: panel label -> (manifest method name, extra construction)
PANEL = {
    "mc_dropout": ("base", "dropout_p01"),
    "mc_dropout_p05": ("dropout", None),
    "dropconnect": ("dropconnect", None),
    "ensemble": ("ensemble", None),
    "ddu": ("ddu", None),
    "evidential": ("evidential_classification", None),
    "laplace": ("laplace", None),
    "sngp": ("sngp", None),
    "batchensemble": ("batchensemble", None),
    "het_net": ("het_net", None),
    "bayesian": ("bayesian", None),
    "subensemble": ("subensemble", None),
    "postnet": ("posterior_network", None),
    "natpn": ("natural_posterior_network", None),
}


def manifest_artifact(method: str, seed: int) -> pathlib.Path:
    """Artifact dir for (method, seed), extended_bridge's rule: prefer complete golden, lowest version."""
    entries = [e for e in json.load(open(REB / "manifests/wandb_bridge_manifest.json"))["entries"]
               if e["method"] == method and int(e["seed"]) == seed]
    if not entries:  # base / laplace are not in the bridge manifest: newest version on disk
        dirs = sorted((REB / "artifacts").glob(f"{method}_resnet18_cifar10_{seed}_v*"),
                      key=lambda d: int(d.name.rsplit("_v", 1)[1]))
        if not dirs:
            raise FileNotFoundError(f"no artifact for {method} seed{seed}")
        return dirs[-1]
    best = max(entries, key=lambda e: ("accuracy" in (e.get("golden") or {}), -int(e["artifact"].rsplit(":v", 1)[1])))
    return REB / "artifacts" / best["artifact"].split("/")[-1].replace(":", "_")


@torch.no_grad()
def collect_all_notions(rep, loader, device, amp: bool = True) -> dict[str, np.ndarray]:
    """One representer pass; all three notions from the same quantification."""
    got = {n: [] for n in NOTIONS}
    used = {n: n for n in NOTIONS}
    for x, _ in loader:
        with torch.amp.autocast(device.type, enabled=bool(of.AMP and amp)):
            out = rep.predict(x.to(device, non_blocking=True))
        q = quantify(out)
        for n in NOTIONS:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always", UncertaintyFallbackWarning)
                u = select_uncertainty(q, n)
                for wi in w:
                    if issubclass(wi.category, UncertaintyFallbackWarning):
                        msg = str(wi.message)
                        used[n] = msg.split("falling back to ")[-1].split("'")[1] if "falling back to '" in msg else "fallback"
            got[n].append(torch.as_tensor(u).detach().float().cpu())
    return {n: torch.cat(v).numpy() for n, v in got.items()}, used


def native_method(label: str, seed: int, sets, device, results, out_path) -> None:
    method, extra = PANEL[label]
    todo = [s for s in sets if not all(any(r["method"] == label and r["seed"] == seed and r["ood_set"] == s
                                           and r["notion"] == n for r in results["rows"]) for n in NOTIONS)]
    if not todo:
        print(f"SKIP {label} seed{seed} (done)", flush=True)
        return
    art = manifest_artifact(method, seed)
    model, cfg = of.build_model_from_artifact(art, device)
    rep_kwargs = {}
    mcfg = cfg.get("method", {})
    ns = next((int((mcfg.get(k) or {}).get("num_samples")) for k in ("ood_detection", "selective_prediction", "active_learning")
               if (mcfg.get(k) or {}).get("num_samples")), None)
    if extra == "dropout_p01":
        model = dropout(model, p=0.1, predictor_type=cfg.get("model_type", "logit_classifier")).to(device).eval()
        rep_kwargs = {"num_samples": 20}
    elif ns:
        rep_kwargs = {"num_samples": ns}
    elif method in ("bayesian", "dropout", "dropconnect", "het_net", "sngp"):
        rep_kwargs = {"num_samples": 50}  # stochastic predictor without a logged OOD sample count
    from laplace.baselaplace import BaseLaplace  # noqa: PLC0415
    amp = not isinstance(model, BaseLaplace)  # cholesky has no half-precision kernel
    for ood_set in todo:
        t0 = time.time()
        bench_utils.set_seed(seed)
        rep = representer(model, **rep_kwargs)
        id_loader, ood_loader = of.make_ood_pair(ood_set, seed)
        id_u, used = collect_all_notions(rep, id_loader, device, amp)
        ood_u, _ = collect_all_notions(rep, ood_loader, device, amp)
        for n in NOTIONS:
            auroc = float(out_of_distribution_detection_auroc(id_u[n], ood_u[n]))
            of.append_row(results, out_path, method=label, seed=seed, ood_set=ood_set, notion=n,
                          notion_used=used[n], auroc=auroc, n_id=int(len(id_u[n])), n_ood=int(len(ood_u[n])),
                          rep_kwargs=rep_kwargs, artifact=art.name)
        print(f"{label:15s} seed{seed} {ood_set:9s}: " + "  ".join(
            f"{n[:4]} {float(out_of_distribution_detection_auroc(id_u[n], ood_u[n])):.3f}"
            f"{'' if used[n] == n else '(' + used[n][:4] + ')'}" for n in NOTIONS)
            + f"  ({time.time() - t0:.0f}s)", flush=True)
    del model
    torch.cuda.empty_cache()


def entropy_nks(logits: np.ndarray, kind: str, chunk: int = 2048) -> np.ndarray:
    """MI / expected entropy / entropy of the mean over (N, K, S) logits (float32 softmax, nats)."""
    out = np.empty(logits.shape[0], dtype=np.float64)
    for lo in range(0, logits.shape[0], chunk):
        p = torch.softmax(torch.from_numpy(logits[lo:lo + chunk]).float(), dim=1)
        total = torch.special.entr(p.mean(dim=2)).sum(dim=1)
        cond = torch.special.entr(p).sum(dim=1).mean(dim=1)
        out[lo:lo + chunk] = {"epistemic": total - cond, "aleatoric": cond, "total": total}[kind].numpy()
    return out


def swag_method(seed: int, sets, device, results, out_path) -> None:
    """ood_fill.swag_unit with all three notions scored on the redrawn sample logits."""
    todo = [s for s in sets if not any(r["method"] == "swag" and r["seed"] == seed and r["ood_set"] == s
                                       and r["notion"] == "total" for r in results["rows"])]
    if not todo:
        print(f"SKIP swag seed{seed} (done)", flush=True)
        return
    import swag  # noqa: PLC0415
    import torchvision  # noqa: PLC0415
    from probly_benchmark import data as bench_data  # noqa: PLC0415
    run_dir = REB / "runs" / f"{of.SWAG_DATE}_wandb_swag_cifar10h_seed{seed}"
    with np.load(run_dir / "predictions.npz", allow_pickle=False) as blob:
        stored_logits = np.asarray(blob["logits"])
    with np.load(run_dir / "decomposition_cross_entropy.npz", allow_pickle=False) as dec:
        e_ref = np.asarray(dec["E_hat"], dtype=np.float64)
    gate = float(np.max(np.abs(entropy_nks(stored_logits, "epistemic") - e_ref)))
    if gate > of.EHAT_GATE_TOL:
        raise SystemExit(f"SWAG MI gate failed: {gate:.3e}")
    method_blob = torch.load(run_dir / "method.pth", map_location="cpu", weights_only=False)
    state = method_blob["swag_state"]
    state["deviations"] = [d.double() for d in state["deviations"]]
    sw = swag.SWAG.from_state_dict(state)
    model, base_cfg = of.build_model_from_artifact(REB / "artifacts" / f"base_resnet18_cifar10_{seed}_v0", device)
    dl = bench_data.get_data_train("cifar10", seed=seed, val_split=base_cfg["val_split"], batch_size=128, num_workers=0)
    g_bn = torch.Generator()
    bn_loader = torch.utils.data.DataLoader(dl.train.dataset, batch_size=512, shuffle=False, num_workers=8,
                                            pin_memory=True, generator=g_bn)
    pair = {}
    for ood_set in todo:
        id_loader, ood_loader = of.make_ood_pair(ood_set, seed)
        id_idx = np.asarray(id_loader.dataset.indices, dtype=np.int64)
        ood_inputs = of.cache_loader_inputs(ood_loader)
        pair[ood_set] = {"id_idx": id_idx, "ood_inputs": ood_inputs,
                         "ood_logits": np.zeros((ood_inputs.shape[0], 10, of.N_SWAG_SAMPLES), dtype=np.float32)}

    @torch.no_grad()
    def fwd(inputs, chunk=500):
        model.eval()
        return np.concatenate([model(inputs[lo:lo + chunk].to(device, non_blocking=True)).float().cpu().numpy()
                               for lo in range(0, inputs.shape[0], chunk)], axis=0)

    g_sample = torch.Generator().manual_seed(of.dseed("swag-sample", seed))
    dev = sw.deviation_matrix()
    t0 = time.time()
    for s in range(of.N_SWAG_SAMPLES):
        theta = sw.sample(scale=1.0, generator=g_sample, deviation_matrix=dev)
        swag.load_flat_params(model, theta)
        g_bn.manual_seed(of.dseed("swag-bn", seed, s))
        swag.update_bn(model, bn_loader, device)
        for info in pair.values():
            info["ood_logits"][:, :, s] = fwd(info["ood_inputs"])
        if s % 5 == 4:
            print(f"swag seed{seed}: sample {s + 1}/{of.N_SWAG_SAMPLES} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    for ood_set, info in pair.items():
        for n in NOTIONS:
            id_s = entropy_nks(stored_logits, n)[info["id_idx"]]
            ood_s = entropy_nks(info["ood_logits"], n)
            auroc = float(out_of_distribution_detection_auroc(id_s, ood_s))
            of.append_row(results, out_path, method="swag", seed=seed, ood_set=ood_set, notion=n, notion_used=n,
                          auroc=auroc, n_id=int(len(id_s)), n_ood=int(len(ood_s)), rep_kwargs={"samples": 30},
                          artifact=run_dir.name)
        print(f"swag seed{seed} {ood_set}: " + "  ".join(
            f"{n[:4]} {[r for r in results['rows'] if r['method'] == 'swag' and r['seed'] == seed and r['ood_set'] == ood_set and r['notion'] == n][-1]['auroc']:.3f}"
            for n in NOTIONS), flush=True)


def aggregate(out_dir: pathlib.Path) -> None:
    rows = []
    for f in sorted(out_dir.glob("ood_notions_seed*.json")):
        rows += json.load(open(f))["rows"]
    near, far = ("cifar100", "places365"), ("mnist", "svhn", "textures")
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["method"], r["notion"], r["ood_set"])].append(r["auroc"])
    methods = sorted({r["method"] for r in rows})
    used = {(r["method"], r["notion"]): r.get("notion_used", r["notion"]) for r in rows}
    lines = ["# CIFAR-10 pool: OOD AUROC by uncertainty notion (mean over seeds 1-3)", "",
             "near = cifar100, places365; far = mnist, svhn, textures. A notion in parentheses marks the",
             "benchmark's fallback (the method exposes no such component).", "",
             "| method | EU near | EU far | AU near | AU far | TU near | TU far |", "|---|---|---|---|---|---|---|"]
    table = {}
    for m in methods:
        cells = []
        for n in NOTIONS:
            for grp in (near, far):
                vals = [np.mean(by[(m, n, s)]) for s in grp if by.get((m, n, s))]
                v = float(np.mean(vals)) if len(vals) == len(grp) else None
                table[(m, n, grp)] = v
                tag = "" if used.get((m, n), n) == n else f" ({used[(m, n)][:4]})"
                cells.append(("-" if v is None else f"{v:.3f}") + tag)
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    from scipy.stats import spearmanr  # noqa: PLC0415
    lines += ["", "Rank agreement across methods between notions (Spearman):", ""]
    for grp, gname in ((near, "near"), (far, "far")):
        for a, b in (("epistemic", "aleatoric"), ("epistemic", "total"), ("aleatoric", "total")):
            ms = [m for m in methods if table.get((m, a, grp)) is not None and table.get((m, b, grp)) is not None]
            if len(ms) >= 4:
                rho = spearmanr([table[(m, a, grp)] for m in ms], [table[(m, b, grp)] for m in ms]).correlation
                lines.append(f"- {gname}: {a} vs {b}: rho = {rho:+.2f} (n={len(ms)})")
    (out_dir / "ood_notions.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, choices=(1, 2, 3))
    ap.add_argument("--methods", default=",".join(list(PANEL) + ["swag"]))
    ap.add_argument("--sets", default=",".join(of.OOD_SETS))
    ap.add_argument("--aggregate", action="store_true")
    args = ap.parse_args()
    if args.aggregate:
        aggregate(REB / "reports")
        return 0
    if args.seed is None:
        raise SystemExit("--seed required")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = REB / "reports" / f"ood_notions_seed{args.seed}.json"
    results = of.load_results(out_path) if out_path.exists() else {"rows": []}
    results.setdefault("rows", [])
    sets = args.sets.split(",")
    failures = []
    for label in args.methods.split(","):
        try:
            if label == "swag":
                swag_method(args.seed, sets, device, results, out_path)
            else:
                native_method(label, args.seed, sets, device, results, out_path)
        except Exception as exc:  # noqa: BLE001
            import traceback  # noqa: PLC0415
            traceback.print_exc()
            failures.append((label, repr(exc)))
            print(f"FAILED {label} seed{args.seed}: {exc!r}", flush=True)
    if failures:
        print("FAILURES:", failures)
    print(f"OOD NOTIONS seed{args.seed} COMPLETE ({len(results['rows'])} rows)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
