"""OOD AUROC of SWAG and NatPN on the CIFAR-10 OOD pairs, with an MC-Dropout parity gate; also a library.

Runs in the benchmark environment, the environment of every bridge stage 1 (extended_bridge.py,
swag_controlled.py --phase train):

    PYTHONPATH=$EUEVAL_PROBLY_BENCH/src \
        $EUEVAL_PROBLY_BENCH/.venv/bin/python bridge/ood_fill.py --seed S

The benchmark checkout is needed rather than the fork-of-record: it provides the MNIST OOD set with its grayscale
handling in probly_benchmark/data.py, the canonical checkpoint builder _build_uncalibrated_model_from_checkpoint in
probly_benchmark/utils.py, collect_uncertainties, and the per-dataset `ood/{ds}/{measure}/{decomposition}/auroc` flow
that produced the OOD AUROCs logged on W&B (golden_ood_auroc in manifests/). ood_notions.py and cifar_se_mlp.py import
the helpers of this module (artifact loading, OOD pairs, result files, the SWAG redraw).

Per seed (--seed), three units:

  1. Parity gate (mc_dropout): the dropout_resnet18_cifar10_{seed}:v0 artifact (trained with dropout p = 0.5), the
     canonical builder, representer(model, num_samples=100) (the ood_detection setting of the method config), then the
     benchmark-native flow (get_data_ood(val_split=0.1, cal_split=0.0, batch_size=128) + collect_uncertainties(...,
     "epistemic", amp=True) + AUROC) on all five OOD sets, compared with the values logged for this artifact (rows
     mc_dropout_p05 of reports/controlled_table.csv, equal to the manifest's golden_ood_auroc of the dropout artifact;
     the rows mc_dropout belong to the base checkpoint with dropout inserted and are not the reference here). Warning
     at |delta| > 0.01, stop at |delta| > 0.03 (the Monte Carlo noise with S = 100 is about 0.002 in AUROC).

  2. NatPN: the natural_posterior_network_..._{seed}:v0 artifact (the version used for the CIFAR-10 runs),
     rep_kwargs={} (the method config has no ood_detection key), the same native flow on all five sets. No gate; the
     logged v0 values and the logged v1 places365 value are stored alongside for comparison.

  3. SWAG: redraws the 30 posterior samples exactly as swag_controlled.py does (SWAG.from_state_dict on method.pth with
     the deviations cast to double; scale=1.0; one torch.Generator seeded dseed("swag-sample", seed) for all 30 draws
     in order; per-sample BatchNorm re-estimation on the augmented 45k training subset, batch 512, shuffle False,
     num_workers=8, generator re-seeded dseed("swag-bn", seed, s) right before each pass), forwards each sample on the
     OOD side of every get_data_ood pair, and scores with the fork's epistemic quantity of a sampled representation
     (mutual information in nats, float32 softmax over K; see mi_nks).

     Gate: mi_nks applied to the stored logits of runs/20260728_wandb_swag_cifar10h_seed{s}/predictions.npz must match
     the stored E_hat of decomposition_cross_entropy.npz to <= 1e-5, which ties the score to the fork's mutual
     information. It runs before any GPU work.

     ID side: the ID subset of get_data_ood is Subset(cifar10_test, id_idx), with id_idx available as
     id_loader.dataset.indices. The stored predictions.npz logits cover the full test set in its native order under
     the same test transform (the benchmark's TRANSFORMS_TEST["cifar10"] == the TRANSFORM of swag_controlled.py,
     Resize(32) + ToImage + ToDtype + Normalize), so the ID scores of each pair are sliced from the full-test score
     vector, consistent with the stored SWAG run and cheaper. A per-sample fidelity check (a fresh forward of the
     first 512 test images against the stored logits[:512, :, s]) confirms that the redrawn weights and BatchNorm
     statistics are those behind the stored predictions (the tolerance covers cuDNN nondeterminism).

Output: rows {method, seed, ood_set, auroc, n_id, n_ood, gate} in reports/ood_fill_seed{seed}.json; finished
(method, ood_set) rows are skipped on a rerun.
"""

from __future__ import annotations
import paths as eueval_paths  # experiment paths from environment variables (experiments/common/paths.py)

import argparse
import csv
import hashlib
import json
import pathlib
import sys
import time

HOME = pathlib.Path.home()
REB = eueval_paths.WORKDIR
BENCH_SRC = eueval_paths.PROBLY_BENCH / "src"
BRIDGE = REB / "bridge"
for _p in (str(BENCH_SRC), str(BRIDGE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torchvision  # noqa: E402

import swag  # noqa: E402  (bridge/swag.py)
from probly.evaluation.ood import out_of_distribution_detection_auroc  # noqa: E402
from probly.representer import representer  # noqa: E402
from probly_benchmark import data as bench_data  # noqa: E402
from probly_benchmark import utils as bench_utils  # noqa: E402
from probly_benchmark.paths import DATA_PATH  # noqa: E402

OOD_SETS = ("cifar100", "svhn", "textures", "places365", "mnist")
# Effective hydra composition of configs/ood_detection.yaml for the cifar10
# runs (defaults list: _self_ FIRST, then recipe/method -> the recipe's
# @package _global_ keys override the yaml's own): val_split=0.1 and
# batch_size=128 come from recipe/resnet18_cifar10.yaml (the yaml's own
# batch_size: 512 is overridden); cal_split is absent -> 0.0; amp: true;
# measure "default", decomposition "epistemic"; cfg.seed = the artifact seed.
VAL_SPLIT = 0.1
CAL_SPLIT = 0.0
BATCH_SIZE = 128
AMP = True
MC_NUM_SAMPLES = 100  # configs/method/dropout.yaml ood_detection.num_samples

PARITY_WARN = 0.01
PARITY_ABORT = 0.03
EHAT_GATE_TOL = 1e-5
FIDELITY_WARN = 1e-3   # cudnn algo nondeterminism level
FIDELITY_ABORT = 0.05  # anything above this means a wrong RNG stream
SWAG_DATE = "20260728"
N_SWAG_SAMPLES = 30
FIDELITY_N = 512


def dseed(*parts) -> int:
    """swag_controlled.py's deterministic seed (blake2b, digest 8, mod 2^31)."""
    b = hashlib.blake2b("|".join(map(str, parts)).encode(), digest_size=8).digest()
    return int.from_bytes(b, "big") % (2**31)


def mi_nks(logits: np.ndarray, chunk: int = 2048) -> np.ndarray:
    """Epistemic score of the fork for an (N, K, S) logits tensor.

    The E_hat of cross_entropy_decomposition in probly.quantification.decomposition.classification: float32 softmax
    over the K axis, MI = H(mean_S p) - mean_S H(p) in nats, entropy via torch.special.entr (0 log 0 = 0). Checked at
    run time against the stored E_hat of the SWAG decomposition_cross_entropy.npz to <= 1e-5 (the gate of the SWAG
    unit).
    """
    out = np.empty(logits.shape[0], dtype=np.float64)
    for lo in range(0, logits.shape[0], chunk):
        t = torch.from_numpy(
            np.ascontiguousarray(logits[lo : lo + chunk].astype(np.float32, copy=False))
        )
        p = torch.softmax(t, dim=1)  # (n, K, S)
        total = torch.special.entr(p.mean(dim=2)).sum(dim=1)
        cond = torch.special.entr(p).sum(dim=1).mean(dim=1)
        out[lo : lo + chunk] = (total - cond).numpy()
    return out


# ----------------------------------------------------------------------
# result file (idempotent append)
# ----------------------------------------------------------------------

def load_results(path: pathlib.Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {"rows": [], "meta": {}}


def save_results(path: pathlib.Path, results: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(results, indent=1))
    tmp.replace(path)


def done_sets(results: dict, method: str) -> set[str]:
    return {r["ood_set"] for r in results["rows"] if r["method"] == method}


def append_row(results: dict, path: pathlib.Path, **row) -> None:
    row["timestamp_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    results["rows"].append(row)
    save_results(path, results)


# ----------------------------------------------------------------------
# references
# ----------------------------------------------------------------------

def load_reference(method_label: str, seed: int) -> dict[str, float]:
    """Per-set logged OOD AUROC from reports/controlled_table.csv."""
    ref: dict[str, float] = {}
    with open(REB / "reports/controlled_table.csv") as f:
        for row in csv.DictReader(f):
            if row["method"] == method_label and int(row["seed"]) == seed and row["loss"] == "cross_entropy":
                for s in OOD_SETS:
                    v = row.get(f"ood_auroc_{s}", "")
                    if v not in ("", None):
                        ref[s] = float(v)
    return ref


def load_manifest_golden_ood(method: str, seed: int, version: str) -> dict[str, float]:
    m = json.load(open(REB / "manifests/wandb_bridge_manifest.json"))
    for e in m["entries"]:
        if e["method"] == method and e["seed"] == seed and e["artifact"].endswith(f":{version}"):
            return dict(e.get("golden_ood_auroc") or {})
    return {}


# ----------------------------------------------------------------------
# shared helpers
# ----------------------------------------------------------------------

def build_model_from_artifact(art_dir: pathlib.Path, device: torch.device):
    pts = sorted(art_dir.glob("*.pt"))
    if len(pts) != 1:
        raise SystemExit(f"expected exactly one .pt in {art_dir}, found {len(pts)}")
    blob = torch.load(pts[0], map_location="cpu", weights_only=False)
    built = bench_utils._build_uncalibrated_model_from_checkpoint(blob, device)
    model = built[0] if isinstance(built, tuple) else built
    cfg = built[1] if isinstance(built, tuple) else blob["config"]
    return model, cfg


def make_ood_pair(ood_set: str, seed: int):
    """Benchmark-native leakage-safe equal-size ID/OOD loaders."""
    return bench_data.get_data_ood(
        "cifar10", ood_set, seed,
        val_split=VAL_SPLIT, cal_split=CAL_SPLIT, batch_size=BATCH_SIZE,
    )


def native_unit(
    method_name: str,
    model: torch.nn.Module,
    rep_kwargs: dict,
    seed: int,
    sets: list[str],
    device: torch.device,
    results: dict,
    out_path: pathlib.Path,
    reference: dict[str, float] | None,
    gate: bool,
) -> None:
    """Benchmark-native OOD flow: representer + per-batch epistemic + AUROC."""
    for ood_set in sets:
        if ood_set in done_sets(results, method_name):
            print(f"SKIP {method_name}/{ood_set} (already in {out_path.name})", flush=True)
            continue
        # ood_detection.py seeds once per (method, ood_dataset) process run.
        bench_utils.set_seed(seed)
        rep = representer(model, **rep_kwargs)
        id_loader, ood_loader = make_ood_pair(ood_set, seed)
        n_id = len(id_loader.dataset)
        n_ood = len(ood_loader.dataset)
        id_unc = (
            bench_utils.collect_uncertainties(rep, id_loader, device, "epistemic", AMP)
            .detach().cpu().numpy()
        )
        ood_unc = (
            bench_utils.collect_uncertainties(rep, ood_loader, device, "epistemic", AMP)
            .detach().cpu().numpy()
        )
        auroc = out_of_distribution_detection_auroc(id_unc, ood_unc)
        row_gate: dict = {"kind": "parity" if gate else "reference_only"}
        if reference and ood_set in reference:
            delta = auroc - reference[ood_set]
            row_gate.update(reference_auroc=reference[ood_set], delta=delta)
            if gate:
                row_gate["status"] = (
                    "ok" if abs(delta) <= PARITY_WARN
                    else ("warn" if abs(delta) <= PARITY_ABORT else "fail")
                )
        print(f"{method_name} seed{seed} {ood_set}: auroc {auroc:.5f} "
              f"(n={n_id}) gate={row_gate}", flush=True)
        append_row(results, out_path, method=method_name, seed=seed,
                   ood_set=ood_set, auroc=auroc, n_id=n_id, n_ood=n_ood,
                   gate=row_gate)
        if gate and row_gate.get("status") == "fail":
            raise SystemExit(
                f"PARITY GATE FAILED: {method_name} seed{seed} {ood_set} "
                f"auroc {auroc:.5f} vs logged {reference[ood_set]:.5f} "
                f"(|delta| {abs(row_gate['delta']):.4f} > {PARITY_ABORT}); "
                f"the native flow does not reproduce the logged values -- "
                f"NOT proceeding to NatPN/SWAG."
            )


# ----------------------------------------------------------------------
# SWAG unit
# ----------------------------------------------------------------------

def cache_loader_inputs(loader) -> torch.Tensor:
    """Materialize a loader's inputs once as one CPU float32 tensor."""
    chunks = [x for x, _ in loader]
    return torch.cat(chunks, dim=0)


def swag_unit(
    seed: int,
    sets: list[str],
    device: torch.device,
    results: dict,
    out_path: pathlib.Path,
) -> None:
    todo = [s for s in sets if s not in done_sets(results, "swag")]
    if not todo:
        print(f"SKIP swag seed{seed} (all sets already in {out_path.name})", flush=True)
        return

    run_dir = REB / "runs" / f"{SWAG_DATE}_wandb_swag_cifar10h_seed{seed}"
    with np.load(run_dir / "predictions.npz", allow_pickle=False) as blob:
        stored_logits = np.asarray(blob["logits"])  # (10000, 10, 30) float32
        stored_idx = np.asarray(blob["indices"])
    if stored_logits.shape != (10000, 10, N_SWAG_SAMPLES):
        raise SystemExit(f"unexpected stored logits shape {stored_logits.shape}")
    if not np.array_equal(stored_idx, np.arange(10000)):
        raise SystemExit("stored predictions are not in native test order")

    # ---- score-formula gate (CPU, before any GPU work) --------------------
    with np.load(run_dir / "decomposition_cross_entropy.npz", allow_pickle=False) as dec:
        e_ref = np.asarray(dec["E_hat"], dtype=np.float64)
    scores_full = mi_nks(stored_logits)
    ehat_max_diff = float(np.max(np.abs(scores_full - e_ref)))
    print(f"swag seed{seed}: E_hat gate max|mi_nks - stored E_hat| = "
          f"{ehat_max_diff:.3e} (tol {EHAT_GATE_TOL})", flush=True)
    if ehat_max_diff > EHAT_GATE_TOL:
        raise SystemExit(
            f"SWAG MI GATE FAILED: max abs diff {ehat_max_diff:.3e} > "
            f"{EHAT_GATE_TOL}; score formula is NOT the fork's E_hat -- abort."
        )

    # ---- posterior + base model + BN data (swag_controlled replication) --
    method_blob = torch.load(run_dir / "method.pth", map_location="cpu",
                             weights_only=False)
    if method_blob.get("kind") != "swag_posterior":
        raise SystemExit(f"unexpected method.pth kind: {method_blob.get('kind')}")
    state = method_blob["swag_state"]
    state["deviations"] = [d.double() for d in state["deviations"]]  # stored float32
    sw = swag.SWAG.from_state_dict(state)
    meta = json.loads((run_dir / "meta.json").read_text())
    proto = meta["protocol"]
    if (sw.rank, proto["swag_samples"], proto["swag_scale"]) != (proto["swag_rank_effective"], N_SWAG_SAMPLES, 1.0):
        raise SystemExit(f"protocol mismatch: rank {sw.rank} vs meta {proto}")

    base_dir = REB / "artifacts" / f"base_resnet18_cifar10_{seed}_v0"
    model, base_cfg = build_model_from_artifact(base_dir, device)
    n_flat = sum(p.numel() for p in model.parameters())
    if n_flat != sw.mean.numel():
        raise SystemExit(f"param count mismatch: model {n_flat} vs swag {sw.mean.numel()}")

    dl = bench_data.get_data_train("cifar10", seed=seed,
                                   val_split=base_cfg["val_split"],
                                   batch_size=128, num_workers=0)
    train_subset = dl.train.dataset  # augmented transform, Subset
    split_fp = hashlib.blake2b(
        np.asarray(sorted(train_subset.indices), dtype=np.int64).tobytes(),
        digest_size=8).hexdigest()
    if split_fp != proto["train_split"]["split_fingerprint"]:
        raise SystemExit(
            f"train split fingerprint mismatch: {split_fp} vs "
            f"{proto['train_split']['split_fingerprint']} -- BN data differs, "
            f"samples would NOT be bit-identical."
        )
    g_bn = torch.Generator()
    bn_loader = torch.utils.data.DataLoader(
        train_subset, batch_size=512, shuffle=False, num_workers=8,
        pin_memory=True, generator=g_bn)  # exact swag_controlled convention

    # Fidelity slice: first FIDELITY_N test images under the identical test
    # transform (TRANSFORMS_TEST['cifar10'] == swag_controlled's TRANSFORM).
    test_set = torchvision.datasets.CIFAR10(
        root=str(DATA_PATH), train=False, download=False,
        transform=bench_data.TRANSFORMS_TEST["cifar10"])
    guard = json.load(open(REB / "reports/verify_checkpoints_report.json"))["sample_guard"]
    if np.asarray(test_set.targets)[:100].tolist() != guard["labels_sha_first100"]:
        raise SystemExit("CIFAR-10 test order mismatch!")
    fid_inputs = torch.stack([test_set[i][0] for i in range(FIDELITY_N)])

    # OOD pairs: build loaders, recover ID subset indices, cache OOD inputs.
    pair_info: dict[str, dict] = {}
    for ood_set in todo:
        id_loader, ood_loader = make_ood_pair(ood_set, seed)
        id_subset = id_loader.dataset
        if not isinstance(id_subset, torch.utils.data.Subset):
            raise SystemExit(f"{ood_set}: ID side is not a Subset; indices not recoverable")
        id_idx = np.asarray(id_subset.indices, dtype=np.int64)
        # Prove the slice lines up: the subset's underlying dataset must be
        # the plain CIFAR-10 test set (len 10000) whose native order is the
        # stored predictions' order (checked by the label guard above).
        if len(id_subset.dataset) != 10000:
            raise SystemExit(f"{ood_set}: unexpected ID pool size {len(id_subset.dataset)}")
        sub_targets = np.asarray(id_subset.dataset.targets)[id_idx]
        if not np.array_equal(sub_targets[:200],
                              np.asarray([id_subset.dataset.targets[i] for i in id_idx[:200]])):
            raise SystemExit(f"{ood_set}: ID index/target cross-check failed")
        print(f"swag seed{seed} {ood_set}: caching OOD inputs "
              f"({len(ood_loader.dataset)} images)...", flush=True)
        ood_inputs = cache_loader_inputs(ood_loader)
        if ood_inputs.shape[0] != len(id_idx):
            raise SystemExit(f"{ood_set}: |OOD| {ood_inputs.shape[0]} != |ID| {len(id_idx)}")
        pair_info[ood_set] = {
            "id_idx": id_idx,
            "ood_inputs": ood_inputs,
            "ood_logits": np.zeros((ood_inputs.shape[0], 10, N_SWAG_SAMPLES),
                                   dtype=np.float32),
        }

    @torch.no_grad()
    def forward_chunks(inputs: torch.Tensor, chunk: int = 500) -> np.ndarray:
        model.eval()
        outs = []
        for lo in range(0, inputs.shape[0], chunk):
            x = inputs[lo : lo + chunk].to(device, non_blocking=True)
            outs.append(model(x).detach().float().cpu().numpy())
        return np.concatenate(outs, axis=0)

    # ---- bit-identical redraw + per-sample BN + OOD forwards -------------
    torch.backends.cudnn.benchmark = True
    g_sample = torch.Generator().manual_seed(dseed("swag-sample", seed))
    dev_matrix = sw.deviation_matrix()
    fidelity_max = []
    t0 = time.time()
    for s in range(N_SWAG_SAMPLES):
        theta = sw.sample(scale=1.0, generator=g_sample, deviation_matrix=dev_matrix)
        swag.load_flat_params(model, theta)
        g_bn.manual_seed(dseed("swag-bn", seed, s))
        swag.update_bn(model, bn_loader, device)
        fid = forward_chunks(fid_inputs)
        fmax = float(np.max(np.abs(fid - stored_logits[:FIDELITY_N, :, s])))
        fidelity_max.append(fmax)
        if fmax > FIDELITY_ABORT:
            raise SystemExit(
                f"SWAG FIDELITY FAILED at sample {s}: max|fresh - stored| "
                f"{fmax:.4f} > {FIDELITY_ABORT}; redrawn weights/BN are NOT "
                f"the stored posterior samples -- abort."
            )
        if fmax > FIDELITY_WARN:
            print(f"WARN swag seed{seed} sample {s}: fidelity max diff "
                  f"{fmax:.2e} > {FIDELITY_WARN} (cudnn-level expected)", flush=True)
        for ood_set, info in pair_info.items():
            info["ood_logits"][:, :, s] = forward_chunks(info["ood_inputs"])
        print(f"swag seed{seed}: sample {s + 1}/{N_SWAG_SAMPLES} done "
              f"(fidelity {fmax:.2e}, {(time.time() - t0) / 60:.1f} min)", flush=True)

    # ---- score + AUROC per pair -----------------------------------------
    gate_common = {
        "kind": "swag",
        "ehat_gate_max_abs_diff": ehat_max_diff,
        "ehat_gate_tol": EHAT_GATE_TOL,
        "fidelity_max_abs_diff_per_sample_max": float(max(fidelity_max)),
        "fidelity_n": FIDELITY_N,
        "split_fingerprint": split_fp,
        "id_scores": "sliced from stored predictions.npz via Subset.indices",
    }
    for ood_set, info in pair_info.items():
        ood_scores = mi_nks(info["ood_logits"])
        id_scores = scores_full[info["id_idx"]]
        auroc = out_of_distribution_detection_auroc(id_scores, ood_scores)
        n = int(len(info["id_idx"]))
        print(f"swag seed{seed} {ood_set}: auroc {auroc:.5f} (n={n})", flush=True)
        append_row(results, out_path, method="swag", seed=seed, ood_set=ood_set,
                   auroc=auroc, n_id=n, n_ood=n, gate=dict(gate_common))


# ----------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, required=True, choices=(1, 2, 3))
    ap.add_argument("--methods", default="mc_dropout,natpn,swag",
                    help="comma list of mc_dropout,natpn,swag")
    ap.add_argument("--sets", default=",".join(OOD_SETS))
    ap.add_argument("--out", default=None,
                    help="result JSON path (default reports/ood_fill_seed<seed>.json)")
    ap.add_argument("--device", default=None, help="cuda|cpu (default: auto)")
    args = ap.parse_args()

    seed = args.seed
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    sets = [s.strip() for s in args.sets.split(",") if s.strip()]
    bad = set(sets) - set(OOD_SETS)
    if bad:
        raise SystemExit(f"unknown ood sets: {bad}")
    device = torch.device(args.device) if args.device else (
        torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    out_path = pathlib.Path(args.out) if args.out else (
        REB / "reports" / f"ood_fill_seed{seed}.json")
    results = load_results(out_path)
    results["meta"] = {
        "protocol": {
            "flow": "benchmark-native get_data_ood + epistemic + AUROC",
            "checkout": str(BENCH_SRC),
            "val_split": VAL_SPLIT, "cal_split": CAL_SPLIT,
            "batch_size": BATCH_SIZE, "amp": AMP,
            "mc_num_samples": MC_NUM_SAMPLES,
            "seed_convention": "cfg.seed = artifact seed (set_seed per set)",
        },
        "device": str(device),
    }
    print(f"=== ood_fill seed={seed} methods={methods} sets={sets} "
          f"device={device} out={out_path} ===", flush=True)

    if "mc_dropout" in methods:
        ref = load_reference("mc_dropout_p05", seed)
        if set(ref) != set(OOD_SETS):
            raise SystemExit(f"mc_dropout_p05 reference incomplete for seed {seed}: {ref}")
        art = REB / "artifacts" / f"dropout_resnet18_cifar10_{seed}_v0"
        model, cfg = build_model_from_artifact(art, device)
        if cfg["method"]["name"] != "dropout" or cfg["method"]["params"].get("p") != 0.5:
            raise SystemExit(f"unexpected dropout artifact config: {cfg['method']}")
        native_unit("mc_dropout", model, {"num_samples": MC_NUM_SAMPLES}, seed,
                    sets, device, results, out_path, ref, gate=True)
        del model

    if "natpn" in methods:
        art = REB / "artifacts" / f"natural_posterior_network_resnet18_cifar10_{seed}_v0"
        model, cfg = build_model_from_artifact(art, device)
        if cfg["method"]["name"] != "natural_posterior_network":
            raise SystemExit(f"unexpected natpn artifact config: {cfg['method']}")
        ref_v0 = load_manifest_golden_ood("natural_posterior_network", seed, "v0")
        ref_v1 = load_manifest_golden_ood("natural_posterior_network", seed, "v1")
        reference = {k: v for k, v in ref_v0.items()}
        native_unit("natpn", model, {}, seed, sets, device, results, out_path,
                    reference, gate=False)
        # store the logged v1 places365 value alongside
        for r in results["rows"]:
            if r["method"] == "natpn" and r["ood_set"] == "places365":
                r["gate"]["reference_places365_v1"] = ref_v1.get("places365")
        save_results(out_path, results)
        del model

    if "swag" in methods:
        swag_unit(seed, sets, device, results, out_path)

    print(f"OOD FILL seed{seed} COMPLETE -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
