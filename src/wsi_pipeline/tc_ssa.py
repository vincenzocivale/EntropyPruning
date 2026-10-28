"""TC-SSA (Chen, Yang, Xu; arXiv:2603.01143) as an "original only", per-task trained competitor.

The official model (third_party/tc_ssa, vendored verbatim @ fbadc98, MIT) routes all N patch features of a bag into
K=32 slots (linear gate, softmax, top-2), each slot = routing-weighted mean of its patches -> per-slot expert MLP ->
mean over slots -> MLP classifier. Aux loss = switch + 0.5 entropy + z-loss, weight lambda.

It has no frozen slide embedding: it is trained on every fold of the frozen panel protocol
(``pathobench_panel.REP_FITTERS``), so folds, samples, aggregation, metrics, bootstrap and the result schema are the
panel's own. Training recipe = the official MIL recipe (tools/train.py + README "MIL Classification"):
batch 1 slide, grad accumulation 8, AdamW lr 1e-4 wd 1e-5, CE + 0.1 aux, ReduceLROnPlateau on validation AUC
(factor 0.5, patience 5, min 1e-6), early stopping patience 15 on validation AUC, <= 100 epochs, best-AUC checkpoint,
fp16 AMP on CUDA. Deviation (needed, documented): the official script validates on its test csv; here validation is an
inner case-grouped stratified 20% of the fold's TRAIN samples (StratifiedGroupKFold(5) fold 0), the test fold is only
predicted with the best checkpoint (as tools/train_panda.py does).

Features = the official MIL ones: UNI v1 (ViT-L/16, 1024-d CLS) on 256 px @ 20x tiles, Resize 224 + ImageNet norm
(``baseline_external.REFERENCES["uni"]``), cached at caches/tile_eaf/<key>/uni@0.5mpp by
``scripts/features/cache_lowres_tiles.py --encoder uni --target-mpp 0.5`` (2x2 split of the TRIDENT 512 px @ 20x tiles).
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

REP_ID = "bl__tc_ssa__slots32__none__mil"
UPSTREAM = {"repo": "https://github.com/OzzyChen97/TC-SSA", "commit": "fbadc985b6c91449e4e401f2f16e437367b4f76c",
            "license": "MIT", "paper": "arXiv:2603.01143", "vendored": "third_party/tc_ssa"}
#: Official values (README "Model Configuration" + MIL command; tools/train.py argparse defaults).
HPARAMS: dict[str, Any] = {
    "num_slots": 32, "top_k": 2, "expert_hidden_dim": 512, "expert_dropout": 0.25, "classifier_hidden": 512,
    "classifier_dropout": 0.3, "aux_loss_weight": 0.1, "num_epochs": 100, "lr": 1e-4, "weight_decay": 1e-5,
    "optimizer": "adamw", "grad_accum_steps": 8, "scheduler": "plateau", "lr_patience": 5, "lr_factor": 0.5,
    "min_lr": 1e-6, "early_stopping_patience": 15, "early_stopping_min_delta": 0.0, "use_amp_on_cuda": True,
    "inner_val_folds": 5,  # ours: validation = 1/5 of the fold's train samples (case-grouped, stratified)
}
#: Panel datasets in TC-SSA's scope (user decision 2026-10-09; Valentino tasks fail eligibility, TCGA has no tiles).
DATASETS = ("bracs", "mut_het_rcc", "ucla_lung")
TILE_SUBDIR = "uni@0.5mpp"
INPUT_DIM = 1024  # UNI v1
ENCODER = "UNI v1 (MahmoodLab/UNI ViT-L/16, 1024-d CLS), 256 px @ 20x (2x2 split of the TRIDENT 512 px tiles), " \
          "Resize 224 + ImageNet norm, fp16 cache"


def tile_dir(caches_root: Path, cache_key: str) -> Path:
    return Path(caches_root) / "tile_eaf" / cache_key / TILE_SUBDIR


def tile_available(cache_dir: Path, slide_id: str) -> bool:
    p = Path(cache_dir) / f"{slide_id}.npyd"
    try:
        return bool(json.loads((p / "metadata.json").read_text()).get("complete")) and (p / "tile_embeddings.npy").is_file()
    except (OSError, ValueError):
        return False


def load_tiles(cache_dir: Path, slide_id: str) -> np.ndarray:
    return np.load(Path(cache_dir) / f"{slide_id}.npyd" / "tile_embeddings.npy")


def build_model(n_classes: int, input_dim: int, num_slots: int = HPARAMS["num_slots"]):
    from third_party.tc_ssa import build_model as official

    return official("moe", num_classes=n_classes, input_dim=input_dim, num_slots=num_slots)


def bag_auc(y: np.ndarray, P: np.ndarray) -> float:
    """Official compute_metrics AUC: binary on P[:,1]; multiclass = mean one-vs-rest AUC over present classes; 0.0 if undefined."""
    from sklearn.metrics import roc_auc_score

    try:
        if P.shape[1] == 2:
            return float(roc_auc_score(y, P[:, 1])) if len(set(y.tolist())) == 2 else 0.0
        aucs = [roc_auc_score(y == c, P[:, c]) for c in range(P.shape[1]) if 0 < (y == c).sum() < len(y)]
        return float(np.mean(aucs)) if aucs else 0.0
    except ValueError:
        return 0.0


def inner_split(y: np.ndarray, groups: np.ndarray, seed: int, n_folds: int = HPARAMS["inner_val_folds"]):
    """(train, val) positions inside the fold's train set: StratifiedGroupKFold fold 0 (no case in both)."""
    from sklearn.model_selection import StratifiedGroupKFold

    n_folds = max(2, min(n_folds, len(set(groups.tolist())), int(np.bincount(y).max())))  # tiny-set guard only
    tr, va = next(StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, groups))
    assert not set(groups[tr]) & set(groups[va])
    return tr, va


def _predict(model, bags, device, amp) -> np.ndarray:
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for b in bags:
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits, _ = model(b.to(device).float().unsqueeze(0))
            out.append(torch.softmax(logits.float(), dim=1)[0].cpu().numpy())
    return np.stack(out).astype(np.float64)


def train_predict(bags_tr: Sequence, y_tr: np.ndarray, bags_va: Sequence, y_va: np.ndarray, bags_te: Sequence,
                  n_classes: int, *, seed: int, device: str = "cpu", hp: Mapping[str, Any] | None = None) -> tuple[np.ndarray, dict]:
    """Official MIL loop (tools/train.py train_epoch/validate/main) -> (test proba (n_te, K) of the best-val-AUC model, log)."""
    import torch

    hp = {**HPARAMS, **(hp or {})}
    dev = torch.device(device)
    amp = bool(hp["use_amp_on_cuda"]) and dev.type == "cuda"
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    model = build_model(n_classes, int(bags_tr[0].shape[1]), hp["num_slots"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=hp["lr_factor"], patience=hp["lr_patience"],
                                                       min_lr=hp["min_lr"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ce = torch.nn.CrossEntropyLoss()
    acc_steps, lam = int(hp["grad_accum_steps"]), float(hp["aux_loss_weight"])
    best_auc, best_state, best_epoch, es_best, es_count = 0.0, None, 0, None, 0
    t0, epoch = time.time(), 0
    for epoch in range(1, int(hp["num_epochs"]) + 1):
        model.train()
        opt.zero_grad()
        order = rng.permutation(len(bags_tr))
        for step, i in enumerate(order, 1):
            label = torch.as_tensor([int(y_tr[i])], device=dev)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                logits, aux = model(bags_tr[i].to(dev).float().unsqueeze(0))
                loss = (ce(logits.float(), label) + lam * aux) / acc_steps
            scaler.scale(loss).backward()
            if step % acc_steps == 0:
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
        if len(order) % acc_steps:
            scaler.step(opt)
            scaler.update()
            opt.zero_grad()
        auc = bag_auc(np.asarray(y_va), _predict(model, bags_va, dev, amp))
        if auc > best_auc:  # official: strict >, initial best 0.0
            best_auc, best_epoch = auc, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        sched.step(auc)
        if es_best is None or auc > es_best + hp["early_stopping_min_delta"]:  # official EarlyStopping(mode="max")
            es_best, es_count = auc, 0
        else:
            es_count += 1
            if es_count >= hp["early_stopping_patience"]:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    P = _predict(model, bags_te, dev, amp)
    return P, {"epochs_run": epoch, "best_epoch": best_epoch, "best_val_auc": best_auc, "train_seconds": round(time.time() - t0, 2),
               "final_lr": opt.param_groups[0]["lr"], "amp": amp, "n_train": len(bags_tr), "n_val": len(bags_va), "n_test": len(bags_te)}


class TcSsaFitter:
    """``pathobench_panel.REP_FITTERS`` entry: trains TC-SSA on the fold's train samples, predicts its test samples.
    A sample's bag = the UNI tiles of all its slides, concatenated (case-level tasks)."""

    def __init__(self, dirs: Mapping[str, Path], *, device: str = "cpu", hp: Mapping[str, Any] | None = None,
                 log_path: Path | None = None, loader: Callable[[Path, str], np.ndarray] = load_tiles):
        self.dirs, self.device, self.hp, self.log_path, self.loader = dict(dirs), device, dict(hp or {}), log_path, loader
        self._mem: dict[tuple[str, str], Any] = {}

    def bag(self, dataset: str, slide_ids: Sequence[str]):
        import torch

        for s in slide_ids:
            if (dataset, s) not in self._mem:
                self._mem[(dataset, s)] = torch.from_numpy(np.asarray(self.loader(self.dirs[dataset], s), dtype=np.float16))
        return torch.cat([self._mem[(dataset, s)] for s in slide_ids])

    def __call__(self, dataset, tbl, tr, te, y_tr, n_classes, seed):
        groups = np.array([tbl.case_ids[i] for i in tr])
        itr, iva = inner_split(np.asarray(y_tr), groups, seed)
        bags = lambda idx: [self.bag(dataset, tbl.slide_ids[i]) for i in idx]  # noqa: E731
        P, log = train_predict(bags(tr[itr]), y_tr[itr], bags(tr[iva]), y_tr[iva], bags(te), n_classes, seed=seed,
                               device=self.device, hp=self.hp)
        if self.log_path is not None:
            with Path(self.log_path).open("a") as fh:
                test_sha = hashlib.sha256("\n".join(tbl.sample_ids[i] for i in te).encode()).hexdigest()[:16]
                fh.write(json.dumps({"dataset": dataset, "test_samples_sha256_16": test_sha, "seed": seed, **log}) + "\n")
        return P, True  # no scaler: "scaler fit on train only" holds trivially


@contextlib.contextmanager
def installed(fitter: TcSsaFitter, rep: str = REP_ID):
    """Register the fitter for ``rep`` and let the panel's availability probe see tile caches (restored on exit)."""
    from src.wsi_pipeline import pathobench_panel as pp

    orig = pp.embedding_available
    tile_dirs = {Path(d) for d in fitter.dirs.values()}
    pp.embedding_available = lambda d, s: tile_available(d, s) if Path(d) in tile_dirs else orig(d, s)
    pp.REP_FITTERS[rep] = fitter
    try:
        yield
    finally:
        pp.embedding_available = orig
        pp.REP_FITTERS.pop(rep, None)


def placeholder_embedding(tile_dirs: Sequence[Path]) -> Callable[[Path, str], np.ndarray | None]:
    """Panel ``load_embedding``: TC-SSA dirs get a 1-d placeholder (never used: the fitter reads the tiles)."""
    from src.wsi_pipeline import pathobench_panel as pp

    tile_dirs = {Path(d) for d in tile_dirs}
    return lambda d, s: (np.zeros(1, np.float32) if tile_available(d, s) else None) if Path(d) in tile_dirs else pp.load_slide_embedding(d, s)


def timing_model(n_classes: int = 2, input_dim: int = INPUT_DIM):
    """Randomly initialised TC-SSA of the official size (cost does not depend on the weights)."""
    return build_model(n_classes, input_dim).eval()
