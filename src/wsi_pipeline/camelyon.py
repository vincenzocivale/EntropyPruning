"""CAMELYON16 / CAMELYON17 downstream evaluation helpers (labels, splits, annotations, tumour retention).

CPU only, no torch. Used by
  scripts/data/build_camelyon_manifests.py      (slides.csv + task tables)
  scripts/evaluation/evaluate_camelyon.py       (linear-probe heads, paired delta vs Full)
  scripts/analysis/camelyon_tumour_retention.py (fraction of annotated tumour kept by a tile selector)
See docs/camelyon_eval.md and docs/datasets/camelyon.md.

Conventions
- slide_id = file stem (``normal_001``, ``test_017``, ``patient_012_node_3``); one cache key per dataset
  (``camelyon16_v1``, ``camelyon17_v1``), so ids never collide.
- patient_id: CAMELYON16 has one slide per patient (patient_id = slide_id); CAMELYON17 ``patient_PPP``.
- Lesion strata: C16 ``class`` column of evaluation/reference.csv (negative / micro / macro); C17 slide label of
  stages.csv (negative / itc / micro / macro). Both are the official pathologist labels.
- Annotation geometry: ASAP XML, level-0 pixel coordinates; tumour = union(Tumor polygons) minus union(Exclusion).
"""
from __future__ import annotations

import csv
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

# CAMELYON16 README: annotations NOT exhaustive for these tumour slides -> excluded from retention analysis.
C16_NON_EXHAUSTIVE = frozenset(f"tumor_{i:03d}" for i in (10, 15, 18, 20, 25, 29, 33, 34, 44, 46, 51, 54, 55, 56,
                                                          67, 79, 85, 92, 95, 110))
C17_LABELS = ("negative", "itc", "micro", "macro")
C16_LABELS = ("negative", "micro", "macro")
# ASAP groups: CAMELYON16 uses "Tumor"/"Exclusion" and in a few files "_0"/"_1" (tumour) and "_2" (exclusion).
TUMOUR_GROUPS = frozenset({"tumor", "_0", "_1", "metastases"})
EXCLUSION_GROUPS = frozenset({"exclusion", "_2"})


# ----------------------------------------------------------------------------------------------- labels

@dataclass(frozen=True)
class SlideLabel:
    dataset: str          # camelyon16 | camelyon17
    slide_id: str
    patient_id: str
    center: int
    split: str            # c16: train | test ; c17: train (labelled) | test (unlabelled)
    lesion: str           # negative | itc | micro | macro | "" (unlabelled)
    has_annotation: bool

    @property
    def binary(self) -> int | None:
        if not self.lesion:
            return None
        return int(self.lesion != "negative")


def _rows(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def c16_labels(raw: Path) -> list[SlideLabel]:
    """reference.csv: image,type,class,center for all 399 slides. Split from the file prefix (official)."""
    raw = Path(raw)
    ann = {p.stem for p in (raw / "annotations").glob("*.xml")}
    out = []
    for r in _rows(raw / "evaluation" / "reference.csv"):
        sid = Path(r["image"]).stem
        lesion = str(r["class"]).strip().lower()
        if lesion not in C16_LABELS:
            raise ValueError(f"unexpected CAMELYON16 class {lesion!r} for {sid}")
        if (str(r["type"]).strip().lower() == "tumor") != (lesion != "negative"):
            raise ValueError(f"type/class disagree for {sid}: {r}")
        split = "test" if sid.startswith("test_") else "train"
        out.append(SlideLabel("camelyon16", sid, sid, int(r["center"]), split, lesion, sid in ann))
    return sorted(out, key=lambda s: s.slide_id)


_C17_RE = re.compile(r"^(patient_(\d{3}))_node_(\d)\.tif$")


def c17_labels(raw: Path, image_names: Iterable[str] | None = None) -> list[SlideLabel]:
    """stages.csv slide rows (500, patients 000-099) + the unlabelled test slides present on disk (lesion="")."""
    raw = Path(raw)
    ann = {p.stem for p in (raw / "annotations").glob("*.xml")}
    out: dict[str, SlideLabel] = {}
    for r in _rows(raw / "stages.csv"):
        m = _C17_RE.match(r["patient"])
        if not m:
            continue
        lesion = str(r["stage"]).strip().lower()
        if lesion not in C17_LABELS:
            raise ValueError(f"unexpected CAMELYON17 slide label {lesion!r} for {r['patient']}")
        sid = r["patient"][:-4]
        out[sid] = SlideLabel("camelyon17", sid, m.group(1), int(r["center"]), "train", lesion, sid in ann)
    for name in image_names or ():
        m = _C17_RE.match(Path(name).name)
        sid = Path(name).stem
        if m and sid not in out:
            out[sid] = SlideLabel("camelyon17", sid, m.group(1), (int(m.group(2)) % 100) // 20, "test", "", sid in ann)
    return sorted(out.values(), key=lambda s: s.slide_id)


# ----------------------------------------------------------------------------------------------- folds

def patient_grouped_folds(labels: Sequence[str], patients: Sequence[str], *, n_splits: int = 5, seed: int = 42) -> np.ndarray:
    """Fold id per slide: StratifiedGroupKFold (stratified on the multiclass label, grouped by patient)."""
    from sklearn.model_selection import StratifiedGroupKFold

    y = np.asarray(labels)
    g = np.asarray(patients)
    folds = np.full(len(y), -1, dtype=int)
    for k, (_, te) in enumerate(StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(y, y, g)):
        folds[te] = k
    if (folds < 0).any():
        raise RuntimeError("unassigned slides in fold split")
    for p in np.unique(g):  # invariant: a patient never spans folds
        if len(set(folds[g == p])) != 1:
            raise RuntimeError(f"patient {p} spans folds")
    return folds


# ----------------------------------------------------------------------------------------------- annotations

@dataclass(frozen=True)
class Annotation:
    tumour: list            # list[np.ndarray (k,2)] level-0 xy polygons
    exclusion: list


def parse_asap_xml(path: Path) -> Annotation:
    """ASAP XML -> tumour / exclusion polygons (level-0 x,y). Dots and polygons with <3 vertices are ignored."""
    root = ET.parse(str(path)).getroot()
    tum, exc = [], []
    for a in root.iter("Annotation"):
        group = str(a.get("PartOfGroup") or "").strip().lower()
        kind = str(a.get("Type") or "").strip().lower()
        if kind == "dot":
            continue
        pts = sorted(((int(c.get("Order") or 0), float(c.get("X")), float(c.get("Y"))) for c in a.iter("Coordinate")))
        if len(pts) < 3:
            continue
        xy = np.array([(x, y) for _, x, y in pts], dtype=np.float64)
        if group in TUMOUR_GROUPS:
            tum.append(xy)
        elif group in EXCLUSION_GROUPS:
            exc.append(xy)
    return Annotation(tum, exc)


def tumour_geometry(ann: Annotation):
    """shapely geometry: union(tumour) - union(exclusion); invalid rings repaired with make_valid."""
    import shapely
    from shapely.geometry import Polygon

    def union(polys):
        geoms = [shapely.make_valid(Polygon(p)) for p in polys]
        geoms = [g for g in geoms if not g.is_empty]
        return shapely.union_all(geoms) if geoms else shapely.GeometryCollection()

    t = union(ann.tumour)
    if ann.exclusion:
        t = t.difference(union(ann.exclusion))
    return t


def lesion_components(geom) -> list:
    """Individual lesions (polygonal parts) of a tumour geometry."""
    if geom.is_empty:
        return []
    return [g for g in getattr(geom, "geoms", [geom]) if g.area > 0]


def max_diameter_um(geom, mpp: float) -> float:
    """Largest lesion extent (max pairwise distance of the convex-hull vertices of any single lesion), in um."""
    best = 0.0
    for g in lesion_components(geom):
        hull = np.asarray(g.convex_hull.exterior.coords) if g.convex_hull.geom_type == "Polygon" else np.zeros((1, 2))
        if len(hull) > 1:
            d = np.sqrt(((hull[:, None, :] - hull[None, :, :]) ** 2).sum(-1)).max()
            best = max(best, float(d))
    return best * float(mpp)


def tnm_size_class(max_diam_um: float) -> str:
    """TNM cut-offs on the largest lesion: ITC <= 0.2 mm, micro 0.2-2 mm, macro > 2 mm (0 -> negative)."""
    if max_diam_um <= 0:
        return "negative"
    if max_diam_um <= 200:
        return "itc"
    if max_diam_um <= 2000:
        return "micro"
    return "macro"


def tile_tumour_area(coords: np.ndarray, tile_size_l0: float, geom) -> np.ndarray:
    """Tumour area (level-0 px^2) inside each square tile [x, x+s) x [y, y+s). coords: (N, 2) level-0 top-left xy."""
    import shapely

    coords = np.asarray(coords, dtype=np.float64)[:, :2]
    out = np.zeros(len(coords), dtype=np.float64)
    if geom.is_empty or len(coords) == 0:
        return out
    s = float(tile_size_l0)
    boxes = shapely.box(coords[:, 0], coords[:, 1], coords[:, 0] + s, coords[:, 1] + s)
    shapely.prepare(geom)
    hit = shapely.intersects(boxes, geom)
    if hit.any():
        out[hit] = shapely.area(shapely.intersection(boxes[hit], geom))
    return out


# ----------------------------------------------------------------------------------------------- retention

def retention_stats(tile_area: np.ndarray, kept: np.ndarray, tile_size_l0: float, *, min_frac: float = 0.0) -> dict:
    """Retention of annotated tumour by a tile subset.

    tile_area: (N,) tumour area per tile (level-0 px^2); kept: (N,) bool (or int indices).
    tumour tiles = tiles whose tumour fraction > min_frac (min_frac=0: any overlap).
    Returns kept fraction of all tiles (budget), of tumour tiles, of tumour area, and enrichment over random
    (= retained fraction / budget; 1.0 is what uniform random selection gives in expectation).
    """
    a = np.asarray(tile_area, dtype=np.float64)
    n = len(a)
    k = np.zeros(n, dtype=bool)
    kept = np.asarray(kept)
    if kept.dtype == bool:
        if len(kept) != n:
            raise ValueError("kept mask length != number of tiles")
        k = kept.copy()
    else:
        if len(kept) and (kept.min() < 0 or kept.max() >= n):
            raise ValueError("kept index out of range")
        k[kept.astype(int)] = True
    frac = a / float(tile_size_l0) ** 2
    tum = frac > min_frac
    budget = k.mean() if n else float("nan")
    tt = tum.sum()
    ta = a.sum()
    tile_ret = (k & tum).sum() / tt if tt else float("nan")
    area_ret = a[k].sum() / ta if ta > 0 else float("nan")
    return {
        "n_tiles": int(n), "n_kept": int(k.sum()), "budget": float(budget),
        "n_tumour_tiles": int(tt), "n_tumour_tiles_kept": int((k & tum).sum()),
        "tumour_tile_retention": float(tile_ret), "tumour_area_retention": float(area_ret),
        "tumour_tile_enrichment": float(tile_ret / budget) if tt and budget > 0 else float("nan"),
        "tumour_area_enrichment": float(area_ret / budget) if ta > 0 and budget > 0 else float("nan"),
        "tumour_area_fraction_of_tissue": float(ta / (n * float(tile_size_l0) ** 2)) if n else float("nan"),
        "any_tumour_tile_kept": bool((k & tum).any()) if tt else None,
    }


# ----------------------------------------------------------------------------------------------- metrics

def macro_auroc_ovr(y: np.ndarray, proba: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Macro one-vs-rest AUROC (classes = columns of proba). Classes absent from y are skipped."""
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y).astype(int)
    vals = []
    for c in range(proba.shape[1]):
        yc = (y == c).astype(int)
        if 0 < yc.sum() < len(yc):
            vals.append(roc_auc_score(yc, proba[:, c], sample_weight=weights))
    return float(np.mean(vals)) if vals else float("nan")


def paired_delta_multiclass_patient_clustered(y, patients, proba_a, proba_b, *, n_bootstrap: int = 2000, seed: int = 42):
    """Patient-clustered bootstrap of delta macro-AUROC-OvR (b - a). proba_*: (S, n, C) seed-stacked OOF probabilities;
    one patient draw per replicate shared by both arms and all seeds (multiplicities as sample weights)."""
    y = np.asarray(y).astype(int)
    pa, pb = np.asarray(proba_a, float), np.asarray(proba_b, float)
    if pa.ndim == 2:
        pa, pb = pa[None], pb[None]
    if pa.shape != pb.shape or pa.shape[1] != len(y):
        raise ValueError("proba shapes must be (S, n, C) and match y")
    uniq, pidx = np.unique(np.asarray(patients).astype(str), return_inverse=True)
    va = np.array([macro_auroc_ovr(y, pa[s]) for s in range(len(pa))])
    vb = np.array([macro_auroc_ovr(y, pb[s]) for s in range(len(pb))])
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(n_bootstrap):
        w = rng.multinomial(len(uniq), np.full(len(uniq), 1.0 / len(uniq)))[pidx].astype(float)
        m = w > 0
        if len(np.unique(y[m])) < 2:
            continue
        d = np.mean([macro_auroc_ovr(y[m], pb[s][m], w[m]) - macro_auroc_ovr(y[m], pa[s][m], w[m]) for s in range(len(pa))])
        if np.isfinite(d):
            reps.append(d)
    ci = np.percentile(reps, [2.5, 97.5]) if reps else (np.nan, np.nan)
    return {"metric": "macro_auroc_ovr", "value_a": float(va.mean()), "value_b": float(vb.mean()),
            "delta": float((vb - va).mean()), "ci_low": float(ci[0]), "ci_high": float(ci[1]),
            "n_valid": len(reps), "n_skipped": n_bootstrap - len(reps), "n_seeds": int(len(pa))}


def non_inferiority(ci_low: float, margin: float = 0.02) -> str:
    """docs/paper_plan.md: pass iff the lower 95% CI bound of delta exceeds -margin."""
    if not np.isfinite(ci_low):
        return "na"
    return "pass" if ci_low > -margin else "fail"
