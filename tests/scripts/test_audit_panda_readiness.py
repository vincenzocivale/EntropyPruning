import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from src.wsi_pipeline import panda_audit as pa
from tests.helpers.no_gpu import forbid_gpu

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.evaluation import audit_panda_readiness as scr  # noqa: E402


def _mk(tmp_path, n=60, n_local=20):
    root = tmp_path / "root"
    raw = root / "datasets/downstream/wsi_level/panda_v1"
    (raw / "wsi/train_images").mkdir(parents=True)
    (raw / "wsi/train_label_masks").mkdir()
    sp = root / "datasets/downstream/wsi_level/pathobench_v1/splits/panda/isup_grade"
    sp.mkdir(parents=True)
    ids = [f"{i:02x}{'a' * 30}" for i in range(n)]
    with open(sp / "k=all.tsv", "w") as f:
        f.write("case_id\tslide_id\tisup_grade\tfold_0\n")
        for i, s in enumerate(ids):
            f.write(f"{s}\t{s}\t{i % 6}\t{'test' if i % 5 == 0 else 'train'}\n")
    with open(raw / "train.csv", "w") as f:
        f.write("image_id,data_provider,isup_grade,gleason_score\n")
        for i, s in enumerate(ids + ["extra1"]):
            f.write(f"{s},{'radboud' if i % 2 else 'karolinska'},{i % 6},3+4\n")
    for s in ids[:n_local] + ["extra1"]:
        (raw / "wsi/train_images" / f"{s}.tiff").write_bytes(b"x" * 10)
    (raw / "wsi/train_label_masks" / f"{ids[0]}_mask.tiff").write_bytes(b"m")
    return root, ids


def test_classify_and_overlap():
    f = pa.classify_files(["a.tiff", "a_mask.tiff", "b.tiff", "b.tif", "notes.csv"])
    assert f["images"] == ["a", "b"] and f["n_mask_files"] == 1 and f["unrelated"] == ["notes.csv"]
    assert f["duplicate_image_ids"] == ["b"]
    o = pa.id_overlap({"a", "b", "z"}, {"a", "b", "c", "d"})
    assert o["n_local_in_official"] == 2 and o["n_missing"] == 2 and o["n_local_not_official"] == 1


def test_distance_and_perm_determinism():
    d = pa.distribution_distance([10, 10], [50, 50])
    assert d["tvd"] == 0 and d["chi2_gof"] == 0
    d2 = pa.distribution_distance([20, 0], [50, 50])
    assert d2["tvd"] == pytest.approx(0.5) and d2["cramers_v"] > 0
    codes = np.arange(200) % 4
    mask = np.zeros(200, bool)
    mask[np.flatnonzero(codes == 0)[:40]] = True
    a = pa.permutation_test(codes, 40, 4, 1, 200, mask)
    b = pa.permutation_test(codes, 40, 4, 1, 200, mask)
    assert a == b and a["p_value"] < 0.05


def test_end_to_end_no_gpu_no_outside_writes(tmp_path, monkeypatch):
    with forbid_gpu(monkeypatch):
        root, ids = _mk(tmp_path)
        before = {p for p in tmp_path.rglob("*")}
        out = root / "results/audits/panda_readiness"
        r = scr.run(root, out, n_perm=50, seed=3)
    assert r["id_overlap"]["n_local_not_official"] == 1
    assert r["files"]["n_mask_files"] == 1 and r["files"]["n_image_files"] == 21
    with open(out / "panda_missing_manifest.csv") as f:
        m = list(csv.DictReader(f))
    assert len(m) == 60 - 20 == r["n_missing_manifest_rows"]
    assert not {x["slide_id"] for x in m} & set(ids[:20])
    assert sum(v["local"] for v in r["split"]["roles"].values()) == 20
    tab = list(csv.DictReader(open(out / "panda_readiness_audit.csv")))
    assert any(x["row_type"] == "role_x_class" for x in tab)
    new = {p for p in tmp_path.rglob("*")} - before
    assert all(str(p).startswith(str(root / "results")) for p in new)
    assert json.load(open(out / "panda_readiness_audit.json"))["provenance"]["cpu_only"]
