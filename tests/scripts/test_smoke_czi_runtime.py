import importlib.util
import os
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("smoke_czi_runtime", Path(__file__).resolve().parents[2] / "scripts/evaluation/smoke_czi_runtime.py")
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


def _rows(n):
    return [{"slide_id": f"s{i}", "width": 100 + i, "height": 100, "readable": "true"} for i in range(n)] + [
        {"slide_id": "bad", "width": 1, "height": 1, "readable": "false"}]


def test_pick_slides_is_deterministic_quantiles_and_skips_unreadable():
    a, b = smoke.pick_slides(_rows(41)), smoke.pick_slides(list(reversed(_rows(41))))
    assert [r["slide_id"] for r in a] == [r["slide_id"] for r in b] == ["s0", "s10", "s20", "s30", "s40"]
    assert smoke.pick_slides([]) == []
    assert [r["slide_id"] for r in smoke.pick_slides(_rows(2))] == ["s0", "s1"]


def test_compare_flags_every_disagreement():
    ours = dict(width=10, height=20, origin_x=-8, origin_y=0, mpp_x=0.111, mpp_y=0.113)
    good = dict(width=10, height=20, x0=-8, y0=0, mpp=0.112)
    assert smoke.compare(ours, good)["ok"]
    for bad in (dict(width=11), dict(height=19), dict(x0=0), dict(mpp=0.2)):
        assert not smoke.compare(ours, {**good, **bad})["ok"]
    assert not smoke.compare(ours, {**good, "mpp": None})["ok"]


@pytest.mark.real_read_only
def test_real_slide_interpretations_agree():
    root, tri = os.environ.get("EAF_WSI_ROOT"), os.environ.get("TRIDENT_REPO") or "/nonexistent"
    man = Path(root or "/nonexistent") / "manifests/pathobench_readiness_v1/surgen/surgen_manifest.csv"
    if not man.is_file() or not Path(tri).is_dir():
        pytest.skip("needs the real SURGEN manifest and a TRIDENT checkout (TRIDENT_REPO)")
    from src.wsi_pipeline import czi_reader
    if not czi_reader.backend_available():
        pytest.skip("pylibCZIrw not importable")
    import csv
    with open(man, newline="") as fh:
        r = smoke.pick_slides(list(csv.DictReader(fh)), quantiles=(0.0,))[0]
    p = Path(root) / r["raw_path"]
    assert smoke.compare(czi_reader.read_czi_metadata(p), smoke.trident_view(p, tri))["ok"]
