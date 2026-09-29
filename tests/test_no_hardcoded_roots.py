"""Guard: no machine-specific absolute roots in tracked code/config; roots come from $EAF_WSI_ROOT."""
from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import pytest

from src.data.wsi.layout import StoreLayout

REPO_ROOT = Path(__file__).resolve().parents[1]
SUFFIXES = {".py", ".toml", ".yaml", ".yml", ".sh"}
PATTERN = ("/data2/home", "projects/imaging/data")
# Owned by other work streams / historical run records; tracked here as known leftovers.
ALLOWLIST = {
    "configs/experiments/registry.toml",
    "scripts/evaluation/evaluate_tile_thunder.py",
    "tests/test_no_hardcoded_roots.py",
}


def _tracked() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "src", "scripts", "configs", "tests"],
        cwd=REPO_ROOT, capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    return [f for f in out if Path(f).suffix in SUFFIXES and not f.startswith("scripts/runs/")]


def test_no_hardcoded_absolute_roots() -> None:
    offenders = []
    for rel in _tracked():
        if rel in ALLOWLIST:
            continue
        path = REPO_ROOT / rel
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if any(p in text for p in PATTERN):
            offenders.append(rel)
    assert not offenders, f"hard-coded roots found (use $EAF_WSI_ROOT / StoreLayout): {offenders}"


def test_downstream_wsi_level_honors_env(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("EAF_WSI_ROOT", str(tmp_path))
    assert StoreLayout.from_root().downstream_wsi_level == tmp_path.resolve() / "datasets/downstream/wsi_level"


def test_unset_root_errors_clearly(monkeypatch) -> None:
    monkeypatch.delenv("EAF_WSI_ROOT", raising=False)
    with pytest.raises(ValueError, match="EAF_WSI_ROOT"):
        StoreLayout.from_root()


@pytest.mark.parametrize("script", ["build_tcga_cptac_benchmark_labels", "build_cptac_pathobench_labels"])
def test_label_scripts_resolve_from_env(monkeypatch, tmp_path, script) -> None:
    monkeypatch.setenv("EAF_WSI_ROOT", str(tmp_path))
    spec = importlib.util.spec_from_file_location(script, REPO_ROOT / "scripts/data" / f"{script}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    base = tmp_path.resolve() / "datasets/downstream/wsi_level"
    if script.startswith("build_tcga"):
        assert mod._labels_root() == base
        assert mod._tcga_manifests() == base / "tcga_v1/manifests"
        monkeypatch.delenv("EAF_WSI_ROOT")
        with pytest.raises(ValueError, match="EAF_WSI_ROOT"):
            mod._labels_root()
    else:
        assert mod._roots()[0] == base
        assert mod._roots()[1] == base / "cptac_v1"
