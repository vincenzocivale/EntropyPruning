"""CPU-only checks of the CPTAC_EXT helper scripts (no store, no slides)."""
import json

from scripts.evaluation import audit_cptac_ext_caches as ac
from scripts.evaluation import summarize_cptac_ext as sm
from scripts.evaluation import update_cptac_ext_readiness as ur


def test_cache_status_thresholds():
    assert ur.status(98, 100) == "complete" and ur.status(97, 100) == "partial" and ur.status(0, 100) == "absent" and ur.status(0, 0) == "absent"


def test_embedding_complete_requires_flag_and_array(tmp_path):
    d = tmp_path / "s1.npyd"
    d.mkdir()
    (d / "metadata.json").write_text(json.dumps({"complete": True}))
    assert not ur.embedding_complete(tmp_path, "s1")           # no slide_embedding.npy yet
    (d / "slide_embedding.npy").write_bytes(b"x")
    assert ur.embedding_complete(tmp_path, "s1") and not ur.embedding_complete(tmp_path, "s2")


def test_run_representation_from_cache_roots(tmp_path):
    for name, roots, want in (("a", {"eaf_keep15": {"cptac_ccrcc": "/x/caches/wsi_eaf/cptac_v1_ext/bl__eagle__k25_virchow2__none__meanpool",
                                                    "cptac_gbm": "/x/caches/wsi_eaf/cptac_v1_ext/bl__eagle__k25_virchow2__none__meanpool"}},
                              "bl__eagle__k25_virchow2__none__meanpool"),
                              ("b", {"eaf_keep15": {"cptac_ccrcc": "/x/caches/wsi_eaf/cptac_v1_ext/src01_keep15"}}, "src01_keep15")):
        run = tmp_path / name
        run.mkdir()
        (run / "run_provenance.json").write_text(json.dumps({"representation_b": "eaf_keep15", "cache_roots": {"full": {}, **roots}}))
        assert sm.run_representation(run) == want


def test_fmt_and_primary_metric():
    assert sm.fmt(None) == "n/a" and sm.fmt(0.12345) == "0.123"
    rows = [{"metric": "auprc", "metric_tier": "primary"}, {"metric": "auroc", "metric_tier": "primary"}, {"metric": "uno_c", "metric_tier": "secondary"}]
    assert sm.primary_metric(rows) == "auroc"


def test_audit_reports_every_missing_slide_with_reason(tmp_path):
    root = tmp_path
    (root / "manifests/cptac_v1_ext").mkdir(parents=True)
    (root / "manifests/cptac_v1_ext/slides.csv").write_text("slide_id,wsi_path,case_id,cohort\nS1,/a,c1,x\nS2,/b,c2,x\n")
    titan = root / "caches/wsi_eaf/cptac_v1_ext/titan"
    (titan / "S1.npyd").mkdir(parents=True)
    (titan / "S1.npyd/metadata.json").write_text(json.dumps({"complete": True}))
    (titan / "S1.npyd/slide_embedding.npy").write_bytes(b"x")
    (titan / "manifest.csv").write_text("slide_id,status,error\nS2,error,boom\n")
    res = ac.audit(root)
    assert res["A_full_titan"]["present"] == 1 and res["A_full_titan"]["missing"] == {"S2": "error boom"}
    assert res["B_eaf_src01_keep15"]["missing"] == {"S1": "no_record", "S2": "no_record"}
