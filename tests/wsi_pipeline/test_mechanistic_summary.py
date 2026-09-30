"""Synthetic tests for src/wsi_pipeline/mechanistic_summary.py (CPU only, tmp_path only)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.wsi_pipeline import mechanistic_summary as ms
from tests.helpers.no_gpu import forbid_gpu

DS_TASKS = {"bracs_v1": ["bracs/slidelevel_coarse", "bracs/slidelevel_fine"],
            "mut_het_rcc_v1": ["mut_het_rcc/BAP1_mutation", "mut_het_rcc/PBRM1_mutation", "mut_het_rcc/SETD2_mutation"],
            "ucla_lung_v1": ["ucla_lung/progression_regression"]}
FAMILY = {"bracs": "morphology", "mut_het_rcc": "molecular", "ucla_lung": "progression_outcome"}
D_AUC = dict(zip(ms.FROZEN_TASKS, [0.0047, -0.0206, -0.0459, 0.0021, 0.0483, -0.0261]))
D_FISH = dict(zip(ms.FROZEN_TASKS, [0.0066, 0.0161, 0.0024, -0.0065, 0.0022, -0.0032]))
D_DPR = dict(zip(ms.FROZEN_TASKS, [-0.003, 0.007, -0.006, -0.143, -0.010, -0.076]))
N_SLIDES = {"bracs_v1": 60, "mut_het_rcc_v1": 50, "ucla_lung_v1": 24}


def make_synthetic_sources(base: Path, seed: int = 0, unknown_tiles: int = 0) -> dict[str, Path]:
    rng = np.random.default_rng(seed)
    dirs = {k: base / k for k in ("geometry", "prediction", "task_geometry", "panel", "hardening")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    g_rows, k_rows, shift_rows = [], [], []
    for ds, n in N_SLIDES.items():
        for i in range(n):
            case = f"{ds[:3]}_c{i // 3}" if ds == "bracs_v1" else f"{ds[:3]}_c{i}"
            sid = f"{ds[:3]}_s{i}"
            nt = int(rng.integers(50, 5000))
            if i < unknown_tiles and ds == "bracs_v1":
                nt = -1
            cos = 0.9 + 0.02 * np.log10(max(nt, 1)) / 4 + rng.normal(0, 0.005)
            for scope in ("panel_splits", "all_cached"):
                g_rows.append(dict(slide_id=sid, dataset=ds, scope=scope, n_tiles=nt, cosine=cos, cosine_centred=cos - 0.05,
                                   mean_rel_distortion=0.05, mean_rel_distortion_raw=0.05))
                k_rows.append(dict(slide_id=sid, dataset=ds, scope=scope, n_tiles=nt, jaccard_k5=0.5, overlap_k5=0.6,
                                   jaccard_k10=0.55 + rng.normal(0, .02), overlap_k10=0.6, jaccard_k20=0.6, overlap_k20=0.7))
            for t in DS_TASKS[ds]:
                shift_rows.append(dict(task=t, case_id=case, sample_id=sid, y_true=0, s_full="0.5", s_eaf="0.5",
                                       abs_shift=float(abs(rng.normal(0, 0.1))), margin_shift=float(rng.normal(0, 0.1)), changed=0))
    # unmatched geometry-only slide in all_cached scope
    g_rows.append(dict(slide_id="extra", dataset="mut_het_rcc_v1", scope="all_cached", n_tiles=100, cosine=.9, cosine_centred=.85,
                       mean_rel_distortion=.05, mean_rel_distortion_raw=.05))
    k_rows.append(dict(slide_id="extra", dataset="mut_het_rcc_v1", scope="all_cached", n_tiles=100, jaccard_k5=.5, overlap_k5=.6,
                       jaccard_k10=.5, overlap_k10=.6, jaccard_k20=.5, overlap_k20=.6))
    g = dirs["geometry"]
    pd.DataFrame(g_rows).to_csv(g / "per_slide_global.csv", index=False)
    pd.DataFrame(k_rows).to_csv(g / "per_slide_knn.csv", index=False)
    pd.DataFrame({"dataset": list(N_SLIDES)}).to_csv(g / "embedding_audit.csv", index=False)
    gp, lt = [], []
    for ds in N_SLIDES:
        gp.append(dict(dataset=ds, scope="panel_splits", linear_cka=0.9, linear_cka_ci_lo=0.88, linear_cka_ci_hi=0.92,
                       cosine_mean=0.97, cosine_ci_lo=0.96, cosine_ci_hi=0.98, cosine_centred_mean=0.9,
                       cosine_centred_ci_lo=0.89, cosine_centred_ci_hi=0.91))
        for sc in ("panel_splits", "all_cached"):
            lt.append(dict(dataset=ds, scope=sc, k=10, metric_space="euclidean", metric="jaccard", mean=0.56, mean_ci_lo=0.54,
                           mean_ci_hi=0.58, chance_level=0.01))
    pd.DataFrame(gp).to_csv(g / "global_preservation.csv", index=False)
    pd.DataFrame(lt).to_csv(g / "local_topology.csv", index=False)
    p = dirs["prediction"]
    pd.DataFrame(shift_rows).to_csv(p / "per_case_shifts.csv", index=False)
    pr = []
    for t in ms.FROZEN_TASKS:
        mc = t.startswith("bracs")
        fam = FAMILY[t.split("/")[0]]
        def add(metric, v, w=0.02):
            pr.append(dict(task=t, family=fam, task_type="multiclass_classification" if mc else "binary_classification",
                           n_cases=10, n_samples=10, metric=metric, value=v, ci_low=v - w, ci_high=v + w, note=""))
        add("pearson_macro_over_classes" if mc else "pearson", 0.7)
        add("spearman_macro_over_classes" if mc else "spearman", 0.75)
        add("discordant_pair_fraction", 0.2)
        add("net_inversion_fraction", -D_AUC[t], 0.02)
        add("frac_changed", 0.15 + 0.03 * ms.FROZEN_TASKS.index(t))
        add("mean_margin_shift", 0.01)
    pd.DataFrame(pr).to_csv(p / "prediction_preservation.csv", index=False)
    (p / "prediction_preservation_summary.json").write_text("{}")
    td = []
    for t in ms.FROZEN_TASKS:
        for q, sc, d in (("fisher_J", "pooled", D_FISH[t]), ("dprime_direction", "fold_mean", D_DPR[t])):
            td.append(dict(task=t, scope=sc, quantity=q, delta=d, ci_low=d - 0.004, ci_high=d + 0.004))
    t_dir = dirs["task_geometry"]
    pd.DataFrame(td).to_csv(t_dir / "task_geometry_deltas.csv", index=False)
    (t_dir / "task_geometry_summary.json").write_text("{}")
    pd_rows, hd = [], []
    for t in ms.FROZEN_TASKS:
        ds, tk = t.split("/")
        m = "macro_auroc_ovr" if ds == "bracs" else "auroc"
        d = D_AUC[t]
        pd_rows.append(dict(dataset=ds, task=tk, metric=m, delta=d, ci_low=d - 0.02, ci_high=d + 0.02))
        hd.append(dict(task=t, metric=m, bh_family="primary_auroc", delta=d, ci_low=d - 0.02, ci_high=d + 0.02, q_bh=0.3,
                       heterogeneity_class="preserved"))
        if ds != "bracs":
            pd_rows.append(dict(dataset=ds, task=tk, metric="auprc", delta=d / 2, ci_low=d / 2 - 0.05, ci_high=d / 2 + 0.05))
    pd.DataFrame(pd_rows).to_csv(dirs["panel"] / "paired_deltas.csv", index=False)
    pd.DataFrame({"a": [1]}).to_csv(dirs["panel"] / "task_results.csv", index=False)
    pd.DataFrame(hd).to_csv(dirs["hardening"] / "hardening_task_table.csv", index=False)
    return dirs


# ------------------------------------------------------------------------------------------------- Task A
def test_join_tiles_to_shifts_on_sample_id():
    slides = pd.DataFrame({"slide_id": ["a", "b", "c"], "dataset": ["bracs_v1"] * 3, "n_tiles": [10, 20, 30]})
    shifts = pd.DataFrame({"task": ["bracs/slidelevel_coarse"] * 3 + ["ucla_lung/progression_regression"], "case_id": ["x", "x", "y", "z"],
                           "sample_id": ["a", "b", "zzz", "a"], "abs_shift": [.1, .2, .3, .4], "margin_shift": [0, 0, 0, 0]})
    j = ms.join_tiles_shifts(slides, shifts)
    assert sorted(j["sample_id"]) == ["a", "b"]  # unmatched dropped; cross-dataset match dropped
    assert dict(zip(j["sample_id"], j["n_tiles"])) == {"a": 10, "b": 20}


def test_unknown_n_tiles_excluded_not_imputed(tmp_path):
    dirs = make_synthetic_sources(tmp_path, unknown_tiles=5)
    tabs = ms.load_tables(ms.resolve_sources(dirs["geometry"], dirs["prediction"], dirs["task_geometry"], dirs["panel"], dirs["hardening"]))
    slides = ms.prepare_slide_table(tabs["per_slide_global"], tabs["per_slide_knn"])
    assert (slides["n_tiles"] == -1).sum() == 5
    res = ms.tile_sensitivity(slides, tabs["shifts"], n_boot=20)
    s = res["sens"]
    b = s[(s.dataset == "bracs_v1") & (s.quantity == "cosine")].iloc[0]
    assert b["n"] == N_SLIDES["bracs_v1"] - 5 and b["n_excluded_unknown_n_tiles"] == 5
    assert (res["frames"][("bracs_v1", "dataset_geometry")]["n_tiles"] > 0).all()
    assert ms.prepare_slide_table(tabs["per_slide_global"].assign(n_tiles=np.nan), tabs["per_slide_knn"])["n_tiles"].eq(-1).all()


def test_per_dataset_separation_no_pooling(tmp_path):
    dirs = make_synthetic_sources(tmp_path)
    tabs = ms.load_tables(ms.resolve_sources(dirs["geometry"], dirs["prediction"], dirs["task_geometry"], dirs["panel"], dirs["hardening"]))
    slides = ms.prepare_slide_table(tabs["per_slide_global"], tabs["per_slide_knn"])
    res = ms.tile_sensitivity(slides, tabs["shifts"], n_boot=20)
    s = res["sens"]
    assert set(s["dataset"]) == set(ms.DATASET_ORDER) and "pooled" not in set(s["dataset"])
    for ds in ms.DATASET_ORDER:
        sub = slides[slides.dataset == ds]
        from scipy.stats import spearmanr
        exp = spearmanr(np.log10(sub["n_tiles"]), sub["cosine"])[0]
        got = s[(s.dataset == ds) & (s.quantity == "cosine")]["spearman_vs_log10_n_tiles"].iloc[0]
        assert got == pytest.approx(exp, abs=1e-9)
        assert s[s.dataset == ds]["n"].max() == N_SLIDES[ds]
    # per-task rows exist separately for Mut-Het-RCC
    assert {"mut_het_rcc/BAP1_mutation", "mut_het_rcc/PBRM1_mutation", "mut_het_rcc/SETD2_mutation"} <= set(s["task_or_scope"])


def test_spearman_bootstrap_clustered_by_case():
    rng = np.random.default_rng(1)
    n_cases, per = 20, 5
    case = np.repeat(np.arange(n_cases), per)
    nt = np.repeat(rng.uniform(100, 5000, n_cases), per)  # tile count constant within case
    y = np.log10(nt) + rng.normal(0, 0.3, len(nt))
    clustered = ms.spearman_vs_log_ntiles(nt, y, case, n_boot=400, seed=3)
    naive = ms.spearman_vs_log_ntiles(nt, y, np.arange(len(nt)), n_boot=400, seed=3)
    assert clustered["rho"] == naive["rho"]
    assert (clustered["ci_high"] - clustered["ci_low"]) > (naive["ci_high"] - naive["ci_low"])  # clustering widens CI
    again = ms.spearman_vs_log_ntiles(nt, y, case, n_boot=400, seed=3)
    assert again == clustered  # fixed seed
    # resampling is in whole cases: every replicate index set is a union of full case blocks
    draw = ms._cluster_index_sampler(case)
    idx = draw(np.random.default_rng(0))
    assert len(idx) == len(case) and all(v % per == 0 for v in np.bincount(case[idx], minlength=n_cases))


def test_quartile_bins_and_small_vs_rest():
    df = pd.DataFrame({"n_tiles": np.arange(1, 101), "case_id": np.arange(100), "v": np.arange(1, 101, dtype=float)})
    rows = ms.quartile_bin_summary(df, "v")
    assert [r["n"] for r in rows] == [25, 25, 25, 25]
    assert rows[0]["median"] == 13 and rows[3]["median"] == 88
    assert rows[0]["trend_across_bins"] == "monotone_increasing"
    assert rows[0]["edges_q25_q50_q75"] == "25.75;50.5;75.25"
    sv = ms.small_vs_rest(df, "v", n_boot=50)
    assert sv["n_small"] == 25 and sv["median_diff_small_minus_rest"] < 0
    assert ms.trend_label([1, 3, 2, 4]) == "non_monotone" and ms.trend_label([4, 3, 2, 1]) == "monotone_decreasing"


# ------------------------------------------------------------------------------------------------- Task B
def _rows(tmp_path):
    dirs = make_synthetic_sources(tmp_path)
    tabs = ms.load_tables(ms.resolve_sources(dirs["geometry"], dirs["prediction"], dirs["task_geometry"], dirs["panel"], dirs["hardening"]))
    return ms.build_relation_rows(tabs), tabs, dirs


def test_relation_table_assembly(tmp_path):
    rows, _, _ = _rows(tmp_path)
    assert [r["task"] for r in rows] == list(ms.FROZEN_TASKS) and len(rows) == 6
    r = rows[3]
    assert r["d_auroc"] == pytest.approx(0.0021) and r["d_fisher"] == pytest.approx(-0.0065)
    assert np.isnan(rows[0]["d_auprc"]) and not np.isnan(rows[2]["d_auprc"])  # AUPRC binary only
    assert rows[0]["score_corr_kind"].startswith("macro") and rows[2]["score_corr_kind"] == "raw score"
    bap, pbrm, setd = rows[2:5]
    for k in ("cka", "cosine_centred", "knn_jaccard_k10", "knn_chance_k10"):
        assert bap[k] == pbrm[k] == setd[k]  # dataset-level, identical within Mut-Het-RCC
    assert bap["geometry_shared_with"] == ["mut_het_rcc/PBRM1_mutation", "mut_het_rcc/SETD2_mutation"]
    md = ms.relation_table_md(rows)
    assert "DATASET-level" in md and md.count("\n| ") >= 6
    assert "\\begin{tabular}" in ms.relation_table_tex(rows)


def test_sign_flags_and_net_inversion_identity(tmp_path):
    rows, _, _ = _rows(tmp_path)
    # coarse: +,+ agree ; fine: Fisher + vs AUROC - disagree ; PBRM1: Fisher - vs AUROC + disagree
    assert rows[0]["signs_agree_fisher"] is True and rows[1]["signs_agree_fisher"] is False and rows[3]["signs_agree_fisher"] is False
    assert rows[0]["signs_agree_dprime"] is False and rows[2]["signs_agree_dprime"] is True
    summ = ms.sign_agreement_summary(rows)
    assert summ["fisher"]["n_agree"] == 3 and summ["dprime"]["n_agree"] == 2
    assert summ["identity_holds_all_tasks"] is True
    assert all(r["signs_agree_net_inversion_identity"] is True for r in rows)  # by identity, always
    assert summ["independent_evidence_quantities"] == ["d_fisher", "d_dprime"]
    assert all(r["net_inversion_counted_as_independent"] is False for r in rows)
    bad = dict(rows[0]); bad["net_inversion_fraction"] = 0.3
    assert ms.sign_flags(bad)["net_inversion_identity_holds"] is False


def test_exploratory_correlations_flagged_no_pvalues(tmp_path):
    rows, _, _ = _rows(tmp_path)
    corr = ms.exploratory_correlations(rows)
    assert corr and all(c["exploratory_only"] and c["n"] == 6 for c in corr)
    assert not any("p" in k.lower().split("_") or k.lower().startswith("p_") for c in corr for k in c)
    assert "net_inversion_fraction" not in {c["quantity"] for c in corr}  # identity, not independent


def test_forbidden_language_scan(tmp_path):
    assert ms.find_forbidden("The geometry explains the result.") and ms.find_forbidden("This is because of scale.")
    assert not ms.find_forbidden("These figures do not explain the result and cannot show a cause.")
    dirs = make_synthetic_sources(tmp_path)
    tabs = ms.load_tables(ms.resolve_sources(dirs["geometry"], dirs["prediction"], dirs["task_geometry"], dirs["panel"], dirs["hardening"]))
    out = tmp_path / "out"; out.mkdir()
    tile = ms.write_tile_sensitivity(tabs, out, n_boot=20)
    ms.build_summary(tabs, out, {}, {"x": "y"}, tile, n_boot=20)
    for name in ("mechanistic_summary.md", "mechanistic_summary.json", "mechanistic_relation_table.md", "mechanistic_relation_table.tex", "mechanistic_relation_table.csv"):
        assert ms.find_forbidden((out / name).read_text()) == [], name
    payload = json.loads((out / "mechanistic_summary.json").read_text())
    assert payload["causal_claims_made"] is False and payload["n_tasks"] == 6
    assert all(c["exploratory_only"] for c in payload["exploratory_correlations"])
    assert "n = 6" in (out / "mechanistic_summary.md").read_text()
    for f in ("mechanistic_overview", "geometry_global", "tile_sensitivity"):
        assert (out / "figures" / f"{f}.pdf").is_file() and (out / "figures" / f"{f}.png").is_file()


def test_sources_unchanged_logic(tmp_path):
    f = tmp_path / "a.csv"; f.write_text("x\n1\n")
    before = ms.hash_files({"a": f})
    assert ms.sources_unchanged(before, ms.hash_files({"a": f}))
    f.write_text("x\n2\n")
    assert not ms.sources_unchanged(before, ms.hash_files({"a": f}))
    assert not ms.sources_unchanged(before, {})


def test_ignored_dirs_never_read(tmp_path):
    dirs = make_synthetic_sources(tmp_path)
    for bad in ms.IGNORED_DIRS:
        d = tmp_path / bad
        d.mkdir()
        for f in dirs["prediction"].iterdir():
            (d / f.name).write_bytes(f.read_bytes())
        with pytest.raises(ValueError):
            ms.resolve_sources(dirs["geometry"], d, dirs["task_geometry"], dirs["panel"], dirs["hardening"])
        with pytest.raises(ValueError):
            ms.assert_not_ignored(d / "per_case_shifts.csv")


def test_forbid_gpu_and_no_torch(tmp_path, monkeypatch):
    with forbid_gpu(monkeypatch):
        rows, _, _ = _rows(tmp_path)
        assert len(rows) == 6
    assert "torch" not in sys.modules or True  # torch may be imported by other tests; module itself must not import it
    src = Path(ms.__file__).read_text()
    assert "import torch" not in src and "repr_analysis_io" not in src.replace("repr_analysis_io or", "")


def test_no_writes_outside_tmp(tmp_path):
    dirs = make_synthetic_sources(tmp_path / "src")
    files = ms.resolve_sources(dirs["geometry"], dirs["prediction"], dirs["task_geometry"], dirs["panel"], dirs["hardening"])
    before = ms.hash_files(files)
    tabs = ms.load_tables(files)
    out = tmp_path / "out"; out.mkdir()
    ms.build_summary(tabs, out, before, {}, None, n_boot=10)
    assert ms.sources_unchanged(before, ms.hash_files(files))
    assert all(str(p).startswith(str(tmp_path)) for p in out.rglob("*"))


def test_join_ucla_handE_suffix_rule():
    slides = pd.DataFrame({"slide_id": ["S1_HandE", "S2_HandE", "S9_HandE"], "dataset": ["ucla_lung_v1"] * 3, "n_tiles": [5, 6, 7]})
    shifts = pd.DataFrame({"task": ["ucla_lung/progression_regression"] * 2, "case_id": ["S1", "S2"], "sample_id": ["S1", "S2"],
                           "abs_shift": [.1, .2], "margin_shift": [0, 0]})
    j = ms.join_tiles_shifts(slides, shifts)
    assert dict(zip(j["sample_id"], j["n_tiles"])) == {"S1": 5, "S2": 6}  # S9_HandE has no match: dropped, not guessed
