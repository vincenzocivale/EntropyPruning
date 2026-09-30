"""Synthetic tests (tmp_path, no real store) for src/wsi_pipeline/pathobench_panel.py."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from src.wsi_pipeline import pathobench_panel as pp
from src.wsi_pipeline.pathobench_eval import evaluate_classification_fold, load_pathobench_split

DIM = 8

CONFIG_TOML = """
version = 1
[panel]
panel_id = "synthetic_panel_v1"
frozen_at = "2026-01-01"
splits_subdir = "splits"
baseline = "full"
representation = "eaf_keep15"
n_bootstrap = 40
bootstrap_seed = 42
classification_seed = 42
survival_seeds = [42, 43]
min_cache_coverage = 0.98
threshold = 0.5
[eligibility.classification]
min_minority_cases_excluded_below = 10
min_minority_cases_primary = 20
[eligibility.survival]
min_events_excluded_below = 20
min_events_primary = 40
[representations.full]
subdir = "titan"
[representations.eaf_keep15]
subdir = "src01_keep15"
[datasets.d1]
cache_key = "d1_v1"
split_dataset = "s1"
"""

TASK_TMPL = """
[[tasks]]
dataset = "d1"
split_task = "{name}"
registry_task_id = ""
family = "{family}"
expected_type = "{etype}"
sample_unit = "{unit}"
{extra}
"""

DEFAULT_TASKS = [
    dict(name="t_bin", family="molecular", etype="binary_classification", unit="case"),
    dict(name="t_mc", family="progression_outcome", etype="binary_classification", unit="case"),
    dict(name="t_multi", family="morphology", etype="multiclass_classification", unit="slide"),
    dict(name="t_surv", family="survival", etype="survival", unit="case", extra='event_col = "ev"\ntime_col = "days"'),
]


def make_config(tmp_path: Path, tasks=DEFAULT_TASKS) -> Path:
    txt = CONFIG_TOML + "".join(TASK_TMPL.format(**{"extra": "", **t}) for t in tasks)
    p = tmp_path / "panel.toml"
    p.write_text(txt)
    return p


def _write_split(root: Path, name: str, header_label: str, rows: list[dict], fold_cols: list[str], extra_cols=()) -> Path:
    d = root / "splits" / "s1" / name
    d.mkdir(parents=True, exist_ok=True)
    p = d / "k=all.tsv"
    cols = ["case_id", "slide_id", *extra_cols, header_label, *fold_cols] if header_label else ["case_id", "slide_id", *extra_cols, *fold_cols]
    with open(p, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    return p


def _kfold_cols(case_index: int, k: int = 5) -> dict:
    return {f"fold_{f}": ("test" if case_index % k == f else "train") for f in range(k)}


def _mc_cols(rng, n_folds=50, frac=0.25) -> dict:
    return {f"fold_{f}": ("test" if rng.random() < frac else "train") for f in range(n_folds)}


def _write_emb(cache: Path, slide_id: str, vec: np.ndarray) -> None:
    d = cache / f"{slide_id}.npyd"
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "slide_embedding.npy", vec.astype(np.float32))
    (d / "metadata.json").write_text(json.dumps({"complete": True, "slide_id": slide_id}))


def make_store(tmp_path: Path, *, eaf_missing_frac: float = 0.0, full_missing_frac: float = 0.0, single_class: bool = False,
               tasks=DEFAULT_TASKS, seed: int = 0) -> tuple[Path, Path]:
    """-> (data_root, config_path). Task data: t_bin 100 cases k-fold; t_mc 60 cases Monte-Carlo(50); t_multi 30 cases (2 slides each)
    3 classes slide unit k-fold by case; t_surv 60 cases with 45 events k-fold."""
    rng = np.random.default_rng(seed)
    root = tmp_path / "store"
    caches = {rep: root / "caches" / "wsi_eaf" / "d1_v1" / sub for rep, sub in (("full", "titan"), ("eaf", "src01_keep15"))}
    for c in caches.values():
        c.mkdir(parents=True, exist_ok=True)
    slides: dict[str, tuple[int, float]] = {}      # slide -> label

    def emb(sid, y):
        base = rng.normal(size=DIM) + 1.2 * y * np.linspace(1, 0.2, DIM)
        slides[sid] = base

    names = {t["name"] for t in tasks}
    if "t_bin" in names:
        rows = []
        for i in range(100):
            y = i % 2 if not single_class else 0
            sid = f"b{i}"
            emb(sid, y)
            rows.append({"case_id": sid, "slide_id": sid, "t_bin": y, **_kfold_cols(i)})
        _write_split(root, "t_bin", "t_bin", rows, [f"fold_{f}" for f in range(5)])
    if "t_mc" in names:
        rows = []
        for i in range(60):
            y = i % 2
            sid = f"m{i}"
            emb(sid, y)
            rows.append({"case_id": sid, "slide_id": sid, "t_mc": y, **_mc_cols(rng)})
        _write_split(root, "t_mc", "t_mc", rows, [f"fold_{f}" for f in range(50)])
    if "t_multi" in names:
        rows = []
        for i in range(30):
            y = i % 3
            for j in range(2):
                sid = f"c{i}_s{j}"
                emb(sid, y)
                rows.append({"case_id": f"c{i}", "slide_id": sid, "t_multi": y, **_kfold_cols(i)})
        _write_split(root, "t_multi", "t_multi", rows, [f"fold_{f}" for f in range(5)])
    if "t_surv" in names:
        rows = []
        for i in range(60):
            sid = f"s{i}"
            emb(sid, i % 2)
            rows.append({"case_id": sid, "slide_id": sid, "ev": int(i % 4 != 0), "days": 100 + 7 * i, **_kfold_cols(i)})
        _write_split(root, "t_surv", "", rows, [f"fold_{f}" for f in range(5)], extra_cols=("ev", "days"))
    all_ids = sorted(slides)
    drop_e = set(rng.choice(all_ids, int(len(all_ids) * eaf_missing_frac), replace=False)) if eaf_missing_frac else set()
    drop_f = set(rng.choice(all_ids, int(len(all_ids) * full_missing_frac), replace=False)) if full_missing_frac else set()
    for sid, v in slides.items():
        if sid not in drop_f:
            _write_emb(caches["full"], sid, v)
        if sid not in drop_e:
            _write_emb(caches["eaf"], sid, v + rng.normal(scale=0.3, size=DIM))
    return root, make_config(tmp_path, tasks)


def _tbl(labels, folds=None, cases=None, events=None):
    n = len(labels)
    cases = cases or [f"c{i}" for i in range(n)]
    folds = np.array([["test"]] * n, dtype=object) if folds is None else folds
    return pp.SampleTable([f"s{i}" for i in range(n)], cases, [[f"s{i}"] for i in range(n)], [str(l) for l in labels], folds, ("fold_0",),
                          None if events is None else np.array(events, float), None if events is None else np.ones(n))


def _plans(tmp_path, **kw):
    root, cfgp = make_store(tmp_path, **kw)
    cfg = pp.load_panel_config(cfgp)
    res = pp.resolve_rep_dirs(cfg, root / "caches")
    return root, cfg, res, pp.plan_all(cfg, list(cfg.tasks), root, res, tasks_table={})


def _stub_survival(calls=None):
    """Same return contract as src/wsi_pipeline/pathobench_survival.run_survival_task (synthetic numbers)."""
    def run(task, ff, fe, times, events, case_ids, folds, *, seeds, n_bootstrap, **_):
        if calls is not None:
            calls.append(dict(task=task, ff=ff, fe=fe, times=times, events=events, case_ids=case_ids, folds=folds, seeds=list(seeds), n=n_bootstrap))
        n_ev = int(np.asarray(events).sum())
        tested = np.zeros(len(case_ids), bool)
        for _, te in folds:
            tested[te] = True
        pooled = [{"task": task, "representation": r, "metric": m, "mean_over_seeds": v, "sd_across_seeds": 0.0, "per_seed": [v], "n_seeds": 1,
                   "n_cases_covered": int(tested.sum()), "n_events_covered": n_ev}
                  for r, base in (("full", 0.60), ("eaf", 0.62)) for m, v in (("uno_c", base), ("harrell_c", base + 0.01), ("ibs", 0.20 if r == "full" else 0.19))]
        mof = [{"task": task, "representation": r, "metric": m, "mean": v, "sd_across_folds": 0.01, "n_values": 5, "n_folds_used": 5, "n_folds_attempted": 5}
               for r, base in (("full", 0.60), ("eaf", 0.62)) for m, v in (("uno_c", base), ("harrell_c", base + 0.01), ("ibs", 0.20 if r == "full" else 0.19))]
        pdel = [{"task": task, "metric": "uno_c", "mean_full": 0.60, "mean_eaf": 0.62, "delta_mean": 0.02, "ci_low": -0.01, "ci_high": 0.05,
                 "n_bootstrap_valid": n_bootstrap, "n_bootstrap_invalid": 0, "invalid_reasons": {}, "n_cases_covered": int(tested.sum())},
                {"task": task, "metric": "harrell_c", "mean_full": 0.61, "mean_eaf": 0.63, "delta_mean": 0.02, "ci_low": -0.01, "ci_high": 0.05,
                 "n_bootstrap_valid": n_bootstrap, "n_bootstrap_invalid": 0, "invalid_reasons": {}, "n_cases_covered": int(tested.sum())},
                {"task": task, "metric": "ibs", "mean_full": 0.20, "mean_eaf": 0.19, "delta_mean": -0.01, "ci_low": -0.03, "ci_high": 0.01,
                 "n_bootstrap_valid": n_bootstrap - 2, "n_bootstrap_invalid": 2, "invalid_reasons": {"ibs_not_computable": 2}, "n_cases_covered": int(tested.sum())}]
        oof = [{"task": task, "case_id": case_ids[i], "seed": seeds[0], "fold": k, "representation": r, "risk": float(i), "risk_rank_in_fold": 0.5, "alpha": 1.0}
               for k, (_, te) in enumerate(folds) for i in te for r in ("full", "eaf")]
        return {"task": task, "n_cases": len(case_ids), "n_events": n_ev, "n_folds": len(folds), "seeds_used": list(seeds),
                "n_cases_tested": int(tested.sum()), "n_events_tested": int(np.asarray(events)[tested].sum()),
                "eligibility": {"label": "primary"}, "per_fold": [], "pooled": pooled, "mean_over_folds": mof, "paired_deltas": pdel,
                "oof_risks": oof, "skipped": [], "split_audit": [{"task": task, "seed": 42, "fold": k, "case_overlap": 0, "full_eaf_same_folds": True}
                                                                   for k in range(len(folds))],
                "metrics_backend": {"name": "stub"}, "documented_deviations": []}
    return run


def run_panel(tmp_path, cfg, plans, root, res, *, runner=None, n_boot=40, load_embedding=pp.load_slide_embedding):
    out_base = tmp_path / "out"
    out_dir = pp.new_run_dir(out_base, cfg, "20260101T000000Z")
    done = pp.execute_panel(cfg, plans, out_dir=out_dir, data_root=root, res=res, n_bootstrap=n_boot, seeds=[42], survival_runner=runner,
                            load_embedding=load_embedding, tasks_table={})
    return out_dir, done


def read_csv(p: Path) -> list[dict]:
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


# ------------------------------------------------------------------------------- split semantics


def test_official_split_kfold_and_monte_carlo_semantics(tmp_path):
    root, cfgp = make_store(tmp_path)
    kf = pp.load_official_split(root / "splits/s1/t_bin/k=all.tsv", "t_bin")
    mc = pp.load_official_split(root / "splits/s1/t_mc/k=all.tsv", "t_mc")
    assert (kf.semantics, len(kf.fold_columns)) == ("k_fold", 5)
    assert (mc.semantics, len(mc.fold_columns)) == ("monte_carlo", 50)
    # k-fold: each case tested exactly once; Monte-Carlo: columns are independent resamples (not a partition)
    assert ((kf.folds == "test").sum(1) == 1).all()
    assert not ((mc.folds == "test").sum(1) == 1).all()
    assert kf.sha256 == pp.file_sha256(Path(kf.path))


def test_unknown_fold_count_and_fold_values_are_rejected(tmp_path):
    rows = [{"case_id": f"c{i}", "slide_id": f"c{i}", "y": i % 2, **{f"fold_{f}": "test" for f in range(7)}} for i in range(4)]
    p = _write_split(tmp_path, "bad", "y", rows, [f"fold_{f}" for f in range(7)])
    with pytest.raises(ValueError, match="unrecognized PathoBench fold column count"):
        pp.load_official_split(p, "y")
    rows = [{"case_id": f"c{i}", "slide_id": f"c{i}", "y": i % 2, **{f"fold_{f}": "val" for f in range(5)}} for i in range(4)]
    p = _write_split(tmp_path, "bad2", "y", rows, [f"fold_{f}" for f in range(5)])
    with pytest.raises(pp.PanelError, match="unsupported_fold_values"):
        pp.load_official_split(p, "y")


# ---------------------------------------------------------------------------- case/slide mapping


def test_case_unit_mean_pools_slides_and_slide_unit_keeps_slides(tmp_path):
    root, cfg, res, plans = _plans(tmp_path)
    multi = next(p for p in plans if p.task.split_task == "t_multi")
    assert multi.table.n == 60 and len(set(multi.table.case_ids)) == 30          # slide unit: slides are samples
    split = multi.split
    case_tbl = pp.build_sample_table(split, np.ones(split.n_rows, bool), "case")
    assert case_tbl.n == 30 and all(len(s) == 2 for s in case_tbl.slide_ids)
    emb = {s: np.full(DIM, float(i)) for i, s in enumerate(split.slide_ids)}
    got = pp._mean_pool(case_tbl.slide_ids[0], emb)
    np.testing.assert_allclose(got, np.mean([emb[s] for s in case_tbl.slide_ids[0]], axis=0))


def test_ambiguous_case_mapping_is_rejected_not_forced(tmp_path):
    rows = [{"case_id": "c0", "slide_id": "a", "y": 0, **_kfold_cols(0)}, {"case_id": "c0", "slide_id": "b", "y": 1, **_kfold_cols(0)},
            {"case_id": "c1", "slide_id": "c", "y": 1, **_kfold_cols(1)}]
    p = _write_split(tmp_path, "amb", "y", rows, [f"fold_{f}" for f in range(5)])
    split = pp.load_official_split(p, "y")
    with pytest.raises(pp.PanelError, match="ambiguous_case_mapping"):
        pp.build_sample_table(split, np.ones(3, bool), "case")
    rows[1]["y"] = 0
    rows[1].update(_kfold_cols(2))                 # same label, different fold role
    p = _write_split(tmp_path, "amb2", "y", rows, [f"fold_{f}" for f in range(5)])
    with pytest.raises(pp.PanelError, match="ambiguous_case_mapping"):
        pp.build_sample_table(pp.load_official_split(p, "y"), np.ones(3, bool), "case")


def test_case_leakage_in_official_split_is_hard_error(tmp_path):
    root, cfgp = make_store(tmp_path, tasks=[DEFAULT_TASKS[2]])
    cfg = pp.load_panel_config(cfgp)
    p = root / "splits/s1/t_multi/k=all.tsv"
    lines = p.read_text().splitlines()
    head = lines[0].split("\t")
    row = lines[1].split("\t")            # c0_s0
    row2 = lines[2].split("\t")           # c0_s1: same case, opposite role in fold_0
    row[head.index("fold_0")], row2[head.index("fold_0")] = "train", "test"
    lines[1], lines[2] = "\t".join(row), "\t".join(row2)
    p.write_text("\n".join(lines) + "\n")
    res = pp.resolve_rep_dirs(cfg, root / "caches")
    with pytest.raises(pp.SplitAuditError, match="both train and test"):
        pp.plan_all(cfg, list(cfg.tasks), root, res, tasks_table={})


# -------------------------------------------------------------------------------- metrics / probe


def test_metrics_self_check_matches_sklearn():
    info = pp.validate_metrics()
    assert info["validated"] and info["max_abs_diff"] <= 1e-9 and info["n_checks"] > 10


def test_multiclass_metrics_vs_sklearn_reference():
    from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

    rng = np.random.default_rng(3)
    y = rng.integers(0, 3, 90)
    P = rng.dirichlet(np.ones(3), 90)
    P[np.arange(90), y] += 0.4
    P /= P.sum(1, keepdims=True)
    got = pp.point_metrics(y, P, 3)
    assert got["macro_auroc_ovr"] == pytest.approx(roc_auc_score(y, P, multi_class="ovr", average="macro"))
    assert got["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(y, P.argmax(1)))
    assert got["macro_f1"] == pytest.approx(f1_score(y, P.argmax(1), average="macro"))
    w, _ = pp.weighted_multiclass_metrics(y, P, np.ones((1, 90)), 3)
    for m in pp.MULTICLASS_METRICS:
        assert w[m][0] == pytest.approx(got[m])


def test_probe_reproduces_repo_strict_linear_probe(tmp_path):
    root, cfg, res, plans = _plans(tmp_path)
    p = next(p for p in plans if p.task.split_task == "t_bin")
    emb = {s: pp.load_slide_embedding(res("full", "d1"), s) for s in p.split.slide_ids}
    ref_split = load_pathobench_split(Path(p.split.path), "t_bin")
    tbl = p.table
    X = np.stack([emb[s[0]] for s in tbl.slide_ids])
    y = np.array([int(l) for l in tbl.labels])
    for fi, fname in enumerate(tbl.fold_columns):
        ref = evaluate_classification_fold(ref_split, fname, emb, seed=42)
        tr, te = np.flatnonzero(tbl.folds[:, fi] == "train"), np.flatnonzero(tbl.folds[:, fi] == "test")
        P, train_only = pp.fit_predict_fold(X[tr], y[tr], X[te], 2, 42)
        assert train_only
        assert pp.point_metrics(y[te], P, 2)["auroc"] == pytest.approx(ref.auroc, abs=1e-12)


def test_pooled_vs_mean_over_folds_and_monte_carlo_average(tmp_path):
    from sklearn.metrics import roc_auc_score

    root, cfg, res, plans = _plans(tmp_path)
    for name, sem in (("t_bin", "k_fold"), ("t_mc", "monte_carlo")):
        p = next(p for p in plans if p.task.split_task == name)
        X = np.stack([pp.load_slide_embedding(res("full", "d1"), s[0]) for s in p.table.slide_ids])
        r = pp.run_representation(p.table, X, ["0", "1"], seed=42, threshold=0.5, dataset="d1", task=name, rep="full", semantics=sem)
        y = np.array([int(l) for l in p.table.labels])
        if sem == "k_fold":
            assert len(r.pooled_idx) == p.table.n and len(r.fold_rows) == p.table.n           # each case tested once
        else:
            times = (p.table.folds == "test").sum(1)
            assert len(r.fold_rows) == times.sum() and len(r.pooled_idx) == (times > 0).sum() < len(r.fold_rows)
            i = int(np.argmax(times))
            got = [float(x["y_score"]) for x in r.fold_rows if x["sample_id"] == p.table.sample_ids[i]]
            assert len(got) == times[i] and r.pooled_proba[list(r.pooled_idx).index(i), 1] == pytest.approx(np.mean(got))
        pooled_auc = roc_auc_score(y[r.pooled_idx], r.pooled_proba[:, 1])
        mean_auc, sd, nf = pp.summarise_fold_metrics(r.per_fold_metrics, "auroc")
        assert nf == 5 if sem == "k_fold" else nf == 50
        assert pooled_auc != pytest.approx(mean_auc, abs=1e-12)                                   # two distinct aggregations


# ----------------------------------------------------------------------------------- eligibility


@pytest.mark.parametrize("minority,expected", [(9, "excluded"), (10, "secondary_low_power"), (19, "secondary_low_power"), (20, "primary")])
def test_classification_eligibility_boundaries(tmp_path, minority, expected):
    cfg = pp.load_panel_config(make_config(tmp_path))
    labels = [1] * minority + [0] * 60
    task = cfg.tasks[0]
    elig, reason, counts, m = pp.eligibility(cfg, task, _tbl(labels))
    assert elig == expected and counts == {"0": 60, "1": minority}
    assert (reason == pp.R_MINORITY) == (expected == "excluded")


@pytest.mark.parametrize("events,expected", [(19, "excluded"), (20, "secondary_low_power"), (39, "secondary_low_power"), (40, "primary")])
def test_survival_eligibility_boundaries(tmp_path, events, expected):
    cfg = pp.load_panel_config(make_config(tmp_path))
    task = next(t for t in cfg.tasks if t.is_survival)
    ev = [1] * events + [0] * 30
    elig, reason, counts, m = pp.eligibility(cfg, task, _tbl([""] * len(ev), events=ev))
    assert elig == expected and counts["events"] == events


def test_eligibility_counts_test_union_and_unique_cases(tmp_path):
    cfg = pp.load_panel_config(make_config(tmp_path))
    # minority class has 25 slides but only 8 unique cases in the tested set -> excluded
    labels = [1] * 25 + [0] * 40
    cases = [f"k{i % 8}" for i in range(25)] + [f"n{i}" for i in range(40)]
    assert pp.eligibility(cfg, cfg.tasks[0], _tbl(labels, cases=cases))[0] == "excluded"
    # cases never tested do not count
    folds = np.array([["train"]] * 25 + [["test"]] * 40, dtype=object)
    assert pp.eligibility(cfg, cfg.tasks[0], _tbl(labels, folds=folds, cases=[f"u{i}" for i in range(65)]))[0] == "excluded"


# --------------------------------------------------------------------------------------- bootstrap


def test_bootstrap_is_case_clustered_and_draw_shared(monkeypatch):
    rng = np.random.default_rng(0)
    n_cases = 30
    clusters = np.repeat([f"c{i}" for i in range(n_cases)], 2)              # two slides per case
    y = np.repeat(np.arange(n_cases) % 2, 2)
    pa = rng.random((60, 2)); pa /= pa.sum(1, keepdims=True)
    pb = rng.random((60, 2)); pb /= pb.sum(1, keepdims=True)
    seen = []
    orig = pp.weighted_metrics

    def spy(yy, s, W, metrics=pp.BINARY_METRICS):
        seen.append((s.copy(), W.copy()))
        return orig(yy, s, W, metrics)
    monkeypatch.setattr(pp, "weighted_metrics", spy)
    out = pp.clustered_shared_draw_bootstrap(y, pa, pb, clusters, 2, metrics=pp.BINARY_METRICS, n_bootstrap=80, seed=1, task_id="x", chunk=40)
    assert len(seen) == 4                                                    # 2 chunks x (Full, EAF)
    for k in (0, 2):
        Wa, Wb = seen[k][1], seen[k + 1][1]
        np.testing.assert_array_equal(Wa, Wb)                               # ONE draw shared by Full and EAF
        np.testing.assert_array_equal(Wa[:, 0::2], Wa[:, 1::2])              # both slides of a case always drawn together
        assert (Wa.sum(1) == 60).all()
    assert out["auroc"].n_valid + out["auroc"].n_invalid == 80
    again = pp.clustered_shared_draw_bootstrap(y, pa, pb, clusters, 2, metrics=pp.BINARY_METRICS, n_bootstrap=80, seed=1, task_id="x", chunk=40)
    np.testing.assert_array_equal(out["auroc"].delta_reps, again["auroc"].delta_reps)


def test_bootstrap_records_invalid_replicates_with_reasons_multiclass():
    rng = np.random.default_rng(1)
    y = np.array([0] * 20 + [1] * 20 + [2] * 2)                              # class 2 has only 2 cases -> often lost
    P = rng.dirichlet(np.ones(3), 42)
    out = pp.clustered_shared_draw_bootstrap(y, P, P[::-1], [f"c{i}" for i in range(42)], 3, metrics=pp.MULTICLASS_METRICS,
                                             n_bootstrap=300, seed=0, task_id="mc")
    r = out["macro_auroc_ovr"]
    assert r.n_invalid > 0 and r.n_valid + r.n_invalid == 300 and any(k.startswith("lost_class") for k in r.invalid_reasons)
    assert sum(r.invalid_reasons.values()) == r.n_invalid


# ----------------------------------------------------------------------------- pairing / caches


def test_full_eaf_pairing_mismatch_raises():
    a = [{"fold": "fold_0", "sample_id": "s1", "case_id": "c1", "y_true": "0"}, {"fold": "fold_0", "sample_id": "s2", "case_id": "c2", "y_true": "1"}]
    pp.assert_pairing(a, list(reversed(a)))
    with pytest.raises(pp.PanelPairingError):
        pp.assert_pairing(a, a[:1])
    with pytest.raises(pp.PanelPairingError):
        pp.assert_pairing(a, [a[0], {**a[1], "y_true": "0"}])
    with pytest.raises(pp.PanelPairingError):
        pp.assert_pairing(a, [a[0], {**a[1], "fold": "fold_1"}])


def test_incomplete_eaf_cache_excludes_task_never_full_only(tmp_path):
    root, cfg, res, plans = _plans(tmp_path, eaf_missing_frac=0.5)
    assert all(p.blocker == pp.R_CACHE for p in plans if not p.task.is_survival)
    p = next(p for p in plans if p.task.split_task == "t_bin")
    assert p.cov["full_frac"] == 1.0 and p.cov["eaf_frac"] < 0.98 and p.eligibility == "primary"       # eligible, but blocked by cache


def test_full_and_eaf_use_the_same_slides_when_coverage_is_at_least_98pct(tmp_path):
    root, cfgp = make_store(tmp_path, tasks=[DEFAULT_TASKS[0]])
    cfg = pp.load_panel_config(cfgp)
    res = pp.resolve_rep_dirs(cfg, root / "caches")
    import shutil
    shutil.rmtree(res("eaf_keep15", "d1") / "b3.npyd")                              # 99/100 in EAF
    plans = pp.plan_all(cfg, list(cfg.tasks), root, res, tasks_table={})
    assert plans[0].ready and plans[0].table.n == 99 and plans[0].cov["paired_n"] == 99
    out_dir, _ = run_panel(tmp_path, cfg, plans, root, res)
    preds = read_csv(out_dir / "predictions.csv")
    for rep in ("full", "eaf_keep15"):
        assert {r["sample_id"] for r in preds if r["representation"] == rep} == {f"b{i}" for i in range(100) if i != 3}


def test_single_class_task_is_excluded_and_never_run(tmp_path):
    root, cfgp = make_store(tmp_path, single_class=True, tasks=[DEFAULT_TASKS[0]])
    cfg = pp.load_panel_config(cfgp)
    res = pp.resolve_rep_dirs(cfg, root / "caches")
    plans = pp.plan_all(cfg, list(cfg.tasks), root, res, tasks_table={})
    assert plans[0].blocker == pp.R_SINGLE_CLASS and not plans[0].ready
    with pytest.raises(pp.PanelError, match="no task ran"):
        run_panel(tmp_path, cfg, plans, root, res)
    d = tmp_path / "out" / cfg.panel_id
    assert (d / next(iter(d.iterdir())).name / "RUN_ABORTED.json").exists()


# ----------------------------------------------------------------------- full run / outputs / markers


def test_full_run_outputs_schema_and_markers(tmp_path):
    root, cfg, res, plans = _plans(tmp_path)
    calls = []
    out_dir, done = run_panel(tmp_path, cfg, plans, root, res, runner=_stub_survival(calls))
    for f in ("panel_manifest.csv", "pathobench_audit.csv", "task_results.csv", "paired_deltas.csv", "family_summary.csv", "exclusions.csv",
              "split_audit.csv", "predictions.csv", "run_provenance.json", "RUN_COMPLETE.json"):
        assert (out_dir / f).exists(), f
    assert not (out_dir / "RUN_ABORTED.json").exists()
    assert out_dir.parent.name == "synthetic_panel_v1" and out_dir.name == "20260101T000000Z__full_vs_eaf_keep15"
    comp = json.loads((out_dir / "RUN_COMPLETE.json").read_text())
    assert comp["status"] == "complete" and comp["audit_ok"] and comp["patient_pairing_ok"] and comp["official_split_ok"] and comp["metrics_validated"]
    assert comp["n_tasks_run"] == 4 and comp["n_tasks_excluded"] == 0 and comp["representation"] == "eaf_keep15"
    # RUN_COMPLETE is the LAST file written
    last = (out_dir / "RUN_COMPLETE.json").stat().st_mtime_ns
    assert all(p.stat().st_mtime_ns <= last for p in out_dir.iterdir())
    for f, fields in (("task_results.csv", pp.TASK_RESULT_FIELDS), ("paired_deltas.csv", pp.PAIRED_DELTA_FIELDS), ("predictions.csv", pp.PREDICTION_FIELDS),
                      ("split_audit.csv", pp.SPLIT_AUDIT_FIELDS), ("pathobench_audit.csv", pp.AUDIT_FIELDS), ("family_summary.csv", pp.FAMILY_FIELDS),
                      ("exclusions.csv", pp.EXCLUSION_FIELDS), ("panel_manifest.csv", pp.MANIFEST_FIELDS)):
        with open(out_dir / f, newline="") as fh:
            assert tuple(csv.reader(fh).__next__()) == fields, f
    deltas = read_csv(out_dir / "paired_deltas.csv")
    bin_metrics = {r["metric"] for r in deltas if r["task"] == "t_bin"}
    assert bin_metrics == {"auroc", "auprc", "balanced_accuracy", "macro_f1"}
    assert {r["metric"] for r in deltas if r["task"] == "t_multi"} == {"macro_auroc_ovr", "balanced_accuracy", "macro_f1"}
    assert {r["metric"] for r in deltas if r["task"] == "t_surv"} == {"uno_c", "harrell_c", "ibs"}
    for r in deltas:
        assert float(r["delta"]) == pytest.approx(float(r["mean_eaf"]) - float(r["mean_full"]))
        assert int(r["n_bootstrap_valid"]) + int(r["n_bootstrap_invalid"]) == 40
        if r["metric"] == "ibs":
            assert r["delta_direction"] == "lower_is_better" and r["delta_favours_eaf"] == "True"          # delta<0 favours EAF for IBS
        else:
            assert r["delta_direction"] == "higher_is_better" and r["delta_favours_eaf"] == str(float(r["delta"]) > 0)
    tr = read_csv(out_dir / "task_results.csv")
    assert {r["representation"] for r in tr} == {"full", "eaf_keep15"}
    assert next(r for r in tr if r["task"] == "t_multi" and r["metric"] == "macro_auroc_ovr")["metric_tier"] == "primary"
    # secondary aggregation is filled and differs from the pooled value
    r0 = next(r for r in tr if r["task"] == "t_bin" and r["metric"] == "auroc" and r["representation"] == "full")
    assert int(r0["n_folds"]) == 5 and r0["mean_over_folds"] != r0["value_pooled"] and int(r0["n_test_cases"]) == 100
    r1 = next(r for r in tr if r["task"] == "t_multi" and r["metric"] == "balanced_accuracy" and r["representation"] == "full")
    assert int(r1["n_test_samples"]) == 60 and int(r1["n_test_cases"]) == 30                                # slides vs cases
    # predictions: k-fold = 1 row per case; MC = several per case; survival oof rows pass through
    preds = read_csv(out_dir / "predictions.csv")
    assert sum(1 for r in preds if r["task"] == "t_bin" and r["representation"] == "full") == 100
    assert sum(1 for r in preds if r["task"] == "t_mc" and r["representation"] == "full") > 60
    assert any(r["task"] == "t_surv" and r["risk"] for r in preds)
    # split audit: every fold, all checks true, case-disjoint
    sa = read_csv(out_dir / "split_audit.csv")
    assert len(sa) == 5 + 50 + 5 + 5 and all(r["passed"] == "True" and r["case_overlap_train_test"] == "0" and r["official_split_used"] == "True"
                                            and r["no_random_split"] == "True" for r in sa)
    assert all(r["scaler_fit_on_train_only"] == "True" for r in sa if r["task"] != "t_surv")
    # family summary: primary macro per family; no all-family row
    fs = read_csv(out_dir / "family_summary.csv")
    assert {r["family"] for r in fs} == {"molecular", "progression_outcome", "morphology", "survival"}
    morph = [r for r in fs if r["family"] == "morphology"]
    assert morph[0]["n_tasks_secondary_low_power"] == "1" and morph[0]["n_tasks_primary"] == "0" and morph[0]["macro_mean_delta"] == ""
    mol = next(r for r in fs if r["family"] == "molecular" and r["metric"] == "auroc")
    d_bin = next(r for r in deltas if r["task"] == "t_bin" and r["metric"] == "auroc")
    assert float(mol["macro_mean_delta"]) == pytest.approx(float(d_bin["delta"])) and "not exchangeable" in mol["note"]
    # provenance
    prov = json.loads((out_dir / "run_provenance.json").read_text())
    assert prov["config_sha256"] == cfg.config_sha256 and prov["metrics_self_check"]["validated"]
    assert prov["split_sha256"]["d1/t_bin"] == pp.file_sha256(root / "splits/s1/t_bin/k=all.tsv")
    assert set(prov["cache_roots"]) == {"full", "eaf_keep15"} and "sklearn" in prov["library_versions"]
    assert any("grading" in n for n in prov["panel_notes"])
    # survival contract: one row per case, mean-pooled, folds as (train, test) index arrays taken from the official split
    c = calls[0]
    assert c["task"] == "d1/t_surv" and c["ff"].shape == (60, DIM) and c["fe"].shape == (60, DIM) and set(np.unique(c["events"])) <= {0, 1}
    assert len(c["folds"]) == 5 and all(len(tr) + len(te) == 60 for tr, te in c["folds"]) and c["seeds"] == [42]


def test_official_split_used_as_is_and_hash_recorded(tmp_path):
    root, cfg, res, plans = _plans(tmp_path)
    p = next(p for p in plans if p.task.split_task == "t_mc")
    assert pp.official_split_used(p)
    p.table.folds[0, 0] = "train" if p.table.folds[0, 0] == "test" else "test"       # a regenerated / altered assignment is detected
    assert not pp.official_split_used(p)


def test_survival_module_unavailable_is_an_exclusion(tmp_path):
    root, cfg, res, plans = _plans(tmp_path)
    out_dir, done = run_panel(tmp_path, cfg, plans, root, res, runner=None)
    ex = read_csv(out_dir / "exclusions.csv")
    assert [(r["task"], r["reason"]) for r in ex] == [("t_surv", pp.R_SURV_MODULE)]
    assert done["n_tasks_run"] == 3 and done["n_tasks_excluded"] == 1


def test_run_marker_aborted_and_reraise_on_failure(tmp_path):
    root, cfg, res, plans = _plans(tmp_path)

    def boom(cache_dir, sid):
        raise RuntimeError("disk on fire")
    with pytest.raises(RuntimeError, match="disk on fire"):
        run_panel(tmp_path, cfg, plans, root, res, load_embedding=boom)
    d = next((tmp_path / "out" / cfg.panel_id).iterdir())
    assert (d / "RUN_ABORTED.json").exists() and not (d / "RUN_COMPLETE.json").exists()
    assert "disk on fire" in json.loads((d / "RUN_ABORTED.json").read_text())["reason"]


def test_run_dir_is_never_reused(tmp_path):
    cfg = pp.load_panel_config(make_config(tmp_path))
    pp.new_run_dir(tmp_path / "o", cfg, "20260101T000000Z")
    with pytest.raises(FileExistsError):
        pp.new_run_dir(tmp_path / "o", cfg, "20260101T000000Z")


def test_survival_result_without_pooled_rows_is_excluded_not_fabricated(tmp_path):
    root, cfg, res, plans = _plans(tmp_path)

    def empty(task, *a, **k):
        return {"pooled": [], "paired_deltas": [], "mean_over_folds": [], "oof_risks": [], "skipped": [{"scope": "task", "reason": "no_usable_seed"}]}
    out_dir, done = run_panel(tmp_path, cfg, plans, root, res, runner=empty)
    assert [(r["task"], r["reason"]) for r in read_csv(out_dir / "exclusions.csv")] == [("t_surv", "no_usable_seed")]
    assert not [r for r in read_csv(out_dir / "task_results.csv") if r["task"] == "t_surv"]


def test_registry_check_accepts_raw_target_alias_and_rejects_mismatch(tmp_path):
    cfg = pp.load_panel_config(make_config(tmp_path))
    t = pp.PanelTask("d1", "OS", "reg_os", "survival", "survival", "case", "e", "t")
    table = {"reg_os": {"benchmark_family": "pathobench", "canonical_target": "os_surgen", "raw_target_columns": {"surgen_sr386": "OS"}, "task_type": "survival"}}
    assert pp.registry_check(t, Path("x/OS/k=all.tsv"), Path("x"), table)[0] == ""
    table["reg_os"]["raw_target_columns"] = {"surgen_sr386": "PFS"}
    assert pp.registry_check(t, Path("x/OS/k=all.tsv"), Path("x"), table)[0] == pp.R_REGISTRY
    assert pp.registry_check(t, Path("x"), Path("x"), {})[0] == pp.R_REGISTRY


def test_real_panel_config_is_frozen_and_complete():
    cfg = pp.load_panel_config()
    assert len(cfg.tasks) == 13 and cfg.n_bootstrap == 2000 and (cfg.cls_min_excluded_below, cfg.cls_min_primary) == (10, 20)
    assert (cfg.surv_min_excluded_below, cfg.surv_min_primary) == (20, 40)
    fam = {}
    for t in cfg.tasks:
        fam.setdefault(t.family, []).append(t.split_task)
    assert sorted(fam) == ["molecular", "morphology", "progression_outcome", "survival"]
    assert fam["survival"] == ["OS"] and not any("grad" in t.split_task.lower() for t in cfg.tasks)


def test_real_survival_module_contract_is_consumed(tmp_path):
    """Integration with the real src/wsi_pipeline/pathobench_survival.run_survival_task on synthetic data."""
    surv = pytest.importorskip("src.wsi_pipeline.pathobench_survival")
    root, cfgp = make_store(tmp_path, tasks=[DEFAULT_TASKS[3]])
    cfg = pp.load_panel_config(cfgp)
    res = pp.resolve_rep_dirs(cfg, root / "caches")
    plans = pp.plan_all(cfg, list(cfg.tasks), root, res, tasks_table={})
    assert plans[0].eligibility == "primary"
    out_dir, done = run_panel(tmp_path, cfg, plans, root, res, runner=surv.run_survival_task, n_boot=20)
    deltas = [r for r in read_csv(out_dir / "paired_deltas.csv") if r["task"] == "t_surv"]
    assert {r["metric"] for r in deltas} == {"uno_c", "harrell_c", "ibs"}
    assert next(r for r in deltas if r["metric"] == "ibs")["delta_direction"] == "lower_is_better"
    assert any(r["risk"] for r in read_csv(out_dir / "predictions.csv"))
    assert done["n_tasks_run"] == 1
