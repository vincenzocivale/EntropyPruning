"""Formal audit of BRACS case-level label heterogeneity and split integrity (CPU-only, stdlib only).

BRACS carries one label per slide (region-level pathology consensus over the slide's ROIs), not per
patient, so slides of one ``case_id`` can carry different labels. This module reports, from the official
PathoBench split files, (i) label heterogeneity within cases, (ii) whether the official split keeps every
case on one side in every fold, and (iii) a DESCRIPTIVE post-hoc breakdown of already-computed predictions
on slides from label-agreeing vs label-disagreeing cases. It never re-infers, retrains or decides anything.
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Mapping, Sequence

FINE_NAMES = {"0": "ADH", "1": "DCIS", "2": "FEA", "3": "IC", "4": "N", "5": "PB", "6": "UDH"}
COARSE_NAMES = {"0": "Atypical", "1": "Benign", "2": "Malignant"}
LABEL_NAMES = {"slidelevel_coarse": COARSE_NAMES, "slidelevel_fine": FINE_NAMES}


def read_split(path: Path, label_col: str) -> list[dict]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if rows:
        need = {"case_id", "slide_id", label_col}
        if not need <= set(rows[0]):
            raise ValueError(f"{path}: missing columns {sorted(need - set(rows[0]))}")
    return rows


def fold_columns(rows: Sequence[Mapping]) -> list[str]:
    cols = [c for c in rows[0] if c.startswith("fold_")]
    return sorted(cols, key=lambda c: int(c.split("_")[1]))


def _name(task: str, lab: str) -> str:
    return LABEL_NAMES.get(task, {}).get(str(lab), str(lab))


def group_cases(rows: Sequence[Mapping], label_col: str) -> dict[str, list[Mapping]]:
    out: dict[str, list[Mapping]] = defaultdict(list)
    for r in rows:
        out[r["case_id"]].append(r)
    return dict(out)


def case_audit_rows(rows: Sequence[Mapping], task: str, label_col: str) -> list[dict]:
    """One row per case with label multiset, per-fold roles per slide and case-disjointness."""
    folds = fold_columns(rows)
    res = []
    for case, slides in sorted(group_cases(rows, label_col).items(), key=lambda kv: kv[0]):
        labs = Counter(_name(task, s[label_col]) for s in slides)
        multiset = "|".join(f"{k}:{v}" for k, v in sorted(labs.items()))
        roles = {}
        split_folds = []
        for f in folds:
            r = [s[f] for s in slides]
            roles[f] = "|".join(f"{s['slide_id']}={s[f]}" for s in slides)
            if len(set(r)) > 1:
                split_folds.append(f)
        row = {
            "task": task, "case_id": case, "n_slides": len(slides), "n_distinct_labels": len(labs),
            "label_multiset": multiset, "label_pattern": "+".join(sorted(labs)),
            "majority_label_share": round(max(labs.values()) / len(slides), 6),
            "slide_ids": "|".join(s["slide_id"] for s in slides),
        }
        for f in folds:
            row[f"roles_{f}"] = roles[f]
        row["split_across_train_test_in_any_fold"] = bool(split_folds)
        row["folds_with_train_test_split"] = "|".join(split_folds)
        res.append(row)
    return res


def case_disjointness(rows: Sequence[Mapping]) -> dict:
    """Per-fold count of cases with slides on both train and test, plus violation list."""
    folds = fold_columns(rows)
    cases = group_cases(rows, "")
    viol = []
    per_fold = {}
    for f in folds:
        n = 0
        for c, sl in cases.items():
            if {"train", "test"} <= {s[f] for s in sl}:
                n += 1
                viol.append((f, c))
        per_fold[f] = n
    return {"per_fold": per_fold, "violations": viol, "case_disjoint": not viol}


def test_slides_in_disagreeing_cases(rows: Sequence[Mapping], label_col: str) -> dict[str, dict]:
    folds = fold_columns(rows)
    dis = {c for c, sl in group_cases(rows, label_col).items() if len({s[label_col] for s in sl}) > 1}
    out = {}
    for f in folds:
        test = [s for s in rows if s[f] == "test"]
        out[f] = {"n_test_slides": len(test), "n_test_slides_disagreeing": sum(s["case_id"] in dis for s in test),
                  "n_test_cases_disagreeing": len({s["case_id"] for s in test if s["case_id"] in dis})}
    return out


def summary_rows(rows: Sequence[Mapping], task: str, label_col: str) -> list[dict]:
    """Long-format (task, section, key, value) summary rows."""
    car = case_audit_rows(rows, task, label_col)
    dis = [r for r in car if r["n_distinct_labels"] > 1]
    out: list[dict] = []

    def add(section, key, value):
        out.append({"task": task, "section": section, "key": key, "value": value})

    add("overview", "n_slides", len(rows))
    add("overview", "n_cases", len(car))
    add("overview", "n_cases_multi_slide", sum(r["n_slides"] > 1 for r in car))
    add("overview", "n_slides_in_multi_slide_cases", sum(r["n_slides"] for r in car if r["n_slides"] > 1))
    add("overview", "n_cases_with_label_disagreement", len(dis))
    add("overview", "n_slides_in_disagreeing_cases", sum(r["n_slides"] for r in dis))
    add("overview", "share_multi_slide_cases_disagreeing", round(len(dis) / max(1, sum(r["n_slides"] > 1 for r in car)), 6))
    for k, v in sorted(Counter(r["n_slides"] for r in car).items()):
        add("n_slides_per_case", str(k), v)
    for k, v in sorted(Counter(r["label_pattern"] for r in dis).items(), key=lambda kv: (-kv[1], kv[0])):
        add("disagreement_pattern_cases", k, v)
    for k, v in sorted(Counter(r["n_distinct_labels"] for r in dis).items()):
        add("disagreement_n_distinct_labels", str(k), v)
    cd = case_disjointness(rows)
    for f, n in cd["per_fold"].items():
        add("cases_split_train_test", f, n)
    add("overview", "n_fold_case_pairs_split_train_test", len(cd["violations"]))
    add("overview", "case_disjoint_all_folds", cd["case_disjoint"])
    for f, d in test_slides_in_disagreeing_cases(rows, label_col).items():
        add("test_slides_disagreeing", f, f"{d['n_test_slides_disagreeing']}/{d['n_test_slides']} slides; {d['n_test_cases_disagreeing']} cases")
    return out


def check_metadata(rows: Sequence[Mapping], task: str, label_col: str, xlsx_rows: Sequence[Sequence]) -> dict:
    """Cross-check split case_id (= 'c'+Patient Id) and (fine task) WSI label against BRACS.xlsx rows."""
    hdr = [str(h).strip() if h is not None else "" for h in xlsx_rows[0]]
    iw, ip, il = hdr.index("WSI Filename"), hdr.index("Patient Id"), hdr.index("WSI label")
    meta = {r[iw]: (r[ip], r[il]) for r in xlsx_rows[1:] if r and r[iw]}
    n_missing = n_case_mismatch = n_label_mismatch = 0
    for r in rows:
        m = meta.get(r["slide_id"])
        if m is None:
            n_missing += 1
            continue
        if f"c{m[0]}" != r["case_id"]:
            n_case_mismatch += 1
        if task == "slidelevel_fine" and FINE_NAMES.get(str(r[label_col])) != m[1]:
            n_label_mismatch += 1
    return {"n_rows": len(rows), "n_missing_in_xlsx": n_missing, "n_case_id_mismatch": n_case_mismatch,
            "n_fine_label_mismatch": n_label_mismatch if task == "slidelevel_fine" else None}


# ---- descriptive post-hoc breakdown from existing predictions ----------------------------------------------------

def _argmax(score: str) -> int:
    v = [float(x) for x in score.split(";")]
    return max(range(len(v)), key=v.__getitem__)


def balanced_accuracy(y: Sequence[int], p: Sequence[int]) -> float | None:
    rec = []
    for c in sorted(set(y)):
        idx = [i for i, t in enumerate(y) if t == c]
        rec.append(sum(p[i] == c for i in idx) / len(idx))
    return sum(rec) / len(rec) if rec else None


def breakdown(pred_rows: Iterable[Mapping], disagreeing_cases: set[str], task: str, reps: tuple[str, str] = ("full", "eaf_keep15")) -> list[dict]:
    """Per-slide correctness of two representations on slides of agreeing vs disagreeing cases (descriptive)."""
    by = {r: {} for r in reps}
    for r in pred_rows:
        if r["task"] == task and r["representation"] in by:
            by[r["representation"]][r["sample_id"]] = (r["case_id"], int(float(r["y_true"])), _argmax(r["y_score"]))
    a, b = by[reps[0]], by[reps[1]]
    if set(a) != set(b):
        raise ValueError("representations do not cover the same slides")
    groups = {"all": list(a), "agreeing_cases": [s for s in a if a[s][0] not in disagreeing_cases],
              "disagreeing_cases": [s for s in a if a[s][0] in disagreeing_cases]}
    n_all = len(groups["all"])
    out = []
    for g, sids in groups.items():
        if not sids:
            continue
        y = [a[s][1] for s in sids]
        pa, pb = [a[s][2] for s in sids], [b[s][2] for s in sids]
        acc_a = sum(p == t for p, t in zip(pa, y)) / len(y)
        acc_b = sum(p == t for p, t in zip(pb, y)) / len(y)
        ba_a, ba_b = balanced_accuracy(y, pa), balanced_accuracy(y, pb)
        out.append({"task": task, "group": g, "n_slides": len(sids), "n_cases": len({a[s][0] for s in sids}),
                    "share_of_slides": round(len(sids) / n_all, 6),
                    f"acc_{reps[0]}": round(acc_a, 6), f"acc_{reps[1]}": round(acc_b, 6), "delta_acc": round(acc_b - acc_a, 6),
                    "weighted_delta_acc_contribution": round(len(sids) / n_all * (acc_b - acc_a), 6),
                    f"bacc_{reps[0]}": round(ba_a, 6), f"bacc_{reps[1]}": round(ba_b, 6), "delta_bacc": round(ba_b - ba_a, 6),
                    "n_only_first_correct": sum(pa[i] == y[i] and pb[i] != y[i] for i in range(len(y))),
                    "n_only_second_correct": sum(pb[i] == y[i] and pa[i] != y[i] for i in range(len(y))),
                    "n_classes_present": len(set(y)),
                    "label": "DESCRIPTIVE post-hoc; pooled over folds; from existing predictions.csv; no decision use"})
    return out


def write_csv(path: Path, rows: Sequence[Mapping], fields: Sequence[str] | None = None) -> None:
    fields = list(fields or (rows[0].keys() if rows else []))
    with open(path, "x", newline="") as f:  # 'x': never overwrite
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
