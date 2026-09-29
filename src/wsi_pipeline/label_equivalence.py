"""Pure logic for the TCGA <-> CPTAC label-equivalence audit (no I/O, no network).

Question answered: are the CPTAC (Patho-Bench-derived) labels of the six external_v1 tasks
semantically the same variable as the TCGA labels built by
``scripts/data/build_tcga_cptac_benchmark_labels.py``?  This module only holds the deterministic
pieces (case-id normalisation, mutation-label derivation from MAF-like rows, case-level comparison,
status rules); the driver ``scripts/evaluation/audit_label_equivalence.py`` does the reading/writing.

Nothing here looks at model performance.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

# --------------------------------------------------------------------------------------
# Variant-class sets (MAF ``Variant_Classification`` / cBioPortal ``mutationType`` vocabulary)
# --------------------------------------------------------------------------------------
# Protein-altering exactly as Vasaikar 2019 STAR Methods (non-synonymous SNVs, frameshift and
# non-frameshift INDELs, stop gains); splice-site / start-site / stop-loss are NOT listed there.
PROTEIN_ALTERING = frozenset({
    "Missense_Mutation", "Nonsense_Mutation", "Frame_Shift_Del", "Frame_Shift_Ins",
    "In_Frame_Del", "In_Frame_Ins",
})
# Non-silent coding + canonical splice site (what the LUAD Table S1 *_MUTATION_STATUS columns contain).
NONSILENT_CODING = PROTEIN_ALTERING | frozenset({"Splice_Site", "Nonstop_Mutation", "Translation_Start_Site"})
# cBioPortal PanCanAtlas profile as fetched by the TCGA builder: adds Splice_Region.
CBIOPORTAL_IMPORTED = NONSILENT_CODING | frozenset({"Splice_Region"})
ANY_ROW = None  # sentinel: every MAF row counts (incl. Silent/Intron/UTR/Flank/RNA)

VARIANT_CLASS_SETS: dict[str, frozenset[str] | None] = {
    "protein_altering": PROTEIN_ALTERING,
    "nonsilent_coding": NONSILENT_CODING,
    "cbioportal_imported": CBIOPORTAL_IMPORTED,
    "any_row": ANY_ROW,
}

STATUSES = ("equivalent", "partially_equivalent", "not_equivalent", "unverifiable")
EVIDENCE_LEVELS = ("regenerated_from_primary", "documented_only", "unreachable")

# Frozen a-priori thresholds (stated in the JSON provenance as well).
AGREEMENT_EQUIVALENT = 1.0        # equivalent: 100% of overlapping cases must agree
AGREEMENT_PARTIAL_MIN = 0.90      # below this the on-disk labels do not reproduce the official source
HARMONIZATION_FLIP_MATERIAL = 0.20  # > 20% of TCGA calls change under CPTAC semantics -> not equivalent
MIN_CASES_COMPARED = 20


# --------------------------------------------------------------------------------------
# Case ids
# --------------------------------------------------------------------------------------
_BAR_C3 = re.compile(r"^(C3[LN]-\d{5})")


def normalize_case_id(raw: str, *, cohort: str | None = None) -> str:
    """Map an official-source id to the id used by the IDC/Patho-Bench manifests.

    * CPTAC-2 (BRCA/COAD) ids in paper tables come as ``X01BR001`` -> ``01BR001``; already
      normalised ids (``01CO001``) are unchanged.
    * CPTAC-3 ids ``C3N-01799`` / ``C3L-00080-01`` -> ``C3N-01799`` / ``C3L-00080``.
    Anything else is returned stripped (the caller reports unmatched ids explicitly).
    """
    s = str(raw).strip()
    m = _BAR_C3.match(s)
    if m:
        return m.group(1)
    if re.match(r"^X\d{2}[A-Z]{2}\d{3}$", s):
        return s[1:]
    return s


def case_from_manifest_wsi(wsi: str) -> str:
    """``cptac_brca/<case>/<study>/<series>/<uuid>.dcm`` -> case (second component)."""
    parts = wsi.split("/")
    return parts[1] if len(parts) > 1 else ""


def slide_id_from_manifest_wsi(wsi: str) -> str:
    name = wsi.split("/")[-1]
    return name[:-4] if name.endswith(".dcm") else name


def slide_labels_to_case_labels(
    slide_labels: Mapping[str, Any], slide_to_case: Mapping[str, str]
) -> tuple[dict[str, int], list[str], list[str]]:
    """Collapse slide-level labels to case-level.

    Returns (case->label, cases_with_conflicting_labels, slide_ids_without_case).  A conflicting
    case is kept out of the returned mapping (a real label conflict must not be resolved silently).
    """
    per_case: dict[str, set[int]] = {}
    unresolved: list[str] = []
    for sid, lab in slide_labels.items():
        case = slide_to_case.get(sid)
        if not case:
            unresolved.append(sid)
            continue
        per_case.setdefault(case, set()).add(int(lab))
    out = {c: next(iter(v)) for c, v in per_case.items() if len(v) == 1}
    conflicts = sorted(c for c, v in per_case.items() if len(v) > 1)
    return out, conflicts, sorted(unresolved)


# --------------------------------------------------------------------------------------
# Label derivation from mutation rows
# --------------------------------------------------------------------------------------
def mutation_labels(
    rows: Iterable[tuple[str, str, str]],
    gene: str,
    classes: frozenset[str] | None,
    universe: Iterable[str],
) -> dict[str, int]:
    """Case-level mutant(1)/wildtype(0) for ``gene``.

    ``rows`` are (case_id, hugo_symbol, variant_class).  A case is mutant when at least one row for
    ``gene`` has a variant class in ``classes`` (``None`` = any row).  Every case in ``universe``
    (= sequenced cases) that is not mutant is wildtype; mutant cases outside the universe are kept
    (they are evidently sequenced).
    """
    mutant = {c for c, g, vc in rows if g == gene and (classes is None or vc in classes)}
    labels = {c: 0 for c in universe}
    for c in mutant:
        labels[c] = 1
    return labels


def msi_labels_from_status(status_by_case: Mapping[str, str]) -> dict[str, int]:
    """MSI-H -> 1, MSS / MSI-L -> 0, anything else (NA, '[Not Available]', '') -> no call (dropped)."""
    out: dict[str, int] = {}
    for c, v in status_by_case.items():
        s = str(v).strip().upper().replace("_", "-")
        if s in ("MSI-H", "MSIH", "MSI-HIGH"):
            out[c] = 1
        elif s in ("MSS", "MSI-L", "MSIL", "MSI-LOW"):
            out[c] = 0
    return out


# --------------------------------------------------------------------------------------
# Comparison
# --------------------------------------------------------------------------------------
@dataclass
class Comparison:
    n_cases_compared: int
    n_match: int
    n_disagree: int
    n_only_patho_bench: int
    n_only_official: int
    disagreements: list[dict[str, Any]] = field(default_factory=list)
    only_patho_bench: list[str] = field(default_factory=list)
    only_official: list[str] = field(default_factory=list)

    @property
    def agreement(self) -> float:
        return self.n_match / self.n_cases_compared if self.n_cases_compared else float("nan")


def compare_labels(patho_bench: Mapping[str, int], official: Mapping[str, int]) -> Comparison:
    """Case-by-case comparison on the intersection of case ids."""
    pb = {str(k): int(v) for k, v in patho_bench.items()}
    off = {str(k): int(v) for k, v in official.items()}
    both = sorted(set(pb) & set(off))
    dis = [{"case_id": c, "patho_bench_label": pb[c], "official_label": off[c]} for c in both if pb[c] != off[c]]
    only_pb = sorted(set(pb) - set(off))
    only_off = sorted(set(off) - set(pb))
    return Comparison(
        n_cases_compared=len(both),
        n_match=len(both) - len(dis),
        n_disagree=len(dis),
        n_only_patho_bench=len(only_pb),
        n_only_official=len(only_off),
        disagreements=dis,
        only_patho_bench=only_pb,
        only_official=only_off,
    )


# --------------------------------------------------------------------------------------
# Status rules
# --------------------------------------------------------------------------------------
def classify_status(
    *,
    evidence_level: str,
    n_cases_compared: int,
    n_disagree: int,
    definitions_differ: bool,
    tcga_flip_fraction: float | None = None,
    biological_definition_differs: bool = False,
    min_cases: int = MIN_CASES_COMPARED,
) -> tuple[str, str]:
    """Return (status, reason).  Rules (frozen, model-performance independent):

    * evidence not ``regenerated_from_primary`` or fewer than ``min_cases`` compared -> unverifiable.
    * biological definition differs, OR agreement of on-disk labels with the regenerated official
      labels < 0.90, OR > 20% of TCGA calls would change under CPTAC semantics -> not_equivalent.
    * definitions identical AND 100% of overlapping cases agree -> equivalent.
    * otherwise (definitions differ in a documented way that changes a minority of calls, or a few
      case-level disagreements remain) -> partially_equivalent.
    """
    if evidence_level not in EVIDENCE_LEVELS:
        raise ValueError(f"unknown evidence_level {evidence_level!r}")
    if evidence_level != "regenerated_from_primary":
        return "unverifiable", f"evidence_level={evidence_level}: official labels not regenerated"
    if n_cases_compared < min_cases:
        return "unverifiable", f"only {n_cases_compared} overlapping cases (< {min_cases})"
    agreement = 1.0 - n_disagree / n_cases_compared
    if biological_definition_differs:
        return "not_equivalent", "biological definition differs materially"
    if agreement < AGREEMENT_PARTIAL_MIN:
        return "not_equivalent", f"on-disk labels agree with official source on only {agreement:.3f} of cases"
    if tcga_flip_fraction is not None and tcga_flip_fraction > HARMONIZATION_FLIP_MATERIAL:
        return "not_equivalent", f"{tcga_flip_fraction:.3f} of TCGA calls change under CPTAC semantics"
    if not definitions_differ and n_disagree == 0:
        return "equivalent", "definitions identical and 100% of overlapping cases agree"
    parts = []
    if definitions_differ:
        parts.append("TCGA and CPTAC definitions differ in a documented way")
    if n_disagree:
        parts.append(f"{n_disagree}/{n_cases_compared} overlapping cases disagree")
    if tcga_flip_fraction:
        parts.append(f"{tcga_flip_fraction:.3f} of TCGA calls would change under CPTAC semantics")
    return "partially_equivalent", "; ".join(parts) or "minor differences"
