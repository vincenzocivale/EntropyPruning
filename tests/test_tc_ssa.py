"""TC-SSA plumbing (CPU): vendored official model, official training loop, panel fold hook, arm id."""
import numpy as np
import pytest
import torch

from src.wsi_pipeline import efficiency as ef
from src.wsi_pipeline import pathobench_panel as pp
from src.wsi_pipeline import tc_ssa as tc


def _bags(n, d=16, seed=0):
    rng = np.random.RandomState(seed)
    y = np.arange(n) % 2
    bags = [torch.from_numpy((rng.randn(rng.randint(5, 30), d) + 2.0 * y[i]).astype(np.float16)) for i in range(n)]
    return bags, y


def test_official_model_routing_shapes_and_backward():
    torch.manual_seed(0)
    m = tc.build_model(3, 16, num_slots=32).train()
    x = torch.randn(1, 50, 16)
    toks, aux, stats = m.compressor(x, return_routing_stats=True)
    assert toks.shape == (1, 32, 16) and m.compressor.top_k == 2
    assert float(stats["slot_counts"].sum()) == pytest.approx(50 * 2)  # every patch routed to exactly 2 slots
    logits, aux = m(x)
    assert logits.shape == (1, 3) and float(aux) > 0
    (torch.nn.functional.cross_entropy(logits, torch.tensor([1])) + 0.1 * aux).backward()
    assert m.compressor.gate.weight.grad is not None and m.compressor.experts[0].net[0].weight.grad is not None
    assert float(m.eval()(x)[1]) == 0.0  # no aux loss / gate noise at inference


def test_train_predict_proba():
    bags, y = _bags(24)
    P, log = tc.train_predict(bags[:16], y[:16], bags[16:20], y[16:20], bags[20:], 2, seed=0, hp={"num_epochs": 2})
    assert P.shape == (4, 2) and np.allclose(P.sum(1), 1) and log["epochs_run"] == 2 and not log["amp"]


def test_inner_split_case_disjoint():
    y = np.array([0, 1] * 10)
    groups = np.array([f"c{i // 2}" for i in range(20)])
    tr, va = tc.inner_split(y, groups, seed=1)
    assert len(va) and not set(groups[tr]) & set(groups[va]) and len(tr) + len(va) == 20


def test_panel_hook_same_folds_and_schema(tmp_path):
    bags, y = _bags(12)
    store = {f"s{i}": bags[i].numpy() for i in range(12)}
    folds = np.array([["train"] * 8 + ["test"] * 4, ["test"] * 4 + ["train"] * 8], dtype=object).T
    tbl = pp.SampleTable([f"s{i}" for i in range(12)], [f"s{i}" for i in range(12)], [[f"s{i}"] for i in range(12)],
                         [str(v) for v in y], folds, ("fold_0", "fold_1"))
    fit = tc.TcSsaFitter({"ds": tmp_path}, hp={"num_epochs": 1, "num_slots": 4}, log_path=tmp_path / "log.jsonl",
                         loader=lambda d, s: store[s])
    pp.REP_FITTERS[tc.REP_ID] = fit
    try:
        res = pp.run_representation(tbl, np.zeros((12, 1)), ["0", "1"], seed=42, threshold=0.5, dataset="ds", task="t",
                                    rep=tc.REP_ID, semantics="monte_carlo")
    finally:
        pp.REP_FITTERS.pop(tc.REP_ID)
    assert res.n_scored_folds == 2 and len(res.fold_rows) == 8
    assert set(res.fold_rows[0]) == {"dataset", "task", "representation", "fold", "sample_id", "case_id", "y_true", "y_score"}
    assert {r["representation"] for r in res.fold_rows} == {tc.REP_ID}
    assert len((tmp_path / "log.jsonl").read_text().splitlines()) == 2


def test_installed_restores_probe(tmp_path):
    fit = tc.TcSsaFitter({"ds": tmp_path})
    orig = pp.embedding_available
    with tc.installed(fit):
        assert pp.REP_FITTERS[tc.REP_ID] is fit and pp.embedding_available is not orig
    assert pp.embedding_available is orig and tc.REP_ID not in pp.REP_FITTERS


def test_arm_id_and_timing_model():
    arm = ef.parse_arm(tc.REP_ID)
    assert (arm.method, arm.eaf, arm.readout, arm.budget, arm.seed) == ("tc_ssa", "none", "mil", None, 0)
    with pytest.raises(ValueError):
        ef.parse_arm("bl__tc_ssa__slots32__tile_wsi__titan")
    with pytest.raises(ValueError):
        ef.parse_arm("bl__random_k__r0.10_s0__none__mil")
    with torch.inference_mode():
        out = tc.timing_model()(torch.randn(1, 40, 1024))[0]
    assert out.shape == (1, 2)
    assert ef.TILE_ENCODER_OF["tc_ssa"] == "uni" and ef.NATIVE_GRID_METHODS["tc_ssa"] == "slots32"


def test_reads_the_uni_cache(tmp_path):
    assert tc.TILE_SUBDIR == "uni@0.5mpp" and tc.INPUT_DIM == 1024
    assert tc.tile_dir(tmp_path, "ucla_lung_v1") == tmp_path / "tile_eaf/ucla_lung_v1/uni@0.5mpp"
