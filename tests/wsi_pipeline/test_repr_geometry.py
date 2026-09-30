import numpy as np
import pytest

from src.wsi_pipeline import repr_geometry as rg
from tests.helpers.no_gpu import forbid_gpu


@pytest.fixture(autouse=True)
def _nogpu(monkeypatch):
    with forbid_gpu(monkeypatch):
        yield


def _rot(d, seed=0):
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(d, d)))
    return q


def test_cosine_exact_bruteforce():
    r = np.random.default_rng(0)
    a, b = r.normal(size=(20, 7)), r.normal(size=(20, 7))
    ref = np.array([x @ y / np.linalg.norm(x) / np.linalg.norm(y) for x, y in zip(a, b)])
    assert np.allclose(rg.paired_cosine(a, b), ref)
    ac, bc = a - a.mean(0), b - b.mean(0)
    ref_c = np.array([x @ y / np.linalg.norm(x) / np.linalg.norm(y) for x, y in zip(ac, bc)])
    assert np.allclose(rg.paired_cosine(a, b, centre=True), ref_c)


def test_cka_bruteforce_gram_and_invariance():
    r = np.random.default_rng(1)
    x, y = r.normal(size=(30, 6)), r.normal(size=(30, 9))
    xc, yc = x - x.mean(0), y - y.mean(0)
    K, L = xc @ xc.T, yc @ yc.T
    ref = (K * L).sum() / np.sqrt((K * K).sum() * (L * L).sum())
    assert rg.linear_cka(x, y) == pytest.approx(ref)
    assert rg.linear_cka(x, x) == pytest.approx(1.0)
    z = x @ _rot(6) * 3.7 + 5.0                      # rotation + isotropic scale (+ shift)
    assert rg.linear_cka(x, z) == pytest.approx(1.0)
    assert rg.linear_cka(x, y) == pytest.approx(rg.linear_cka(x @ _rot(6, 2) * 0.1, y * 9))


def test_weighted_cka_equals_duplicated_sample():
    r = np.random.default_rng(2)
    x, y = r.normal(size=(12, 4)), r.normal(size=(12, 4)) + 0.3 * r.normal(size=(12, 4))
    w = np.array([0, 2, 1, 3, 0, 1, 1, 0, 2, 1, 1, 1])
    idx = np.repeat(np.arange(12), w)
    assert rg.linear_cka(x, y, w) == pytest.approx(rg.linear_cka(x[idx], y[idx]))


def test_identical_representations():
    x = np.random.default_rng(3).normal(size=(40, 8))
    assert np.allclose(rg.paired_cosine(x, x), 1) and np.allclose(rg.paired_cosine(x, x, True), 1)
    assert rg.linear_cka(x, x) == pytest.approx(1)
    d = rg.pairwise_distances(x)
    c = rg.distance_correlations(d, d)
    assert c["pearson"] == pytest.approx(1) and c["spearman"] == pytest.approx(1)
    ds = rg.distortion_summary(d, d)
    assert ds["rel_distortion_norm_mean"] == pytest.approx(0) and ds["scale_s"] == pytest.approx(1)
    for k in rg.KS[:2]:
        nb = rg.knn_indices(x, k)
        j, o = rg.knn_retention(nb, nb)
        assert (j == 1).all() and (o == 1).all()


def test_rotation_scaling_invariance_of_geometry():
    x = np.random.default_rng(4).normal(size=(50, 6))
    z = x @ _rot(6, 5) * 2.5
    dx, dz = rg.pairwise_distances(x), rg.pairwise_distances(z)
    assert rg.distance_correlations(dx, dz)["pearson"] == pytest.approx(1)
    ds = rg.distortion_summary(dx, dz)
    assert ds["scale_s"] == pytest.approx(2.5) and ds["rel_distortion_norm_mean"] == pytest.approx(0, abs=1e-9)
    assert ds["rel_distortion_raw_mean"] == pytest.approx(1.5)
    j, _ = rg.knn_retention(rg.knn_indices(x, 5), rg.knn_indices(z, 5))
    assert (j == 1).all()


def test_independent_random_near_chance():
    r = np.random.default_rng(5)
    n = 400
    x, y = r.normal(size=(n, 16)), r.normal(size=(n, 16))
    for k in (5, 20):
        j, o = rg.knn_retention(rg.knn_indices(x, k), rg.knn_indices(y, k))
        ch = rg.chance_knn(n, k)
        assert o.mean() == pytest.approx(ch["overlap"], abs=0.02)
        assert j.mean() == pytest.approx(ch["jaccard"], abs=0.02)
    assert abs(rg.linear_cka(x, y)) < 0.2


def test_chance_formula_matches_monte_carlo():
    n, k = 30, 5
    rng = np.random.default_rng(6)
    js = []
    for _ in range(20000):
        a, b = set(rng.choice(n - 1, k, replace=False)), set(rng.choice(n - 1, k, replace=False))
        js.append(len(a & b) / len(a | b))
    assert np.mean(js) == pytest.approx(rg.chance_knn(n, k)["jaccard"], abs=0.004)
    assert rg.chance_knn(n, k)["overlap"] == pytest.approx(k / (n - 1))


def test_knn_hand_example():
    # 1-D points 0,1,2,10,11,12 ; Full vs EAF where point 2 and 3 swap roles
    F = np.array([[0], [1], [2], [10], [11], [12]], float)
    E = np.array([[0], [1], [10], [2], [11], [12]], float)
    nf, ne = rg.knn_indices(F, 2), rg.knn_indices(E, 2)
    assert nf.tolist() == [[1, 2], [0, 2], [1, 0], [4, 5], [3, 5], [4, 3]]
    j, o = rg.knn_retention(nf, ne)
    inter = [len(set(a) & set(b)) for a, b in zip(nf.tolist(), ne.tolist())]
    assert np.allclose(o, np.array(inter) / 2) and np.allclose(j, np.array(inter) / (4 - np.array(inter)))
    assert inter[0] == 1 and j[0] == pytest.approx(1 / 3)


def test_deterministic_tie_breaking():
    x = np.array([[0.0], [1.0], [-1.0], [1.0], [-1.0]])          # from point 0: four ties at distance 1
    assert rg.knn_indices(x, 3).tolist()[0] == [1, 2, 3]
    assert rg.knn_indices(x, 3).tolist() == rg.knn_indices(x.copy(), 3).tolist()


def test_pair_sampling_determinism():
    a = rg.sample_pairs(5000, 10000, 7)
    b = rg.sample_pairs(5000, 10000, 7)
    c = rg.sample_pairs(5000, 10000, 8)
    assert (a[0] == b[0]).all() and (a[1] == b[1]).all() and not (len(a[0]) == len(c[0]) and (a[0] == c[0]).all())
    assert (a[0] < a[1]).all()
    x = np.random.default_rng(0).normal(size=(30, 4))
    d = rg.pairwise_distances(x)
    r1 = rg.distance_correlations(d, d * 2, 3, all_pairs_max_n=10, sample_size=200)
    r2 = rg.distance_correlations(d, d * 2, 3, all_pairs_max_n=10, sample_size=200)
    assert r1 == r2 and r1["pair_mode"].startswith("sample_")
    assert rg.distance_correlations(d, d, 0)["pair_mode"] == "all_pairs"


def test_case_bootstrap_resamples_cases_together():
    cases = np.array(["a", "a", "a", "b", "c", "c", "d"])
    W = rg.case_bootstrap_weights(cases, 200, 1)
    assert W.shape == (200, 7)
    assert (W[:, 0] == W[:, 1]).all() and (W[:, 1] == W[:, 2]).all() and (W[:, 4] == W[:, 5]).all()
    assert ((W[:, 0] + W[:, 3] + W[:, 4] + W[:, 6]) == 4).all()      # 4 cases drawn per replicate
    assert (W[:, 0] % 1 == 0).all() and W[:, 0].max() >= 2
    assert (rg.case_bootstrap_weights(cases, 200, 1) == W).all()


def test_bootstrap_pair_stats_match_duplicated_sample():
    r = np.random.default_rng(8)
    x, y = r.normal(size=(15, 4)), r.normal(size=(15, 4)) + 0.5 * r.normal(size=(15, 4))
    dF, dE = rg.pairwise_distances(x), rg.pairwise_distances(y)
    w = np.array([[1, 2, 0, 1, 1, 0, 3, 1, 0, 1, 1, 2, 0, 1, 1]], float)
    s = 1.3
    pear, dist = rg.bootstrap_pair_stats(dF, dE, s, w)
    idx = np.repeat(np.arange(15), w[0].astype(int))
    ii, jj = np.triu_indices(len(idx), 1)
    keep = idx[ii] != idx[jj]                                     # distinct-slide pairs only
    f, e = dF[idx[ii], idx[jj]][keep], dE[idx[ii], idx[jj]][keep]
    assert pear[0] == pytest.approx(np.corrcoef(f, e)[0, 1])
    assert dist[0] == pytest.approx((np.abs(e - s * f) / (s * f)).mean())


def test_unknown_n_tiles_kept_and_summaries():
    v = np.array([0.1, 0.5, 0.9])
    assert rg.summarize(v)["n"] == 3
    lo, hi = rg.ci_of_weighted_mean(v, rg.case_bootstrap_weights(np.array([0, 1, 2]), 100, 0))
    assert 0.1 <= lo <= hi <= 0.9


def test_fingerprint_detects_change(tmp_path):
    d = tmp_path / "c"
    d.mkdir()
    (d / "a").write_text("x")
    f0 = rg.fingerprint_dirs([d])
    assert rg.fingerprint_dirs([d]) == f0
    (d / "b").write_text("y")
    assert rg.fingerprint_dirs([d]) != f0


def test_write_csv_exclusive(tmp_path):
    p = tmp_path / "x.csv"
    rg.write_csv_exclusive(p, [{"a": 1}])
    with pytest.raises(FileExistsError):
        rg.write_csv_exclusive(p, [{"a": 1}])
