from __future__ import annotations

import numpy as np
import pytest

from genloss.representation_similarity import (
    centered_gram, linear_cka, hsic_corrected_cka, pca_spectrum,
    retained_basis, svcca, permutation_reference,
)


def test_cka_matches_feature_formula_and_invariances():
    rng = np.random.default_rng(7)
    x, y = rng.normal(size=(100, 8)), rng.normal(size=(100, 12))
    xc, yc = x - x.mean(0), y - y.mean(0)
    expected = np.linalg.norm(xc.T @ yc)**2 / (
        np.linalg.norm(xc.T @ xc) * np.linalg.norm(yc.T @ yc))
    assert linear_cka(centered_gram(x), centered_gram(y)) == pytest.approx(expected)
    q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    assert linear_cka(centered_gram(x), centered_gram(3 * x @ q + 5)) == pytest.approx(1)


def test_cca_is_invariant_to_full_rank_remapping_without_truncation():
    rng = np.random.default_rng(12)
    x = rng.normal(size=(120, 6))
    mapping = rng.normal(size=(6, 6)) + 4 * np.eye(6)
    a, b = pca_spectrum(centered_gram(x), 1), pca_spectrum(centered_gram(x @ mapping), 1)
    result = svcca(a, b, 64)
    assert result['raw_pca_rank'] == result['adapted_pca_rank'] == 6
    assert result['svcca_mean'] == pytest.approx(1)
    assert linear_cka(centered_gram(x), centered_gram(x @ mapping)) < .99


def test_cap_reports_variance_loss_and_excludes_zero_singular_values():
    rng = np.random.default_rng(42)
    gram = centered_gram(rng.normal(size=(90, 40)))
    pca = pca_spectrum(gram)
    result = svcca(pca, pca, 5)
    assert result['raw_pca_rank'] == 5
    assert result['raw_retained_variance'] < .99
    assert not result['variance_target_met']
    assert result['svcca_mean'] == pytest.approx(1)
    assert np.allclose(retained_basis(pca, 5)[0].T @ retained_basis(pca, 5)[0], np.eye(5))


def test_constant_features_are_undefined_even_against_themselves():
    gram = centered_gram(np.ones((80, 30)))
    pca = pca_spectrum(gram)
    assert np.isnan(linear_cka(gram, gram))
    assert np.isnan(hsic_corrected_cka(gram, gram))
    assert np.isnan(svcca(pca, pca)['svcca_mean'])
    assert pca.numerical_rank == 0


def test_shuffle_reference_and_negative_corrected_cka_are_not_clipped():
    rng = np.random.default_rng(18)
    x = rng.normal(size=(100, 5))
    gram = centered_gram(x)
    pca = pca_spectrum(gram)
    null = permutation_reference(gram, gram, pca, pca,
                                 [rng.permutation(100) for _ in range(10)])
    assert 0 < null['cka_shuffle_mean'] < .3
    assert 0 < null['svcca_shuffle_mean'] < .5
    scores = [hsic_corrected_cka(gram, centered_gram(rng.normal(size=(100, 5))))
              for _ in range(30)]
    assert min(scores) < 0


def test_full_sample_rank_cca_degeneracy_is_exposed():
    rng = np.random.default_rng(42)
    a = pca_spectrum(centered_gram(rng.normal(size=(25, 60))), 1)
    b = pca_spectrum(centered_gram(rng.normal(size=(25, 60))), 1)
    result = svcca(a, b, 64)
    assert result['svcca_mean'] == pytest.approx(1)
    assert result['forced_unit_correlations'] == 24


def test_one_dimensional_svcca_equals_absolute_pearson_correlation():
    rng = np.random.default_rng(9)
    x = rng.normal(size=(150, 1))
    y = -.6 * x + rng.normal(size=(150, 1))
    result = svcca(pca_spectrum(centered_gram(x)), pca_spectrum(centered_gram(y)))
    expected = abs(np.corrcoef(x[:, 0], y[:, 0])[0, 1])
    assert result["svcca_mean"] == pytest.approx(expected, abs=1e-12)


def test_hsic_correction_matches_independent_unbiased_trace_formula():
    rng = np.random.default_rng(27)
    x, y = rng.normal(size=(60, 8)), rng.normal(size=(60, 13))

    def hsic(a, b):
        k, l = a @ a.T, b @ b.T
        np.fill_diagonal(k, 0)
        np.fill_diagonal(l, 0)
        n = len(a)
        return (np.trace(k @ l) + k.sum()*l.sum()/((n-1)*(n-2))
                - 2 * (k @ l).sum()/(n-2)) / (n*(n-3))

    expected = hsic(x, y) / np.sqrt(hsic(x, x)*hsic(y, y))
    actual = hsic_corrected_cka(centered_gram(x), centered_gram(y))
    assert actual == pytest.approx(expected, abs=1e-12)
