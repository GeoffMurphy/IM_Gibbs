"""Tests for the atmosphere and multiplicative-gain blocks.

Run with:  pytest -q tests/test_atm_gain.py
"""

import numpy as np
import pytest

from imgibbs import (
    CompositeBasis, MarginalNoise, ModulatedBasis, airmass, atmosphere_basis,
    atmosphere_cube, deflate_per_pixel, gain_basis, gain_reference,
    legendre_basis, mock_grid, session_fractions,
)
from imgibbs.mock import ALL_SYSTEMATICS, _systematic_names, make_mock

SHAPE = (24, 18, 40)


@pytest.fixture(scope='module')
def grid():
    return mock_grid(SHAPE)


def test_session_fractions_partition_the_map():
    f = session_fractions(SHAPE, n_sessions=4)
    assert f.shape == (4, SHAPE[0] * SHAPE[1])
    assert np.all(f >= 0)
    assert np.allclose(f.sum(axis=0), 1.0)
    # Strips are stacked across the scan: constant along it.
    f2 = f.reshape(4, SHAPE[0], SHAPE[1])
    assert np.allclose(f2, f2[:, :1, :])


def test_airmass():
    assert airmass(90.0) == pytest.approx(1.0)
    assert airmass(30.0) == pytest.approx(2.0)


def test_atmosphere_cube_lies_in_its_basis(grid):
    cube, basis, g = atmosphere_cube(grid.freqs, SHAPE,
                                     rng=np.random.default_rng(0))
    assert basis.n_params == 3 * 2
    assert np.abs(basis.cube(g) - cube).max() < 1e-10 * np.abs(cube).max()
    # Level: t_zenith x airmass at the default elevations.
    assert 2.9 < cube.mean() < 3.8


def test_atmosphere_is_inside_the_foreground_span(grid):
    """Smooth in frequency: without a beam f absorbs it entirely."""
    cube, _, _ = atmosphere_cube(grid.freqs, SHAPE,
                                 rng=np.random.default_rng(1))
    U = legendre_basis(SHAPE[2], 6)
    c2 = cube.reshape(-1, SHAPE[2])
    resid = c2 - (c2 @ U.T) @ U
    assert np.abs(resid).max() < 1e-10 * np.abs(c2).max()


def _gain(grid, seed=0):
    ref = np.random.default_rng(seed).normal(3.5, 0.2, SHAPE)
    return gain_basis(grid.freqs, SHAPE, ref)


def test_modulated_basis_adjoint(grid):
    basis, _ = _gain(grid)
    rng = np.random.default_rng(2)
    x = rng.normal(size=basis.n_params)
    y = rng.normal(size=int(np.prod(SHAPE)))
    lhs = np.dot(basis.apply(x), y)
    rhs = np.dot(x, np.ravel(basis.adjoint(y)))
    assert lhs == pytest.approx(rhs, rel=1e-10)


def test_modulated_gram_matches_explicit(grid):
    basis, _ = _gain(grid)
    T = np.array([basis.apply(e) for e in np.eye(basis.n_params)])
    assert np.allclose(basis.gram(), T @ T.T, rtol=1e-10)


def test_deflate_per_pixel_is_orthogonal_to_the_foreground(grid):
    basis, _ = _gain(grid)
    U = legendre_basis(SHAPE[2], 6)
    d = deflate_per_pixel(basis, U)
    t = d.templates.reshape(d.n_params, -1, SHAPE[2])
    assert np.abs(t @ U.T).max() < 1e-10 * np.abs(t).max()
    assert d.g_shape == basis.g_shape


def test_gain_reference_is_zero_where_flagged(grid):
    rng = np.random.default_rng(3)
    d = rng.normal(3.5, 0.1, SHAPE)
    d[:5] = 0.0
    ref = gain_reference(d, legendre_basis(SHAPE[2], 4))
    assert np.all(ref[:5] == 0)
    assert np.allclose(ref[5:].mean(), 3.5, atol=0.01)


def test_gain_reference_ignores_flagged_channels():
    # A sky that is exactly in the foreground span, with whole channels
    # flagged in some pixels: the reference must reproduce it on every
    # unflagged voxel, not fit the zeros as data.
    rng = np.random.default_rng(4)
    U = legendre_basis(SHAPE[2], 4)
    npix = SHAPE[0] * SHAPE[1]
    sky = (rng.normal(size=(npix, 4)) * [3.5, 0.3, 0.1, 0.05]) @ U
    d = sky.copy()
    d[:, rng.choice(SHAPE[2], 2, replace=False)] = 0.0      # every pixel
    d[: npix // 3, rng.choice(SHAPE[2], 4, replace=False)] = 0.0
    d[-5:] = 0.0                                             # fully flagged
    ref = gain_reference(d.reshape(SHAPE), U).reshape(npix, -1)
    keep = d != 0
    assert np.allclose(ref[keep], sky[keep], rtol=0, atol=1e-10)
    assert np.all(ref[~keep] == 0)


def test_gain_reference_unchanged_without_flags():
    rng = np.random.default_rng(5)
    U = legendre_basis(SHAPE[2], 4)
    d = rng.normal(3.5, 0.1, SHAPE)
    d2 = d.reshape(-1, SHAPE[2])
    assert np.allclose(gain_reference(d, U).reshape(d2.shape),
                       (d2 @ U.T) @ U, rtol=0, atol=1e-12)


def test_marginal_noise_takes_a_modulated_basis(grid):
    basis, _ = _gain(grid)
    W = np.full(int(np.prod(SHAPE)), 2.0)
    m = MarginalNoise(W, basis, np.full(basis.n_params, 1e-4))
    y = np.random.default_rng(4).normal(size=W.size)
    assert np.all(np.isfinite(m * y))


def test_all_still_means_the_three_additive_systematics():
    assert _systematic_names('all') == list(ALL_SYSTEMATICS)
    assert 'atmosphere' not in ALL_SYSTEMATICS
    assert 'gain' not in ALL_SYSTEMATICS


@pytest.mark.parametrize('name', ['atmosphere', 'gain'])
def test_mock_systematic_is_exact_in_its_basis(name):
    m = make_mock(SHAPE, seed=7, systematic=name)
    rec = m.sys_basis.cube(m.g_true)
    assert np.abs(rec - m.systematic).max() < 1e-9 * np.abs(m.systematic).max()


def test_adding_new_systematics_leaves_the_old_draws_alone():
    a = make_mock(SHAPE, seed=7, systematic='onef,leakage')
    b = make_mock(SHAPE, seed=7, systematic='onef,leakage,atmosphere,gain')
    ga, gb = a.sys_basis.split(a.g_true), b.sys_basis.split(b.g_true)
    for n in ('onef', 'leakage'):
        assert np.array_equal(ga[n], gb[n])


def test_mock_gain_multiplies_the_beamed_sky():
    m = make_mock(SHAPE, seed=7, systematic='gain')
    assert isinstance(m.sys_basis, ModulatedBasis)
    assert np.allclose(m.sys_basis.ref, m.sky.ravel())


def test_composite_with_new_blocks(grid):
    atm = atmosphere_basis(grid.freqs, SHAPE)
    gain, _ = _gain(grid)
    c = CompositeBasis([atm, gain], ['atmosphere', 'gain'])
    G = c.gram()
    T = np.array([c.apply(e) for e in np.eye(c.n_params)])
    assert np.allclose(G, T @ T.T, rtol=1e-10, atol=1e-12 * np.abs(G).max())


def test_kl_modes_do_not_depend_on_the_rotation_eigh_returns():
    """A circulant covariance has exactly degenerate cos/sin pairs; the basis
    must be fixed by their span, or a mock rebuilt in another process does
    not reproduce its own systematic."""
    from imgibbs.systematics import _canonical_eigenvectors, onef_covariance
    w, V = np.linalg.eigh(onef_covariance(SHAPE[2]))
    o = np.argsort(w)[::-1]
    w, V = w[o], V[:, o]
    th = 0.7
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    V2 = V.copy()
    V2[:, :2] = V[:, :2] @ rot
    V2[:, 2] *= -1
    a, _ = _canonical_eigenvectors(w, V)
    b, _ = _canonical_eigenvectors(w, V2)
    assert np.abs(a[:, :4] - b[:, :4]).max() < 1e-12
    assert np.allclose(a.T @ a, np.eye(len(w)), atol=1e-10)
