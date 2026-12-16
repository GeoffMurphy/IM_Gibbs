"""Tests for the multi-dish joint fit (imgibbs.multidish).

The one that matters most: with identical dishes and no systematics, the
joint system is exactly the system for the noise-weighted mean map --
:func:`test_identical_dishes_equal_the_averaged_map`. Everything the joint
fit gains comes from dish-to-dish differences, so this pins that the sum
over dishes is assembled correctly.

Run with:  pytest -q tests/test_multidish.py
"""

import numpy as np
import pytest

from imgibbs import construct_A, construct_b, kbins_from_crop
from imgibbs.multidish import (
    DishStack, _Layout, average_dishes, coupling_rows, load_multidish_mock,
    make_multidish_mock, model_systematics, multidish_A, multidish_b,
    run_multidish_chain,
)
from imgibbs.linear_system import rfft_adjoint_weight
from imgibbs.mock import expected_hi_power
from imgibbs.sampler import legendre_basis, signal_prior

SHAPE = (24, 18, 40)
N_MODES = 4


def _S(lay, rng):
    return rng.uniform(1e-7, 1e-5, size=int(np.prod(lay.shape)))


@pytest.fixture(scope='module')
def plain():
    return make_multidish_mock(3, SHAPE, seed=2)


@pytest.fixture(scope='module')
def withsys():
    return make_multidish_mock(3, SHAPE, seed=3, systematic='onef,leakage')


def test_backward_is_the_adjoint_of_forward(plain):
    st = DishStack(plain.dishes())
    rng = np.random.default_rng(0)
    x = rng.normal(size=int(np.prod(SHAPE)))
    y = rng.normal(size=(st.n, x.size))
    assert np.sum(st.forward(x) * y) == pytest.approx(
        np.dot(x, st.backward(y)), rel=1e-10)


def test_identical_dishes_equal_the_averaged_map():
    m = make_multidish_mock(3, SHAPE, seed=4, identical=True)
    dishes = m.dishes()
    st = DishStack(dishes)
    lay = _Layout(SHAPE, N_MODES)
    evecs = legendre_basis(SHAPE[2], N_MODES)
    rng = np.random.default_rng(1)
    S = _S(lay, rng)
    F = rng.uniform(0.1, 10, N_MODES)
    x = rng.normal(size=lay.total)

    dbar, w, N = average_dishes(dishes)
    beam = dishes[0].beam
    ref = construct_A(x, S, w / N, F, w, evecs, lay.rfft_len, lay.rfft_shape,
                      lay.f_len, lay.f_shape, SHAPE, beam=beam)
    got = multidish_A(x, st, S, F, evecs, lay)
    assert np.allclose(got, ref, rtol=1e-9, atol=1e-12 * np.abs(ref).max())

    # RHS with the noise draws zeroed: N'^-1 d summed over dishes.
    z = np.array([op * d.cube.ravel() for op, d in zip(st.noise, dishes)])
    zero_s = np.zeros(lay.rfft_shape, complex)
    got_b = multidish_b(st, S, F, evecs, lay, np.zeros(lay.rfft_len),
                        np.zeros(lay.f_shape), z)
    ref_b = construct_b(S, 1 / N, F, w, zero_s, np.zeros(lay.f_shape), evecs,
                        dbar, np.zeros(lay.rfft_len), np.zeros(lay.f_shape),
                        np.zeros(w.size), SHAPE, beam=beam)
    assert np.allclose(got_b, ref_b, rtol=1e-9,
                       atol=1e-12 * np.abs(ref_b).max())


def test_coupling_rows_give_the_marginal_operator(withsys):
    """A x = A0 x - C^T P^-1 (w C) x, with A0 the system without g."""
    evecs = legendre_basis(SHAPE[2], N_MODES)
    G = [np.full(b.n_params, 1e-4) for b in withsys.sys_bases]
    marg = DishStack(withsys.dishes(sys_bases=withsys.sys_bases, G=G))
    bare = DishStack(withsys.dishes())
    lay = _Layout(SHAPE, N_MODES)
    rng = np.random.default_rng(2)
    S = _S(lay, rng)
    F = rng.uniform(0.1, 10, N_MODES)
    x = rng.normal(size=lay.total)
    C, P = coupling_rows(marg, evecs, lay)
    wa = rfft_adjoint_weight(lay.rfft_shape, lay.f_len)
    A = multidish_A(x, marg, S, F, evecs, lay)
    A0 = multidish_A(x, bare, S, F, evecs, lay)
    rhs = A0 - C.T @ np.linalg.solve(P, (C * wa) @ x)
    assert np.allclose(A, rhs, rtol=1e-8, atol=1e-10 * np.abs(A).max())


def test_mock_round_trip(tmp_path):
    m = make_multidish_mock(2, SHAPE, seed=5,
                            systematic='groundspill,onef,atmosphere,gain')
    m.save(tmp_path / 'mm.npz')
    l = load_multidish_mock(tmp_path / 'mm.npz')
    for i in range(2):
        assert np.allclose(l.cubes[i], m.cubes[i])
        assert np.allclose(l.beams[i].transfer, m.beams[i].transfer)
        # Ground spill carries a smooth part outside its basis; compare the
        # basis reconstruction between the two, not against the cube.
        assert np.allclose(l.sys_bases[i].apply(l.g_true[i]),
                           m.sys_bases[i].apply(m.g_true[i]), atol=1e-14)


def test_dishes_differ():
    m = make_multidish_mock(3, SHAPE, seed=6, systematic='groundspill,onef')
    assert not np.allclose(m.systematics[0], m.systematics[1])
    assert not np.allclose(m.beams[0].transfer, m.beams[1].transfer)
    assert len({float(v) for v in m.noise_var}) == 3


def test_identical_mock_is_identical():
    m = make_multidish_mock(3, SHAPE, seed=6, systematic='groundspill,onef',
                            identical=True)
    assert np.allclose(m.systematics[0], m.systematics[2])
    assert np.allclose(m.masks[0], m.masks[1])
    assert np.allclose(m.beams[0].transfer, m.beams[2].transfer)


def test_combined_noise_matches_one_dish():
    from imgibbs.mock import DEL_NU, DEL_T, T_SYS, noise_rms
    m = make_multidish_mock(8, SHAPE, seed=7, identical=True)
    comb = 1 / np.sqrt((1 / m.noise_var).sum())
    assert comb == pytest.approx(noise_rms(T_SYS, DEL_NU, DEL_T), rel=1e-12)


def test_short_chain_runs(withsys):
    from imgibbs import mock_grid
    grid = mock_grid(SHAPE)
    evecs = legendre_basis(SHAPE[2], N_MODES)
    names = withsys.config['systematic']
    bases, G = zip(*[model_systematics(names, grid, c, evecs)
                     for c in withsys.cubes])
    dishes = withsys.dishes(sys_bases=list(bases), G=list(G))
    dbar, _, _ = average_dishes(dishes)
    sig_k, idxs, meta = kbins_from_crop(dbar, grid.box_dims, max_bins=4)
    pk0, _ = expected_hi_power(grid, sig_k, idxs, n_real=2)
    S = signal_prior(pk0, idxs, meta['dc_index'])
    ch = run_multidish_chain(dishes, evecs, S, sig_k, idxs,
                             meta['dc_index'], 3, seed=0, progress=False,
                             fg_dense_modes=2, beam_threshold=1e-4,
                             log=lambda *a: None)
    assert ch.pk.shape == (3, len(sig_k))
    assert np.all(np.isfinite(ch.pk))
    assert len(ch.g) == 3 and len(ch.g[0]) == 3
    assert ch.g[0][0].size == bases[0].n_params



def test_summed_foreground_block_is_the_joint_low_mode_block(plain):
    """With one channel per beam group the summed block is exact.

    Its ``K`` applied to low-order foreground amplitudes must equal the
    foreground part of the joint ``A`` (no systematics) minus ``F^-1``.
    """
    from imgibbs.multidish import summed_foreground_block
    evecs = legendre_basis(SHAPE[2], N_MODES)
    dishes = plain.dishes()
    stack = DishStack(dishes)
    lay = _Layout(SHAPE, N_MODES)
    md = 2
    blk = summed_foreground_block(dishes, evecs, n_dense=md,
                                  n_groups=SHAPE[2], blas_threads=1)
    rng = np.random.default_rng(0)
    f = np.zeros(lay.f_shape)
    f[..., :md] = rng.normal(size=lay.f_shape[:2] + (md,))
    F = np.full(N_MODES, 1e300)                  # F^-1 ~ 0
    x = lay.pack(np.zeros(lay.rfft_shape, complex), f)
    _, Af = lay.unpack(multidish_A(x, stack, np.ones(int(np.prod(SHAPE))),
                                   F, evecs, lay))
    Kf = (blk.K @ f[..., :md].reshape(-1)).reshape(f[..., :md].shape)
    assert np.allclose(Kf, Af[..., :md], rtol=1e-8,
                       atol=1e-10 * np.abs(Af[..., :md]).max())


def _shared_stack(withsys, rng):
    """withsys's dishes with their own systematics and a shared atmosphere."""
    from imgibbs import atmosphere_basis, mock_grid
    grid = mock_grid(SHAPE)
    G = [rng.uniform(1e-5, 1e-3, b.n_params) for b in withsys.sys_bases]
    dishes = withsys.dishes(sys_bases=withsys.sys_bases, G=G)
    vb = atmosphere_basis(grid.freqs, SHAPE)
    H = rng.uniform(0.1, 10, vb.n_params)
    return dishes, DishStack(dishes, shared=(vb, H)), vb, H


def _dense_inverse_noise(dishes, stack, vb, P):
    """``W - W T P^-1 T^T W`` over the stacked voxels, all amplitudes."""
    nv = int(np.prod(SHAPE))
    n = len(dishes)
    cols_g = []
    for i, d in enumerate(dishes):
        for e in np.eye(d.sys_basis.n_params):
            c = np.zeros(n * nv)
            c[i * nv:(i + 1) * nv] = np.ravel(d.sys_basis.apply(e))
            cols_g.append(c)
    cols_h = [np.tile(np.ravel(vb.apply(e)), n) for e in np.eye(vb.n_params)]
    T = np.array(cols_g + cols_h).T
    W = np.concatenate([np.asarray(d.w, float).ravel() / d.N for d in dishes])
    WT = W[:, None] * T
    return W, WT


def test_shared_block_is_one_woodbury_update(withsys):
    """Two-step inverse noise == one update over (g, h), with P from
    coupling_rows; and A x = A0 x - C^T P^-1 (w C) x still holds."""
    rng = np.random.default_rng(11)
    dishes, stack, vb, H = _shared_stack(withsys, rng)
    lay = _Layout(SHAPE, N_MODES)
    evecs = legendre_basis(SHAPE[2], N_MODES)
    C, P = coupling_rows(stack, evecs, lay)
    W, WT = _dense_inverse_noise(dishes, stack, vb, P)
    y = rng.normal(size=(len(dishes), int(np.prod(SHAPE))))
    dense = W * y.ravel() - WT @ np.linalg.solve(P, WT.T @ y.ravel())
    got = stack.weight(y).ravel()
    assert np.allclose(got, dense, rtol=1e-8, atol=1e-10 * np.abs(dense).max())

    bare = DishStack(withsys.dishes())
    S = _S(lay, rng)
    F = rng.uniform(0.1, 10, N_MODES)
    x = rng.normal(size=lay.total)
    wa = rfft_adjoint_weight(lay.rfft_shape, lay.f_len)
    A = multidish_A(x, stack, S, F, evecs, lay)
    A0 = multidish_A(x, bare, S, F, evecs, lay)
    rhs = A0 - C.T @ np.linalg.solve(P, (C * wa) @ x)
    assert np.allclose(A, rhs, rtol=1e-8, atol=1e-10 * np.abs(A).max())


def test_shared_block_draws_and_data(withsys, monkeypatch):
    """With the normal draws zeroed: weighted data is ``N''^-1 d`` and the
    (h, g) draw is the joint posterior mean."""
    rng = np.random.default_rng(12)
    dishes, stack, vb, H = _shared_stack(withsys, rng)
    lay = _Layout(SHAPE, N_MODES)
    evecs = legendre_basis(SHAPE[2], N_MODES)
    _, P = coupling_rows(stack, evecs, lay)
    W, WT = _dense_inverse_noise(dishes, stack, vb, P)
    n, nv = len(dishes), int(np.prod(SHAPE))
    d = np.array([dd.cube.ravel() for dd in dishes])
    z = stack.weighted_data(np.zeros((n, nv)),
                            [np.zeros(dd.sys_basis.n_params) for dd in dishes],
                            np.zeros(vb.n_params))
    assert np.allclose(z, stack.weight(d), rtol=1e-8,
                       atol=1e-10 * np.abs(z).max())

    monkeypatch.setattr(np.random, 'normal',
                        lambda size=None, **k: np.zeros(size))
    r = rng.normal(size=(n, nv)) * 1e-3
    h, gs = stack.draw_systematics(r)
    joint = np.linalg.solve(P, WT.T @ r.ravel())
    assert np.allclose(np.concatenate(gs + [h]), joint, rtol=1e-6,
                       atol=1e-9 * np.abs(joint).max())


def test_spill_split_spans_the_injected_ground_spill():
    """Each dish's ground spill lies in gs_ripple + gs_smooth, and the
    dishes' smooth spills differ by about ``spill_scatter``."""
    from imgibbs import mock_grid
    grid = mock_grid(SHAPE)
    evecs = legendre_basis(SHAPE[2], N_MODES)
    m = make_multidish_mock(3, SHAPE, seed=8, systematic='groundspill',
                            spill_scatter=0.03)
    basis, _ = model_systematics(['gs_ripple', 'gs_smooth'], grid,
                                 m.cubes[0], evecs)
    T = np.array([np.ravel(basis.apply(e))
                  for e in np.eye(basis.n_params)]).T
    smooth = []
    for sys_i in m.systematics:
        coef, *_ = np.linalg.lstsq(T, sys_i.ravel(), rcond=None)
        resid = sys_i.ravel() - T @ coef
        assert np.abs(resid).max() < 1e-10 * np.abs(sys_i).max()
        smooth.append(sys_i)
    diff = np.std(smooth[0] - smooth[1])
    assert 0.01 < diff < 0.2
