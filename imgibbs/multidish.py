"""Joint fit of several dishes: one sky, a beam and systematics per dish.

Each dish ``i`` sees the same H I and foreground through its own beam, with
its own systematics, noise and flags::

    d_i = w_i * (B_i (Us s + Uf f) + Ug_i g_i) + n_i,    n_i ~ N(0, N_i)

``s`` and ``f`` are shared; ``g_i`` is integrated out of each dish's noise
(:class:`imgibbs.MarginalNoise`), so the linear solve is over ``(s, f)``
alone and **does not grow with the number of dishes**. Its normal operator
is a sum over dishes::

    A = [S^-1, F^-1] + [Us Uf]^T (sum_i B_i N'_i^-1 B_i) [Us Uf]

and each ``g_i`` is drawn afterwards from ``g_i | s, f, d_i``.

**What a joint fit can gain.** With every dish identical -- same beam, same
flags, no systematics of its own -- the sum above is exactly the operator
for the noise-weighted mean map with ``N / n_dish``: the joint fit and a fit
of the averaged map are the same posterior (:func:`average_dishes`; tested).
Everything a joint fit buys therefore comes from the *differences* between
dishes, and a systematic common to all of them is as degenerate with the
sky as it is for one dish.

The dish axis is carried as the leading axis of stacked arrays, so the
beams are applied in one batched, threaded FFT (:mod:`imgibbs._fft`)
rather than a loop: 16 dishes, 25 ms against 122 ms.
"""

from __future__ import annotations

import gc
import json
import os
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse.linalg import LinearOperator, lgmres
from tqdm.auto import tqdm

from . import _fft
from .beam import Beam, beam_fwhm, gaussian_beam_fwhm
from .covariance import (
    foreground_covariance_sampler as FCS,
    signal_covariance_sampler as SCS,
)
from .grid import PIX_DEG
from .kbins import bin_it
from .linear_system import (
    MarginalNoise, MaskedForegroundBlock, Uf, Us, rfft_adjoint_weight,
)
from .mock import (
    BEAM_FWHM, DEL_NU, DEL_T, MOCK_SHAPE, SYSTEMATICS, T_SYS,
    _systematic_names, component_seeds, drift_footprint, foreground_cube,
    hi_cube, mock_grid, noise_rms, systematic_cube,
)
from .sampler import INNER_M, OUTER_K, signal_prior
from .systematics import (
    CompositeBasis, SystematicBasis, atmosphere_basis, groundspill_cube,
    spectral_templates, gain_basis, gain_reference,
    groundspill_basis, leakage_basis, onef_basis,
)


# ---------------------------------------------------------------------------
# The data
# ---------------------------------------------------------------------------

@dataclass
class Dish:
    """One dish's data and its model.

    Attributes
    ----------
    cube : array (Nx, Ny, Nz)
        K; flagged voxels exactly zero.
    w : array, flat
        Weights, 0/1.
    N : float
        White noise variance per voxel, K^2.
    beam : Beam
        The MODEL beam for this dish.
    sys_basis, G :
        Systematic block and its prior variances (flat), or ``None``.
    """
    cube: np.ndarray
    w: np.ndarray
    N: float
    beam: Beam
    sys_basis: object = None
    G: np.ndarray = None


class DishStack:
    """The dishes' forward model, stacked on a leading axis.

    ``forward`` takes one unbeamed sky cube to every dish's beamed view;
    ``weight`` applies each dish's (marginal) inverse noise; ``backward`` is
    the adjoint of ``forward``, summing over dishes. ``normal`` is the three
    in turn: ``sum_i B_i N'_i^-1 B_i``.

    ``shared=(basis, H)`` adds a systematic block common to every dish:
    one set of amplitudes ``h`` (prior variance ``H``) with the same
    templates ``V`` in every dish, masked by each dish's weights. It is
    integrated out too, by a second Woodbury step across dishes on top of
    each dish's own ``N'_i``::

        N''^-1 = N'^-1 - Z^T Q^-1 Z,   Z_i = V^T N'_i^-1,
        Q = H^-1 + sum_i V^T N'_i^-1 V

    so the inverse noise no longer separates by dish, but stays a rank
    ``n_h`` update of one that does.
    """

    def __init__(self, dishes, shared=None):
        self.dishes = list(dishes)
        if not self.dishes:
            raise ValueError('no dishes')
        self.shape = tuple(self.dishes[0].cube.shape)
        for d in self.dishes:
            if tuple(d.cube.shape) != self.shape or d.beam.shape != self.shape:
                raise ValueError('every dish must be on the same grid')
        self.n = len(self.dishes)
        self.transfer = np.stack([d.beam.transfer for d in self.dishes])
        self.noise = []
        for d in self.dishes:
            Wi = np.asarray(d.w, dtype=float).ravel() / d.N
            self.noise.append(Wi if d.sys_basis is None
                              else MarginalNoise(Wi, d.sys_basis, d.G))
        self.shared = None
        if shared is not None and shared[0] is not None:
            basis, H = shared
            H = np.asarray(H, float).ravel()
            eye = np.eye(basis.n_params)
            V = np.array([np.ravel(basis.apply(e)) for e in eye])
            # Z[i] rows: N'_i^-1 V e_k; Q = H^-1 + sum_i V^T N'_i^-1 V.
            Z = np.array([[op * v for v in V] for op in self.noise])
            Q = np.diag(1 / H) + np.einsum('kv,ilv->kl', V, Z)
            Q = 0.5 * (Q + Q.T)
            self.shared = dict(basis=basis, H=H, V=V, Z=Z, Q=Q,
                               chol=np.linalg.cholesky(Q))

    def forward(self, sky):
        """Unbeamed cube -> ``(n, Nvox)`` beamed, one row per dish."""
        nx, ny, nz = self.shape
        ck = _fft.rfftn(np.reshape(sky, self.shape), axes=(0, 1))
        out = _fft.irfftn(ck[None] * self.transfer, s=(nx, ny), axes=(1, 2))
        return out.reshape(self.n, -1)

    def backward(self, r):
        """``(n, Nvox)`` -> ``sum_i B_i r_i``, one cube (flat)."""
        nx, ny, nz = self.shape
        rk = _fft.rfftn(np.reshape(r, (self.n,) + self.shape), axes=(1, 2))
        acc = np.einsum('dxyz,dxyz->xyz', rk, self.transfer)
        return _fft.irfftn(acc, s=(nx, ny), axes=(0, 1)).ravel()

    def weight(self, y):
        out = np.array([op * yi for op, yi in zip(self.noise, y)])
        if self.shared is not None:
            sh = self.shared
            a = np.einsum('ikv,iv->k', sh['Z'], y)
            out -= np.einsum('ikv,k->iv', sh['Z'], np.linalg.solve(sh['Q'], a))
        return out

    def normal(self, sky):
        return self.backward(self.weight(self.forward(sky)))

    def weighted_data(self, wd, wg, wh=None):
        """Each dish's ``N''^-1 d`` plus a draw of covariance ``N''^-1``.

        ``wh`` (standard normal, one per shared amplitude) is needed when
        there is a shared block: with ``z`` the per-dish result, the shared
        step returns ``z - Z^T Q^-1 (V^T z - H^-1/2 wh)``, whose mean is
        ``N''^-1 d`` and covariance ``N'^-1 - Z^T Q^-1 Z = N''^-1``, as in
        :meth:`imgibbs.MarginalNoise.weighted_data`.
        """
        out = []
        for d, op, wdi, wgi in zip(self.dishes, self.noise, wd, wg):
            if isinstance(op, MarginalNoise):
                out.append(op.weighted_data(d.cube, wdi, wgi))
            else:
                out.append(op * d.cube.ravel() + np.sqrt(op) * wdi)
        out = np.array(out)
        if self.shared is not None:
            sh = self.shared
            v = (np.einsum('kv,iv->k', sh['V'], out)
                 - np.asarray(wh).ravel() / np.sqrt(sh['H']))
            out -= np.einsum('ikv,k->iv', sh['Z'], np.linalg.solve(sh['Q'], v))
        return out

    def draw_systematics(self, resid):
        """``h`` and every ``g_i`` given ``s, f, d``, exactly.

        ``resid`` is ``(n, Nvox)``: each dish's data minus its beamed sky
        model. ``h`` is drawn from its marginal (``g_i`` integrated out),
        ``N(Q^-1 sum_i Z_i r_i, Q^-1)``, then each ``g_i`` from its
        conditional given ``h``. Returns ``(h, [g_i])``; ``h`` is ``None``
        without a shared block.
        """
        h = None
        resid = np.array(resid, dtype=float)
        if self.shared is not None:
            sh = self.shared
            mean = np.linalg.solve(sh['Q'], np.einsum('ikv,iv->k', sh['Z'],
                                                      resid))
            h = mean + np.linalg.solve(sh['chol'].T, np.random.normal(
                size=len(sh['H'])))
            resid = resid - (h @ sh['V'])[None]
        gs = []
        for op, r in zip(self.noise, resid):
            if isinstance(op, MarginalNoise):
                gs.append(op.draw(r, np.random.normal(size=op.basis.n_params)
                                  ).ravel())
            else:
                gs.append(np.zeros(0))
        return h, gs

    def effective(self):
        """One-dish stand-ins for the preconditioner.

        ``N_inv = sum_i 1/N_i``; weights ``w = sum_i (w_i/N_i) / N_inv``
        (fractional); beam transfer ``sqrt(sum_i B_i^2 / N_i / N_inv)``.
        Exact when the dishes are identical.
        """
        inv = np.array([1.0 / d.N for d in self.dishes])
        N_inv = float(inv.sum())
        w = sum(np.asarray(d.w, float).ravel() * i
                for d, i in zip(self.dishes, inv)) / N_inv
        b2 = np.einsum('d,dxyz->xyz', inv, self.transfer ** 2) / N_inv
        return N_inv, w, Beam(np.sqrt(b2), self.shape)


def average_dishes(dishes):
    """The noise-weighted mean map and what a one-dish fit of it needs.

    Returns ``(cube, w, N)``: ``cube = sum w_i d_i / N_i / sum w_i / N_i``
    (zero where no dish has data), fractional weights ``w`` and scalar ``N``
    such that ``w / N = sum_i w_i / N_i`` voxel by voxel. With identical
    dishes and no systematics, :func:`imgibbs.run_chain` on this is the same
    posterior as :func:`run_multidish_chain` on the dishes.
    """
    inv = np.array([1.0 / d.N for d in dishes])
    N = 1.0 / inv.sum()
    wsum = sum(np.asarray(d.w, float).ravel() * i for d, i in zip(dishes, inv))
    num = sum(np.asarray(d.w, float).ravel() * d.cube.ravel() * i
              for d, i in zip(dishes, inv))
    cube = np.where(wsum > 0, num / np.where(wsum > 0, wsum, 1), 0.0)
    shape = dishes[0].cube.shape
    return cube.reshape(shape), wsum * N, N


def mean_beam(beams, weights=None):
    """The (weighted) mean transfer of several beams -- an array average."""
    t = np.stack([b.transfer for b in beams])
    wts = np.ones(len(beams)) if weights is None else np.asarray(weights)
    return Beam(np.einsum('d,dxyz->xyz', wts, t) / wts.sum(), beams[0].shape)


# ---------------------------------------------------------------------------
# The linear system
# ---------------------------------------------------------------------------

class _Layout:
    def __init__(self, shape, n_modes):
        self.shape = tuple(shape)
        self.rfft_shape = (shape[0], shape[1], shape[2] // 2 + 1)
        self.rfft_len = int(np.prod(self.rfft_shape))
        self.f_shape = (shape[0], shape[1], n_modes)
        self.f_len = int(np.prod(self.f_shape))
        self.total = 2 * self.rfft_len + self.f_len

    def unpack(self, x):
        r = self.rfft_len
        s = (x[:r].reshape(self.rfft_shape)
             + 1j * x[r:2 * r].reshape(self.rfft_shape))
        f = x[2 * r:].reshape(self.f_shape).real
        return s, f

    def pack(self, s, f):
        return np.concatenate([s.real.ravel(), s.imag.ravel(), f.ravel()])

    def S_rfft(self, S):
        return S.reshape(self.shape)[:, :, :self.shape[2] // 2 + 1].ravel()


def multidish_A(x, stack, S, F, evecs, lay):
    """``A x`` for the joint system (``g`` marginalised)."""
    s, f = lay.unpack(x)
    sky = Us(s, False).ravel() + Uf(evecs, f, False)
    t = stack.normal(sky).reshape(lay.shape)
    Ax0 = (lay.S_rfft(S) ** -1 * s.ravel()).reshape(lay.rfft_shape) + Us(t, True)
    Ax1 = (1 / F) * f + Uf(evecs, t, True)
    return lay.pack(Ax0, Ax1)


def multidish_b(stack, S, F, evecs, lay, ws, wf, z):
    """RHS: ``z`` is :meth:`DishStack.weighted_data`; zero prior means."""
    rB = stack.backward(z).reshape(lay.shape)
    b0 = Us(rB, True) + (lay.S_rfft(S) ** -0.5 * ws).reshape(lay.rfft_shape)
    b1 = Uf(evecs, rB, True) + (1 / np.sqrt(F)) * wf
    return lay.pack(b0, b1)


class BatchedPreconditioner:
    """Block-diagonal preconditioner applied to many vectors at once.

    The same approximation as :func:`imgibbs.construct_preconditioner` with a
    beam (signal block diagonal in ``k``; foreground block exact per
    ``k_perp`` above ``fg_block.n_dense`` and exact-mask below), built for
    the effective one-dish system of :meth:`DishStack.effective`. Rows of a
    2D input are preconditioned independently -- the Woodbury correction
    needs it for every systematic amplitude of every dish each sample,
    which one vector at a time costs ~0.05 s each.
    """

    def __init__(self, S, F, N_inv, beam, evecs, lay, fg_block=None):
        self.lay = lay
        n_modes = evecs.shape[0]
        self.M00 = 1.0 / (1.0 / lay.S_rfft(S)
                          + N_inv * beam.signal_diagonal(lay.rfft_shape))
        self.fg_block = fg_block
        self.lo = 0 if fg_block is None else fg_block.n_dense
        hi = np.arange(self.lo, n_modes)
        self.n_hi = len(hi)
        if self.n_hi:
            e_hi = evecs[hi]
            b2 = beam.full_transfer() ** 2
            M11 = (np.diag(1.0 / F[hi])
                   + N_inv * np.einsum('mz,xyz,nz->xymn', e_hi, b2, e_hi))
            self.M11_inv = np.linalg.inv(M11)

    def __call__(self, X):
        lay = self.lay
        single = np.ndim(X) == 1
        X = np.atleast_2d(X)
        m, r = X.shape[0], lay.rfft_len
        out = np.empty_like(X)
        out[:, :r] = X[:, :r] * self.M00
        out[:, r:2 * r] = X[:, r:2 * r] * self.M00
        f = X[:, 2 * r:].reshape((m,) + lay.f_shape)
        fo = np.empty_like(f)
        lo = self.lo
        if lo:
            flo = f[..., :lo].reshape(m, -1)
            fo[..., :lo] = (self.fg_block._inv @ flo.T).T.reshape(
                f[..., :lo].shape)
        if self.n_hi:
            fk = _fft.fft2(f[..., lo:], axes=(1, 2), norm='ortho')
            yk = np.einsum('xymn,dxyn->dxym', self.M11_inv, fk)
            fo[..., lo:] = _fft.ifft2(yk, axes=(1, 2), norm='ortho').real
        out[:, 2 * r:] = fo.reshape(m, -1)
        return out[0] if single else out


def summed_foreground_block(dishes, evecs, n_dense=3, n_groups=5,
                            blas_threads=None):
    """The exact-mask foreground block of the joint system.

    The low-order foreground block of ``A`` is a sum over dishes,
    ``F^-1 + sum_i N_i^-1 Uf^T B_i W_i B_i Uf``, and
    :class:`imgibbs.MaskedForegroundBlock` keeps its data part (``K``) apart
    from ``F``; so this builds one dish's block at a time and adds the
    ``K``s. Exact in each dish's mask, beam and noise, where an "effective
    dish" (noise-weighted mean beam and mask) is not: the smooth templates
    that the beamed foregrounds almost reproduce make the Woodbury
    correction of the preconditioner a small difference of large terms, and
    the effective dish's error in it stalled the solve (docs/STATUS.md,
    2026-12-15).

    Cost per dish ~ that of one single-dish block (~70 s on the full grid
    with one BLAS thread); the products are large, so BLAS is given
    ``blas_threads`` (default: every core the FFTs may use) while building,
    whatever the process-wide setting.
    """
    from threadpoolctl import threadpool_limits
    n = blas_threads or max(1, _fft.WORKERS)
    block = None
    with threadpool_limits(limits=n, user_api='blas'):
        for d in dishes:
            b = MaskedForegroundBlock(d.beam, d.w, evecs, 1.0 / d.N,
                                      n_dense=n_dense, n_groups=n_groups)
            if block is None:
                block = b
            else:
                block.K += b.K
            del b
            gc.collect()
    # N_inv only scales K at construction; record the sum for reference.
    block.N_inv = float(sum(1.0 / d.N for d in dishes))
    return block


def coupling_rows(stack, evecs, lay):
    """Rows ``[Us Uf]^T B_i W_i Ug_i e_k`` for every dish's amplitudes.

    The Woodbury correction for the marginalised ``g`` needs them; they do
    not depend on ``S`` or ``F``, so they are formed once. Returns
    ``(C, P)``: ``C`` stacked over dishes and ``P`` block diagonal.
    With a shared block its rows ``sum_i [Us Uf]^T B_i W_i V e_k`` follow,
    and ``P`` is the joint precision of all the amplitudes, ``(g, h)``:
    the dishes' blocks, ``H^-1 + sum_i V^T W_i V`` and the cross terms
    ``U_i^T W_i V``. The two-step inverse noise of :class:`DishStack` is the
    same operator written as one Woodbury update.
    """
    rows, blocks, cross = [], [], []
    nx, ny, nz = lay.shape
    sh = stack.shared

    def beamed_rows(i, WX):
        rk = _fft.rfftn(WX.reshape((-1,) + lay.shape), axes=(1, 2))
        bt = _fft.irfftn(rk * stack.transfer[i][None], s=(nx, ny),
                         axes=(1, 2))
        return [lay.pack(Us(c, True), Uf(evecs, c, True)) for c in bt]

    for i, op in enumerate(stack.noise):
        if not isinstance(op, MarginalNoise):
            continue
        rows += beamed_rows(i, op.WU)
        blocks.append(op.P)
        if sh is not None:
            cross.append(op.WU @ sh['V'].T)           # U_i^T W_i V
    if sh is not None:
        # Shared amplitudes: rows summed over dishes, P_hh with plain W.
        hrows = 0
        Phh = np.diag(1 / sh['H'])
        for i, d in enumerate(stack.dishes):
            Wi = np.asarray(d.w, float).ravel() / d.N
            WV = Wi[None] * sh['V']
            hrows = hrows + np.array(beamed_rows(i, WV))
            Phh = Phh + WV @ sh['V'].T
        rows += list(hrows)
    if not rows:
        return None, None
    n = sum(len(b) for b in blocks)
    nh = 0 if sh is None else len(sh['H'])
    P = np.zeros((n + nh, n + nh))
    o = 0
    for k, b in enumerate(blocks):
        P[o:o + len(b), o:o + len(b)] = b
        if sh is not None:
            P[o:o + len(b), n:] = cross[k]
            P[n:, o:o + len(b)] = cross[k].T
        o += len(b)
    if sh is not None:
        P[n:, n:] = 0.5 * (Phh + Phh.T)
    return np.array(rows), P


def woodbury(M1, C, P, adjoint_weight):
    """``M1`` corrected for ``A = A0 - C P^-1 (w C)^T``.

    As :meth:`imgibbs.MarginalNoise.preconditioner`, with the rows and the
    block-diagonal ``P`` of every dish stacked, and ``M1`` batched.
    """
    if C is None:
        return M1
    CR = C * adjoint_weight
    Y = M1(C)
    K = P - CR @ Y.T

    def apply(r):
        u = M1(r)
        return u + Y.T @ np.linalg.solve(K, CR @ u)
    return apply


# ---------------------------------------------------------------------------
# The model's systematic blocks, per dish
# ---------------------------------------------------------------------------

#: Prior standard deviations, as ``run_gibbs.py``'s defaults: K, except the
#: gain (fractional) and the smooth spill (K, wide).
PRIORS = dict(groundspill=1e-2, gs_smooth=10.0, onef=1e-2, leakage=1e-2,
              atmosphere=10.0, gain=1e-2)

#: Blocks :func:`model_systematics` knows: the mock's systematics, and ground
#: spill split into its ripple (``gs_ripple``, prior ``groundspill``) and its
#: smooth part (``gs_smooth``) so the two can be per dish and shared.
MODEL_BLOCKS = ('groundspill', 'gs_ripple', 'gs_smooth', 'onef', 'leakage',
                'atmosphere', 'gain')


def model_systematics(names, grid, cube, evecs, priors=None):
    """One dish's systematic model under a beam, as ``run_gibbs.py`` builds it.

    The choices ``run_gibbs.py`` makes when a beam is modelled: ground spill
    with the unbeamed smooth template (``--gs-smooth auto``), 1/f not
    deflated (``--onef-deflate auto``), the gain block on this dish's own
    data as reference sky (``--gain-ref data``), undeflated
    (``--gain-deflate auto``). Returns ``(basis, G)`` or ``(None, None)``.

    No template is projected against ``B Uf`` (:func:`imgibbs.beam_project`):
    with one dish that is an exact reparametrisation, but ``f`` is shared
    here and each dish has its own beam and amplitudes, so moving dish
    ``i``'s ``B_i Uf``-fittable part into ``f`` changes the model -- it
    gives every dish foreground freedom of its own (docs/STATUS.md,
    2026-12-15).
    """
    if not names:
        return None, None
    pr = {**PRIORS, **(priors or {})}
    shape, freqs = grid.shape, grid.freqs
    parts, G = [], []
    for name in names:
        if name == 'gs_ripple':
            b = groundspill_basis(freqs, shape, include_smooth=False)
            g = np.full(b.n_params, pr['groundspill'] ** 2)
        elif name == 'gs_smooth':
            rb = groundspill_basis(freqs, shape, include_smooth=False)
            b = SystematicBasis(
                spatial=rb.spatial, shape=rb.shape,
                spectral=spectral_templates(freqs, n_harmonics=0,
                                            include_smooth=True))
            g = np.full(b.n_params, pr['gs_smooth'] ** 2)
        elif name == 'groundspill':
            b = groundspill_basis(freqs, shape, include_smooth=True)
            g = np.full(b.g_shape, pr['groundspill'] ** 2)
            g[:, 0] = pr['gs_smooth'] ** 2
        elif name == 'onef':
            b, _ = onef_basis(freqs, shape, fg_basis=None)
            g = np.full(b.n_params, pr['onef'] ** 2)
        elif name == 'leakage':
            b = leakage_basis(freqs, shape)
            g = np.full(b.n_params, pr['leakage'] ** 2)
        elif name == 'atmosphere':
            b = atmosphere_basis(freqs, shape)
            g = np.full(b.n_params, pr['atmosphere'] ** 2)
        elif name == 'gain':
            b, _ = gain_basis(freqs, shape, gain_reference(cube, evecs))
            g = np.full(b.n_params, pr['gain'] ** 2)
        else:
            raise ValueError(f'unknown systematic {name!r}')
        parts.append(b)
        G.append(np.ravel(g))
    basis = parts[0] if len(parts) == 1 else CompositeBasis(parts, names)
    return basis, np.concatenate(G)


# ---------------------------------------------------------------------------
# The chain
# ---------------------------------------------------------------------------

@dataclass
class MultiChain:
    pk: np.ndarray
    F: np.ndarray
    g: list
    matvecs: np.ndarray
    signal_mean: np.ndarray
    fg_mean: np.ndarray
    mean_from: int
    elapsed: float
    visible_modes: list = None
    fg_refreshes: list = field(default_factory=list)
    h: list = field(default_factory=list)


def run_multidish_chain(dishes, evecs, S, sig_k, idxs, dc_index, n_samples,
                        *, tol=1e-6, seed=None, collapse=True,
                        beam_threshold=1e-3, fg_dense_modes=3,
                        fg_beam_groups=5, fg_refresh=20, mean_from=0,
                        sample_dir=None, suffix='', save_x_every=0,
                        maxiter=1000, inner_m=INNER_M, outer_k=OUTER_K,
                        solve_log_every=0,
                        fg_block_mode='summed', shared=None, progress=True,
                        log=print):
    """Run one Gibbs chain on several dishes jointly.

    The multi-dish counterpart of :func:`imgibbs.run_chain`, with the
    choices that function makes under a beam fixed: every dish has a beam,
    ``g`` is integrated out of the solve (``gs_solve='marginal'``) and the
    foreground prior is centred on zero. ``S`` and ``F`` are drawn exactly
    as there. Traces are written per sample under the same names, with
    ``g_trace{i}`` holding one row per dish (``dish_g_slices`` in the run
    config says which entries belong to which dish when their bases differ).

    ``shared=(basis, H)`` adds a systematic block common to every dish (one
    set of amplitudes, marginalised in the solve and drawn after it; see
    :class:`DishStack`), traced as ``h_trace{i}``.

    ``fg_block_mode='summed'`` builds the exact-mask foreground block from
    every dish's own beam, mask and noise (:func:`summed_foreground_block`);
    ``'effective'`` builds it once for the noise-weighted "effective dish",
    which is cheaper but, with per-dish flags and beams, wrong enough that
    smooth wide-prior templates (ground spill, atmosphere) stall the solve.

    ``maxiter`` caps lgmres's outer iterations per solve; ``inner_m`` and
    ``outer_k`` set its Krylov space per restart
    (:data:`imgibbs.sampler.INNER_M`). With ``solve_log_every`` > 0 the true relative residual is logged every that
    many outer iterations (one extra matvec each), to diagnose a slow solve.
    """
    if seed is not None:
        np.random.seed(seed)
    stack = DishStack(dishes, shared=shared)
    shape = stack.shape
    n_modes = evecs.shape[0]
    lay = _Layout(shape, n_modes)
    occupied = np.unique(idxs)
    occupied = occupied[occupied > 0]
    if sample_dir is not None:
        os.makedirs(sample_dir, exist_ok=True)

    N_inv_eff, w_eff, beam_eff = stack.effective()

    kept = None
    if collapse:
        visible = beam_eff.observable_modes(beam_threshold)
        idxs_S = np.where(visible, idxs, 0)
        kept = [int(np.sum(idxs_S == b)) for b in occupied]
        total = [int(np.sum(idxs == b)) for b in occupied]
        if min(kept) < 3:
            raise ValueError(f'beam_threshold {beam_threshold:g} leaves bins '
                             f'with {kept} visible modes')
        log('S step       : drawn from beam-visible modes only, '
            + ', '.join(f'{k}/{t}' for k, t in zip(kept, total)))
    else:
        idxs_S = idxs

    # Start f at the projection of the weighted mean map; prior centred on 0.
    dbar, _, _ = average_dishes(dishes)
    f_proj = (dbar.reshape(-1, shape[2]) @ evecs.T).reshape(lay.f_shape)
    f_init = f_proj * np.random.normal(1.0, 0.05, f_proj.shape)
    F = np.diag(FCS(f_init.reshape(-1, n_modes)))
    x = lay.pack(np.zeros(lay.rfft_shape, complex), f_proj)
    n_g = [0 if d.sys_basis is None else d.sys_basis.n_params for d in dishes]
    log(f'dishes       : {stack.n}, systematic amplitudes per dish '
        f'{sorted(set(n_g))}, {sum(n_g)} in all (marginalised)')
    if stack.shared is not None:
        log(f'shared       : {len(stack.shared["H"])} amplitudes common to '
            f'every dish (marginalised)')

    A_calls = [0]

    def A_flat(v):
        A_calls[0] += 1
        return multidish_A(v, stack, S, np.diag(F) if np.ndim(F) == 2 else F,
                           evecs, lay)

    L = LinearOperator((lay.total, lay.total), matvec=A_flat,
                       rmatvec=A_flat)

    fg_block = None
    if fg_dense_modes > 0:
        t0 = time.time()
        if fg_block_mode == 'summed':
            fg_block = summed_foreground_block(dishes, evecs, fg_dense_modes,
                                               fg_beam_groups)
        else:
            fg_block = MaskedForegroundBlock(beam_eff, w_eff, evecs,
                                             N_inv_eff, n_dense=fg_dense_modes,
                                             n_groups=fg_beam_groups)
        fg_block.factor(_diag(F))
        log(f'fg precond   : exact-mask block ({fg_block_mode}), '
            f'{fg_block.n_dense} modes, built in {time.time() - t0:.0f} s')

    t0 = time.time()
    C, P = coupling_rows(stack, evecs, lay)
    w_adj = rfft_adjoint_weight(lay.rfft_shape, lay.f_len)
    if C is not None:
        log(f'woodbury     : {C.shape[0]} coupling rows, '
            f'{C.nbytes / 1e9:.2f} GB, built in {time.time() - t0:.0f} s')

    def preconditioner():
        M1 = BatchedPreconditioner(S, _diag(F), N_inv_eff, beam_eff, evecs,
                                   lay, fg_block=fg_block)
        return woodbury(M1, C, P, w_adj)

    precond = preconditioner()
    pk_trace, F_trace, g_trace, matvecs, fg_refreshes = [], [], [], [], []
    h_trace = []
    signal_sum, fg_sum, n_mean = np.zeros(shape), np.zeros(shape), 0
    fg_baseline, since_refresh = None, 0

    def save(name, rr, arr):
        if sample_dir is not None:
            np.save(os.path.join(sample_dir, f'{name}{rr}{suffix}.npy'), arr)

    start = time.time()
    for rr in tqdm(range(n_samples), disable=not progress):
        if save_x_every and rr % save_x_every == 0:
            save('x_sample_', rr, x)
        ws = _fft.rfftn(np.random.normal(size=shape), norm='ortho').ravel()
        wf = np.random.normal(size=lay.f_shape)
        wd = np.random.normal(size=(stack.n, int(np.prod(shape))))
        wg = [np.random.normal(size=k) for k in n_g]
        wh = (None if stack.shared is None
              else np.random.normal(size=len(stack.shared['H'])))
        z = stack.weighted_data(wd, wg, wh)
        b = multidish_b(stack, S, _diag(F), evecs, lay, ws, wf, z)

        M = LinearOperator((lay.total, lay.total), matvec=precond)
        n0 = A_calls[0]
        cb = None
        if solve_log_every:
            outer, t_solve, b_norm = [0], time.time(), np.linalg.norm(b)

            def cb(xk):
                outer[0] += 1
                if outer[0] % solve_log_every == 0:
                    res = np.linalg.norm(b - A_flat(xk)) / b_norm
                    log(f'  [{rr}] lgmres outer {outer[0]}: residual '
                        f'{res:.2e}, {A_calls[0] - n0} matvecs, '
                        f'{time.time() - t_solve:.0f} s')
        x, code = lgmres(L, b, x0=x, rtol=tol, atol=0, M=M, maxiter=maxiter,
                         inner_m=inner_m, outer_k=outer_k, callback=cb)
        matvecs.append(A_calls[0] - n0)
        if code != 0:
            log(f'  [{rr}] lgmres did not converge (exit {code})')

        s_k, f = lay.unpack(x)
        s = Us(s_k, False)
        sky = s.ravel() + Uf(evecs, f, False)
        if rr >= mean_from:
            signal_sum += s.reshape(shape)
            fg_sum += Uf(evecs, f, False).reshape(shape)
            n_mean += 1

        # h, then g_i | h, s, f, d_i, dish by dish.
        beamed = stack.forward(sky)
        resid = np.array([d.cube.ravel() for d in dishes]) - beamed
        h_now, g_now = stack.draw_systematics(resid)
        if h_now is not None:
            h_trace.append(h_now)
            save('h_trace', rr, h_now)
        g_trace.append(g_now)
        if any(len(g) for g in g_now):
            save('g_trace', rr, np.concatenate(g_now))

        sk = _fft.fftn(s - np.mean(s), norm='ortho')
        binned, kb = bin_it(sk, sig_k, idxs_S)
        _, pk = SCS(np.concatenate(binned), np.concatenate(kb))
        S = signal_prior(pk, idxs, dc_index)
        pk_trace.append(np.asarray(pk, float))
        save('Pk_trace', rr, pk)

        F = np.diag(FCS(f.reshape(-1, n_modes)))
        F_trace.append(_diag(F).copy())
        save('F_trace', rr, F)

        if fg_block is not None:
            if fg_baseline is None:
                fg_baseline = matvecs[-1]
            since_refresh += 1
            if since_refresh >= fg_refresh or matvecs[-1] > 2 * fg_baseline:
                fg_block.factor(_diag(F))
                fg_refreshes.append(rr)
                fg_baseline, since_refresh = None, 0
        precond = preconditioner()
        gc.collect()

    return MultiChain(pk=np.array(pk_trace), F=np.array(F_trace), g=g_trace,
                      matvecs=np.array(matvecs),
                      signal_mean=signal_sum / max(n_mean, 1),
                      fg_mean=fg_sum / max(n_mean, 1), mean_from=mean_from,
                      elapsed=time.time() - start, visible_modes=kept,
                      fg_refreshes=fg_refreshes, h=h_trace)


def _diag(F):
    return np.diag(F) if np.ndim(F) == 2 else np.asarray(F)


# ---------------------------------------------------------------------------
# Mock dishes
# ---------------------------------------------------------------------------

#: Width ripple of the measured MeerKAT beam: 0.13% at ~17.4 MHz
#: (docs/STATUS.md, "The beam in the MODEL").
RIPPLE_AMP = 1.3e-3
RIPPLE_PERIOD = 17.4

#: Fraction of each systematic's variance common to every dish. The
#: atmosphere is the same sky above every dish.
#: Each dish's own smooth spill, K (std): different ground under each
#: antenna, on top of the array-common 0.5 K. "Tens of mK" (Geoff,
#: 2026-12-16).
SPILL_SCATTER = 0.03


def _smooth_spill(grid, kw, level, gradient, seed):
    """The smooth (non-ripple) part of a ground-spill cube, std ``level`` K."""
    if not level:
        return np.zeros(grid.shape)
    k = {**kw, 'gradient': gradient}
    cube, truth = groundspill_cube(
        grid.freqs, grid.shape, ripple_rms=k['rms'], spill_level=level,
        period=k['period'], gradient=gradient,
        rng=np.random.default_rng(seed))
    return cube - truth['basis'].cube(truth['g_true'])


COMMON_FRAC = {'groundspill': 0.5, 'onef': 0.5, 'leakage': 0.5,
               'atmosphere': 1.0, 'gain': 0.5}


def dish_beam_params(n_dish, seed, width_scatter=0.01,
                     ripple_amp=RIPPLE_AMP, ripple_scatter=0.5):
    """Per-dish beam perturbations: width offset, ripple amplitude, phase.

    The ripple is common optics, so every dish has one of about
    ``ripple_amp``; its amplitude varies by ``ripple_scatter`` (fractional)
    and its phase by ~0.5 rad from dish to dish.
    """
    rng = np.random.default_rng(seed)
    return [dict(width=float(1 + width_scatter * rng.normal()),
                 ripple=float(ripple_amp * (1 + ripple_scatter * rng.normal())),
                 phase=float(0.5 * rng.normal()))
            for _ in range(n_dish)]


def dish_beam(freqs, shape, width=1.0, ripple=0.0, phase=0.0,
              fwhm_ref=BEAM_FWHM, nu_ref=None, index=1.0,
              period=RIPPLE_PERIOD, pix_deg=PIX_DEG):
    """A Gaussian beam whose width is offset and rippled in frequency::

        FWHM(nu) = fwhm_ref (nu_ref / nu)^index x width
                   x (1 + ripple sin(2 pi (nu - nu_0) / period + phase))
    """
    freqs = np.asarray(freqs, float)
    nu_ref = float(np.mean(freqs)) if nu_ref is None else float(nu_ref)
    fw = (beam_fwhm(freqs, fwhm_ref, nu_ref, index) * width
          * (1 + ripple * np.sin(2 * np.pi * (freqs - freqs[0]) / period
                                 + phase)))
    return gaussian_beam_fwhm(fw, shape, pix_deg=pix_deg)


def dish_flags(shape, footprint, rng, channel_frac=0.05, drop_rows=0):
    """A dish's mask: the footprint, minus random channels and scan rows."""
    nx, ny, nz = shape
    m = np.array(footprint, dtype=float, copy=True)
    nflag = int(round(channel_frac * nz))
    if nflag:
        m[:, :, rng.choice(nz, nflag, replace=False)] = 0
    if drop_rows:
        m[:, rng.choice(ny, int(drop_rows), replace=False), :] = 0
    return m


@dataclass
class MultiMock:
    """Several dishes' data on one sky, and the truth behind them."""
    grid: object
    hi: np.ndarray
    foreground: np.ndarray
    footprint: np.ndarray
    cubes: np.ndarray                 # (n, Nx, Ny, Nz)
    masks: np.ndarray                 # (n, Nx, Ny, Nz)
    noise_var: np.ndarray             # (n,)
    systematics: np.ndarray           # (n, Nx, Ny, Nz)
    beams: list
    sys_bases: list
    g_true: list
    config: dict

    @property
    def n_dish(self):
        return len(self.cubes)

    @property
    def shape(self):
        return self.grid.shape

    def sky(self, i):
        return self.beams[i].apply(self.hi + self.foreground)

    def dishes(self, beams=None, sys_bases=None, G=None):
        """:class:`Dish` objects for a fit; model beams/bases default to the
        truth's."""
        beams = self.beams if beams is None else beams
        out = []
        for i in range(self.n_dish):
            out.append(Dish(cube=self.cubes[i], w=self.masks[i].ravel(),
                            N=float(self.noise_var[i]), beam=beams[i],
                            sys_basis=None if sys_bases is None
                            else sys_bases[i],
                            G=None if G is None else G[i]))
        return out

    def summary(self):
        c = self.config
        sig = np.sqrt(self.noise_var)
        bp = c['beam_params']
        lines = [
            f'dishes       : {self.n_dish} on {self.shape}',
            f'noise        : per dish {sig.min():.2e}-{sig.max():.2e} K; '
            f'combined {1 / np.sqrt((1 / self.noise_var).sum()):.2e} K',
            f'beams        : width x {min(p["width"] for p in bp):.4f}-'
            f'{max(p["width"] for p in bp):.4f}, ripple '
            f'{min(p["ripple"] for p in bp):.1e}-'
            f'{max(p["ripple"] for p in bp):.1e} at {c["ripple_period"]:g} MHz',
            f'flags        : {c["channel_frac"]:.0%} channels per dish, '
            f'{c["drop_rows"]} scan rows on {c["n_drop"]} dishes',
            'systematic   : ' + ('none' if c['systematic'] is None else
                                 ', '.join(f'{n} (common {c["common_frac"][n]:g})'
                                           for n in c['systematic'])),
        ]
        return '\n'.join(lines)

    def save(self, path):
        np.savez(path, config=json.dumps(self.config), hi=self.hi,
                 foreground=self.foreground, footprint=self.footprint[:, :, 0],
                 cubes=self.cubes, masks=self.masks.astype(np.uint8),
                 noise_var=self.noise_var, systematics=self.systematics,
                 g_true=np.array(_pad(self.g_true)))


def _pad(gs):
    n = max((len(g) for g in gs), default=0)
    return [np.concatenate([np.ravel(g), np.full(n - len(np.ravel(g)),
                                                 np.nan)]) for g in gs]


def make_multidish_mock(n_dish=4, shape=MOCK_SHAPE, seed=0, systematic=None,
                        sys_kwargs=None, common_frac=None,
                        del_t=DEL_T, tsys_scatter=0.1,
                        width_scatter=0.01, ripple_amp=RIPPLE_AMP,
                        ripple_scatter=0.5, ripple_period=RIPPLE_PERIOD,
                        channel_frac=0.05, drop_rows=3, drop_frac=0.25,
                        spill_scatter=SPILL_SCATTER, identical=False):
    """Build ``n_dish`` dishes observing one sky.

    **Noise is set by the combined sensitivity**: ``del_t`` is the
    integration time of the *combined* data, so each dish has
    ``sqrt(n_dish)`` times the one-dish noise of :func:`imgibbs.make_mock`
    at that ``del_t`` (scattered by ``tsys_scatter``), and the array as a
    whole matches a one-dish run -- which is what the joint fit is compared
    against.

    Parameters
    ----------
    systematic : as :func:`imgibbs.make_mock` (``'all'`` is the three
        additive ones).
    common_frac : dict, optional
        Fraction of each systematic's variance shared by every dish
        (default :data:`COMMON_FRAC`). Each dish's cube is
        ``sqrt(c) x common + sqrt(1 - c) x own``, both in the dish's basis.
        For ground spill this mixes the ripple only; the smooth spill is
        set by ``spill_scatter``.
    spill_scatter : float
        Standard deviation, K, of each dish's OWN smooth spill (its own level
        and scan gradient: a different patch of ground), on top of the
        array-common smooth spill of ``spill_level`` (0.5 K). Tens of mK by
        default (:data:`SPILL_SCATTER`).
    width_scatter, ripple_amp, ripple_scatter, ripple_period :
        :func:`dish_beam_params`; the mean beam is the 1.5 deg Gaussian.
    channel_frac : float
        Channels flagged at random in each dish.
    drop_rows, drop_frac :
        ``drop_frac`` of the dishes lose ``drop_rows`` scan rows.
    identical : bool
        The exactness control: every dish gets the mean beam, the footprint
        alone as its mask, the same noise level, and the common systematic
        only. The joint fit is then the same posterior as a fit of the
        averaged map.
    """
    shape = tuple(int(n) for n in shape)
    grid = mock_grid(shape)
    seeds = component_seeds(seed)
    footprint = drift_footprint(shape)
    hi = hi_cube(grid, seeds['hi'])
    fg = foreground_cube(grid, seeds['foreground'])[0]
    ss = np.random.SeedSequence([seed, 7919])
    s_beam, s_flag, s_noise, s_sys = (int(c.generate_state(1)[0])
                                      for c in ss.spawn(4))

    if identical:
        bp = [dict(width=1.0, ripple=ripple_amp, phase=0.0)
              for _ in range(n_dish)]
    else:
        bp = dish_beam_params(n_dish, s_beam, width_scatter, ripple_amp,
                              ripple_scatter)
    beams = [dish_beam(grid.freqs, shape, period=ripple_period, **p)
             for p in bp]

    rng_f = np.random.default_rng(s_flag)
    n_drop = 0 if identical else int(round(drop_frac * n_dish))
    masks = np.array([
        footprint if identical else
        dish_flags(shape, footprint, rng_f, channel_frac,
                   drop_rows if i < n_drop else 0)
        for i in range(n_dish)])

    sigma = noise_rms(T_SYS, DEL_NU, del_t) * np.sqrt(n_dish)
    rng_n = np.random.default_rng(s_noise)
    scale = (np.ones(n_dish) if identical else
             np.abs(1 + tsys_scatter * rng_n.normal(size=n_dish)))
    noise_var = (sigma * scale) ** 2

    names = _systematic_names(systematic)
    cf = {**COMMON_FRAC, **(common_frac or {})}
    if identical:
        cf = {k: 1.0 for k in cf}
    sys_kwargs = sys_kwargs or {}
    common_seeds = dict(zip(SYSTEMATICS, (int(c.generate_state(1)[0]) for c in
                                          np.random.SeedSequence(
                                              [s_sys, 0]).spawn(
                                              len(SYSTEMATICS)))))
    cubes, systs, bases, gts = [], [], [], []
    for i in range(n_dish):
        sky = beams[i].apply(hi + fg)
        sys_i = np.zeros(shape)
        parts, gs = [], []
        dish_seeds = dict(zip(SYSTEMATICS, (int(c.generate_state(1)[0]) for c
                                            in np.random.SeedSequence(
                                                [s_sys, i + 1]).spawn(
                                                len(SYSTEMATICS)))))
        for name in (names or []):
            kw = {**SYSTEMATICS[name], **sys_kwargs.get(name, {})}
            smooth = None
            if name == 'groundspill':
                # The smooth spill: array-common, plus each dish's own.
                smooth = _smooth_spill(grid, kw, kw['spill_level'],
                                       kw['gradient'], common_seeds[name])
                if not identical and spill_scatter:
                    r = np.random.default_rng([dish_seeds[name], 1])
                    smooth = smooth + _smooth_spill(
                        grid, kw, spill_scatter,
                        float(kw['gradient'] + 0.3 * r.normal()),
                        dish_seeds[name])
                kw = {**kw, 'spill_level': 0.0}
            c_cube, basis, c_g = systematic_cube(name, grid,
                                                 common_seeds[name], sky=sky,
                                                 **kw)
            a = np.sqrt(cf[name])
            cube, g = a * c_cube, a * np.ravel(c_g)
            if cf[name] < 1:
                o_kw = dict(kw)
                if name == 'groundspill':
                    # Ground spill is deterministic given its shape; give
                    # each dish its own ripple phase and scan gradient.
                    r = np.random.default_rng(dish_seeds[name])
                    o_kw.update(phase=float(r.uniform(0, 2 * np.pi)),
                                gradient=float(kw['gradient']
                                               + 0.3 * r.normal()))
                o_cube, _, o_g = systematic_cube(name, grid, dish_seeds[name],
                                                 sky=sky, **o_kw)
                b = np.sqrt(1 - cf[name])
                cube, g = cube + b * o_cube, g + b * np.ravel(o_g)
            if smooth is not None:
                cube = cube + smooth
            sys_i += cube
            parts.append(basis)
            gs.append(g)
        noise = np.random.default_rng([s_noise, i]).normal(
            scale=np.sqrt(noise_var[i]), size=shape)
        cube = (sky + sys_i + noise) * masks[i]
        cube[(masks[i] > 0) & (cube == 0)] = 1e-12
        cubes.append(cube)
        systs.append(sys_i)
        if parts:
            bases.append(parts[0] if len(parts) == 1
                         else CompositeBasis(parts, names))
            gts.append(np.concatenate(gs))
        else:
            bases.append(None)
            gts.append(np.zeros(0))

    config = dict(n_dish=n_dish, shape=list(shape), seed=seed,
                  systematic=names, sys_kwargs=sys_kwargs,
                  common_frac={n: cf[n] for n in (names or [])},
                  del_t=del_t, tsys_scatter=tsys_scatter,
                  beam_params=bp, ripple_period=ripple_period,
                  channel_frac=0.0 if identical else channel_frac,
                  drop_rows=drop_rows, n_drop=n_drop,
                  spill_scatter=0.0 if identical else spill_scatter,
                  identical=identical)
    return MultiMock(grid=grid, hi=hi, foreground=fg, footprint=footprint,
                     cubes=np.array(cubes), masks=masks, noise_var=noise_var,
                     systematics=np.array(systs), beams=beams,
                     sys_bases=bases, g_true=gts, config=config)


def load_multidish_mock(path):
    """Read a :class:`MultiMock`; beams and bases are rebuilt from config."""
    with np.load(path) as z:
        config = json.loads(str(z['config']))
        a = {k: z[k] for k in z.files if k != 'config'}
    shape = tuple(config['shape'])
    grid = mock_grid(shape)
    beams = [dish_beam(grid.freqs, shape, period=config['ripple_period'], **p)
             for p in config['beam_params']]
    names = config['systematic']
    bases = []
    for i in range(config['n_dish']):
        if not names:
            bases.append(None)
            continue
        sky = beams[i].apply(a['hi'] + a['foreground'])
        parts = []
        for name in names:
            kw = {**SYSTEMATICS[name], **config['sys_kwargs'].get(name, {})}
            parts.append(systematic_cube(name, grid, 0, sky=sky, **kw)[1])
        bases.append(parts[0] if len(parts) == 1
                     else CompositeBasis(parts, names))
    footprint = np.broadcast_to(a['footprint'][:, :, None], shape).astype(float)
    g_true = [g[~np.isnan(g)] for g in a['g_true']]
    return MultiMock(grid=grid, hi=a['hi'], foreground=a['foreground'],
                     footprint=footprint, cubes=a['cubes'],
                     masks=a['masks'].astype(float),
                     noise_var=a['noise_var'], systematics=a['systematics'],
                     beams=beams, sys_bases=bases, g_true=g_true,
                     config=config)
