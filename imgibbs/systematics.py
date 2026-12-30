"""Instrumental systematics as a third component in the Gibbs model.

The sampler's data model is ``d = w * (Us s + Uf f) + n``. This module adds a
third additive term::

    d = w * (Us s + Uf f + Ug g) + n

where ``Ug`` is a **fixed, low-rank** basis of systematic templates and ``g``
is a short vector of amplitudes sampled jointly with everything else. The
first (and so far only) systematic implemented is ground spill.

Why a separate block at all
---------------------------
The foreground block already has per-pixel free amplitudes on ``n_modes``
smooth frequency modes, so *any* component that is smooth in frequency lies
inside its span, whatever its spatial structure. Measured on this grid, with
the orthonormalised Legendre basis the sampler uses, the fraction of a
template's power the foreground block can absorb is:

============================  ======  ======  ======
template                      n=6     n=10    n=20
============================  ======  ======  ======
smooth spill, ``nu^beta``     1.0000  1.0000  1.0000
ripple, 40 MHz period         0.9945  1.0000  1.0000
ripple, 20 MHz period         0.2872  0.9886  1.0000
ripple, 17.5 MHz period       0.1837  0.9378  1.0000
ripple, 10 MHz period         0.0577  0.2155  0.9987
ripple, 5 MHz period          0.0149  0.0526  0.1954
============================  ======  ======  ======

Reproduce with :func:`period_scan` on the (70, 45, 250) band; ``tests/`` pins
these values.

Two things follow, and they set the whole design of this module.

**The smooth part of ground spill is not identifiable, and does not need to
be.** It is absorbed to machine precision at any ``n_modes``. Putting a smooth
template in ``Ug`` would only make the system rank-deficient against ``Uf``.
:func:`spectral_templates` therefore omits it by default. **This changes
under a beam:** spill is not beamed, the foreground model ``B Uf f`` is, and
the smooth spill is then neither absorbed nor degenerate -- include it
(``include_smooth=True``; ``run_gibbs.py --gs-smooth``).

**The ripple is identifiable, and it lands where it hurts.** A ripple of
period ``P`` MHz is a pure ``k_parallel`` mode at ``k = 2*pi*B/(Lz*P)``; on the
current (70, 45, 250) grid (B = 52.04 MHz, Lz = 254.39 Mpc) that is

    P = 20 MHz -> k = 0.064,  17.5 -> 0.073,  10 -> 0.129 Mpc^-1

against k-bin centres ``[0.068, 0.160, 0.374, 0.875, 2.046]``. A standing wave
anywhere in the 10-20 MHz range sits in the lowest one or two signal bins.

Raising ``n_modes`` does absorb the ripple -- but ``docs/STATUS.md`` records
that ``n_modes = 20`` removes the 21cm signal too (T(k) 0.006-0.06) and
destroys convergence (tau_int 54-105). So "use more foreground modes" is not
available as a fix, which is the argument for modelling the systematic
explicitly with a tight prior instead of buying it more free polynomials.

The model
---------
Ground spill is far-sidelobe pickup of ~280 K ground emission. Two pieces:

* a **smooth envelope** ``eta(nu)``: the spillover fraction rises toward low
  frequency roughly as the beam solid angle, ``(nu/nu_ref)^beta`` with
  ``beta ~ -2``;
* a **standing-wave ripple** of period ``P``, set by the round trip between
  the dish and the subreflector/feed, modulating that envelope.

Spatially, a drift scan at fixed elevation sees a ground pattern that is
constant in the telescope frame, so to lowest order the contribution is the
same in every map pixel. What breaks that degeneracy is the azimuth range
covered within a scan, which maps onto the scan direction of the map. The
spatial model here is therefore a **low-order polynomial along the scan axis**
(constant + gradient by default) -- not per-pixel freedom, which would make
the systematic degenerate with the foreground all over again.

That gives ``n_s * n_t`` parameters -- four by default -- for a contaminant
that would otherwise sit on top of the lowest k-bins.

Nothing here is MeerKAT-specific: the period, the envelope index, the
amplitudes and the polynomial order are all arguments.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

#: Physical temperature of the ground, K. Very nearly a constant of nature for
#: this purpose -- ground emission is thermal at ~ambient.
T_GROUND = 280.0

#: Default standing-wave period in MHz. For a Gregorian dish this is
#: ``c / (2 * focal distance)``; ~17.5 MHz corresponds to ~8.5 m. It is a
#: default, not a constant -- set it from the instrument you are modelling.
RIPPLE_PERIOD_MHZ = 17.5

#: Default spectral index of the spillover envelope. The spilled power follows
#: the beam solid angle, which goes as lambda^2, hence -2.
ENVELOPE_INDEX = -2.0


# ---------------------------------------------------------------------------
# Frequency structure
# ---------------------------------------------------------------------------

def spillover_envelope(freqs, beta=ENVELOPE_INDEX, nu_ref=None):
    """The smooth part of the spillover fraction, normalised to 1 at ``nu_ref``.

    Parameters
    ----------
    freqs : array, MHz
    beta : float
        Spectral index. ``-2`` follows the beam solid angle.
    nu_ref : float, optional
        Reference frequency. Defaults to the band centre.

    Returns
    -------
    array, same shape as ``freqs``

    Notes
    -----
    On its own this is **invisible to the sampler** -- it lies entirely within
    the foreground basis (see the module docstring). It is here because it
    modulates the ripple, and because injecting it is how you demonstrate that
    the foreground block really does swallow it.
    """
    freqs = np.asarray(freqs, dtype=float)
    if nu_ref is None:
        nu_ref = 0.5 * (freqs[0] + freqs[-1])
    return (freqs / nu_ref) ** beta


def deflate_foreground(templates, fg_basis):
    """Project the foreground span out of ``templates``, then renormalise.

    The part of a template that lies inside ``Uf``'s span is not a systematic
    the sampler can identify -- it is a direction where ``f`` and ``g`` are
    degenerate, and the split between them is decided by the priors rather
    than by the data.

    **Measured, ground spill, 2500 samples per arm, identical injected cube.**
    Leaving that direction in recovered 76.4% of the injected amplitude and
    left 15x the true H I power in the contaminated bin. Deflating the model
    basis recovered 89.6% -- against a ceiling of ``sqrt(1 - 0.184)`` = 90.4%,
    so 99.2% of what was reachable -- and brought that bin to 0.12 against an
    uncontaminated control of 0.13, with every other bin matching the control
    as well. Deflation also shrank the posterior width 5x and cut the runtime
    3x (9.14 -> 2.86 s/sample), because the degenerate direction was what the
    linear solve was struggling on.

    The 1/f and leakage runs are *not* independent confirmation of this: their
    truth is drawn from the same deflated basis as their model, so they have
    no degenerate part to lose. See ``docs/STATUS.md``.

    Deflation is cheap and well conditioned here. On the live grid a 17.5 MHz
    ripple keeps 82% of its *power* -- hence 90.3% of its amplitude, which is
    the ceiling above -- the Gram condition number moves 1.01 -> 1.01, and the
    residual overlap with the foreground is ~1e-15.

    Parameters
    ----------
    templates : array (n_t, n_freq)
    fg_basis : array (n_modes, n_freq), ORTHONORMAL rows

    Returns
    -------
    array (n_t, n_freq), unit RMS, orthogonal to ``fg_basis``.
    """
    fg_basis = np.asarray(fg_basis, dtype=float)
    orth = np.abs(fg_basis @ fg_basis.T - np.eye(len(fg_basis))).max()
    if orth > 1e-8:
        raise ValueError(f'fg_basis rows are not orthonormal (max |B B^T - I| '
                         f'= {orth:.2e}); the projection assumes they are')
    out = templates - (templates @ fg_basis.T) @ fg_basis
    rms = np.sqrt(np.mean(out ** 2, axis=1))
    if np.any(rms < 1e-10):
        raise ValueError('a template lies entirely inside the foreground span '
                         'and vanishes under deflation; drop it instead')
    return out / rms[:, None]


def spectral_templates(freqs, period=RIPPLE_PERIOD_MHZ, n_harmonics=1,
                       beta=ENVELOPE_INDEX, include_smooth=False,
                       fg_basis=None):
    """Frequency templates for the ground-spill block, unit RMS each.

    The ripple enters as a cosine/sine **pair** at each harmonic rather than
    as an amplitude and a phase. That is the whole reason this block can live
    inside the constrained realisation: amplitude and phase are a nonlinear
    pair, but the two quadratures are linear parameters, so the joint solve
    stays linear and no Metropolis step is needed. The period itself is *not*
    a linear parameter -- it is fixed here (see :func:`period_scan` if you
    need to search over it).

    Parameters
    ----------
    freqs : array, MHz
    period : float
        Standing-wave period in MHz.
    n_harmonics : int
        Number of harmonics to include. Harmonic ``m`` has period
        ``period / m``, i.e. twice the ``k_parallel``.
    beta : float
        Index of the envelope multiplying the ripple.
    include_smooth : bool
        Add the bare envelope as a template. **Off by default, and without a
        beam you want it off**: it is degenerate with the foreground block to
        machine precision, so including it adds a null direction that only the
        prior on ``G`` regularises. **With a beam you want it on**: the spill
        is not beamed but the foreground model is, so ``B Uf f`` cannot fit
        the smooth spill (``run_gibbs.py --gs-smooth``).

    Returns
    -------
    array, shape ``(n_t, n_freq)``
        ``n_t = 2 * n_harmonics`` (+1 if ``include_smooth``). Each row is
        normalised to unit RMS over the band, so the matching amplitude in
        ``g`` is read directly in K.
    """
    freqs = np.asarray(freqs, dtype=float)
    if period <= 0:
        raise ValueError(f'period must be positive, got {period}')
    env = spillover_envelope(freqs, beta=beta)
    phase = 2 * np.pi * (freqs - freqs[0]) / period

    rows = []
    if include_smooth:
        rows.append(env)
    for m in range(1, int(n_harmonics) + 1):
        rows.append(env * np.cos(m * phase))
        rows.append(env * np.sin(m * phase))

    out = np.array(rows)
    out = out / np.sqrt(np.mean(out ** 2, axis=1))[:, None]
    return out if fg_basis is None else deflate_foreground(out, fg_basis)


def ripple_wavenumber(period, bandwidth, Lz):
    """``k_parallel`` in Mpc^-1 of a ripple of ``period`` MHz.

    A ripple is a single Fourier mode along the frequency axis, so it does not
    spread across k-bins -- it dumps all of its power into whichever bin
    contains this value. Use it to check, before running anything, whether a
    given standing wave lands on top of the signal bins.

    Parameters
    ----------
    period : float
        Ripple period, MHz.
    bandwidth : float
        Total band width, MHz (``freqs[-1] - freqs[0]``).
    Lz : float
        Comoving depth of the band, Mpc (``grid.box_dims[2]``).
    """
    return 2 * np.pi * bandwidth / (Lz * period)


def period_scan(freqs, periods, fg_basis):
    """Fraction of each ripple period the foreground block can absorb.

    This is the table in the module docstring, for an arbitrary band and
    foreground basis. Anything close to 1 is invisible to a systematics block
    -- not because it is harmless, but because the foreground already removes
    it. Anything close to 0 passes straight through the foreground clean and
    is what this module is for.

    Parameters
    ----------
    freqs : array, MHz
    periods : array
        Ripple periods, MHz.
    fg_basis : array, shape (n_modes, n_freq)
        The foreground basis, **orthonormal rows** (the sampler's ``evecs``).

    Returns
    -------
    array, one absorbed fraction in [0, 1] per period.
    """
    fg_basis = np.asarray(fg_basis, dtype=float)
    orth = np.abs(fg_basis @ fg_basis.T - np.eye(len(fg_basis))).max()
    if orth > 1e-8:
        raise ValueError(f'fg_basis rows are not orthonormal (max |B B^T - I| '
                         f'= {orth:.2e}); the projection below assumes they are')

    out = []
    for period in np.atleast_1d(periods):
        # Average the two quadratures: the answer should not depend on where
        # the band happens to cut the standing wave.
        tmpl = spectral_templates(freqs, period=period, n_harmonics=1)
        tmpl = tmpl / np.linalg.norm(tmpl, axis=1)[:, None]
        out.append(float(np.mean(np.sum((fg_basis @ tmpl.T) ** 2, axis=0))))
    return np.array(out)


# ---------------------------------------------------------------------------
# Spatial structure
# ---------------------------------------------------------------------------

def scan_templates(shape, order=1, scan_axis=0):
    """Low-order polynomial patterns along the scan direction, unit RMS each.

    Parameters
    ----------
    shape : tuple (Nx, Ny, Nz)
        Cube shape. Only the two spatial axes are used.
    order : int
        Highest polynomial degree. ``0`` is a constant offset (the pure
        drift-scan limit), ``1`` adds a gradient, and so on.
    scan_axis : {0, 1}
        Which spatial axis the telescope scanned along. For the MeerKLASS
        drift scan that is axis 0 (RA), since the sky moves through the beam
        in RA while elevation is held fixed.

    Returns
    -------
    array, shape ``(order + 1, Nx * Ny)``

    Notes
    -----
    Deliberately **not** per-pixel. Per-pixel amplitudes on a smooth spectral
    template are exactly what the foreground block already provides, so a
    systematic with that much spatial freedom is unidentifiable no matter what
    its frequency structure looks like. The physics agrees: ground pickup is
    fixed in the telescope frame and varies only with pointing, so it is
    smooth and low-order in map coordinates.
    """
    if scan_axis not in (0, 1):
        raise ValueError(f'scan_axis must be 0 or 1, got {scan_axis}')
    nx, ny = shape[0], shape[1]
    n_scan = (nx, ny)[scan_axis]

    coord = np.linspace(-1.0, 1.0, n_scan)
    vander = np.polynomial.legendre.legvander(coord, int(order)).T  # (order+1, n)

    rows = []
    for row in vander:
        pattern = (np.repeat(row[:, None], ny, axis=1) if scan_axis == 0
                   else np.repeat(row[None, :], nx, axis=0))
        rows.append(pattern.ravel())

    out = np.array(rows)
    return out / np.sqrt(np.mean(out ** 2, axis=1))[:, None]


# ---------------------------------------------------------------------------
# The basis operator
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SystematicBasis:
    """A separable systematic basis and the ``Ug`` operator built from it.

    Each template is an outer product ``spatial[s] x spectral[t]``, so the
    amplitude array ``g`` has shape ``(n_s, n_t)``. Separability is what keeps
    this cheap: applying ``Ug`` is two small matrix multiplies, and the Gram
    matrix needed by the preconditioner factorises exactly (see :meth:`gram`)
    instead of being assembled over a million voxels.

    Attributes
    ----------
    spatial : array, shape (n_s, Nx*Ny)
    spectral : array, shape (n_t, n_freq)
    shape : tuple (Nx, Ny, Nz)
    """

    spatial: np.ndarray
    spectral: np.ndarray
    shape: tuple

    def __post_init__(self):
        nx, ny, nz = self.shape
        if self.spatial.shape[1] != nx * ny:
            raise ValueError(f'spatial templates are {self.spatial.shape[1]} '
                             f'pixels, cube is {nx * ny}')
        if self.spectral.shape[1] != nz:
            raise ValueError(f'spectral templates are {self.spectral.shape[1]} '
                             f'channels, cube is {nz}')

    # -- shape metadata ----------------------------------------------------
    @property
    def n_s(self):
        return self.spatial.shape[0]

    @property
    def n_t(self):
        return self.spectral.shape[0]

    @property
    def g_shape(self):
        """Shape of the amplitude array ``g``."""
        return (self.n_s, self.n_t)

    @property
    def n_params(self):
        """Length of ``g`` flattened -- how much the solution vector grows."""
        return self.n_s * self.n_t

    # -- the operator ------------------------------------------------------
    def apply(self, g):
        """``Ug g``: amplitudes -> a flattened cube."""
        g = np.asarray(g).reshape(self.g_shape)
        return (self.spatial.T @ g @ self.spectral).ravel()

    def adjoint(self, y):
        """``Ug^T y``: a flattened cube -> amplitudes, shape ``(n_s, n_t)``."""
        y = np.asarray(y).reshape(-1, self.shape[2])
        return self.spatial @ y @ self.spectral.T

    def gram(self):
        """``Ug^T Ug`` as a dense ``(n_params, n_params)`` matrix.

        Because the templates are separable, the full Gram matrix is the
        Kronecker product of the two small ones -- exact, not an
        approximation. Ordering matches ``g.ravel()`` (spatial index slowest).
        """
        return np.kron(self.spatial @ self.spatial.T,
                       self.spectral @ self.spectral.T)

    def cube(self, g):
        """``Ug g`` reshaped back to ``(Nx, Ny, Nz)``, for plotting."""
        return self.apply(g).reshape(self.shape)


@dataclass(frozen=True)
class TemplateBasis:
    """A systematic basis held as explicit template cubes.

    For templates that are not separable, which :func:`beam_project` makes.
    It has the interface :class:`SystematicBasis` presents to the solver, and
    keeps the ``g_shape`` (and ``n_s``, ``n_t``) of the basis it came from, so
    amplitude arrays are laid out the same way.

    Attributes
    ----------
    templates : array, shape (n_params, Nx*Ny*Nz)
        One flattened cube per amplitude, in ``g.ravel()`` order.
    shape : tuple (Nx, Ny, Nz)
    g_shape : tuple
    """
    templates: np.ndarray
    shape: tuple
    g_shape: tuple

    @property
    def n_s(self):
        return self.g_shape[0]

    @property
    def n_t(self):
        return self.g_shape[1]

    @property
    def n_params(self):
        return self.templates.shape[0]

    def apply(self, g):
        return np.asarray(g).ravel() @ self.templates

    def adjoint(self, y):
        return (self.templates @ np.asarray(y).ravel()).reshape(self.g_shape)

    def gram(self):
        return self.templates @ self.templates.T

    def cube(self, g):
        return self.apply(g).reshape(self.shape)


class CompositeBasis:
    """Several systematic blocks sampled as one.

    ``g`` is the concatenation of each part's amplitudes, flattened, so
    ``g_shape`` is ``(n_params,)``; :meth:`split` cuts it back into the parts'
    own shapes. The Gram matrix is assembled block by block, cross terms
    included -- they are what decides whether two systematics can be told
    apart (see :meth:`overlap`).

    Parameters
    ----------
    parts : sequence of SystematicBasis or TemplateBasis
    names : sequence of str, optional
    """

    def __init__(self, parts, names=None):
        self.parts = list(parts)
        if not self.parts:
            raise ValueError('a CompositeBasis needs at least one part')
        shapes = {tuple(p.shape) for p in self.parts}
        if len(shapes) != 1:
            raise ValueError(f'parts are on different grids: {shapes}')
        self.shape = shapes.pop()
        self.names = (list(names) if names is not None
                      else [f'part{i}' for i in range(len(self.parts))])
        if len(self.names) != len(self.parts):
            raise ValueError('one name per part')
        edges = np.cumsum([0] + [p.n_params for p in self.parts])
        self.slices = [slice(a, b) for a, b in zip(edges[:-1], edges[1:])]

    @property
    def n_params(self):
        return self.slices[-1].stop

    @property
    def g_shape(self):
        return (self.n_params,)

    def split(self, g):
        """``g`` as a dict of each part's amplitudes, in its own shape."""
        g = np.asarray(g).ravel()
        return {n: g[sl].reshape(p.g_shape) for n, p, sl in
                zip(self.names, self.parts, self.slices)}

    def apply(self, g):
        g = np.asarray(g).ravel()
        return sum(p.apply(g[sl]) for p, sl in zip(self.parts, self.slices))

    def adjoint(self, y):
        return np.concatenate([np.asarray(p.adjoint(y)).ravel()
                               for p in self.parts])

    def _cross(self, a, b):
        if isinstance(a, SystematicBasis) and isinstance(b, SystematicBasis):
            return np.kron(a.spatial @ b.spatial.T, a.spectral @ b.spectral.T)
        cols = [np.asarray(a.adjoint(b.apply(e))).ravel()
                for e in np.eye(b.n_params)]
        return np.array(cols).T

    def gram(self):
        out = np.zeros((self.n_params, self.n_params))
        for i, (a, sa) in enumerate(zip(self.parts, self.slices)):
            out[sa, sa] = a.gram()
            for b, sb in zip(self.parts[i + 1:], self.slices[i + 1:]):
                block = self._cross(a, b)
                out[sa, sb] = block
                out[sb, sa] = block.T
        return out

    def cube(self, g):
        return self.apply(g).reshape(self.shape)

    def overlap(self, weights=None):
        """Largest cosine of the principal angles between each pair of parts.

        1 means some combination of one part's templates is exactly a
        combination of the other's: the data constrain their sum along that
        direction, and only the prior splits it. ``weights`` (a flattened
        mask) restricts the inner product to observed voxels.
        """
        w = (np.ones(int(np.prod(self.shape))) if weights is None
             else np.asarray(weights, float).ravel())
        keep = w > 0
        q = []
        for p in self.parts:
            t = np.array([p.apply(e) for e in np.eye(p.n_params)])[:, keep]
            q.append(np.linalg.qr(t.T)[0])
        k = len(self.parts)
        out = np.eye(k)
        for i in range(k):
            for j in range(i + 1, k):
                out[i, j] = out[j, i] = np.linalg.svd(
                    q[i].T @ q[j], compute_uv=False)[0]
        return out


def project_out_beamed(cube, transfer, fg_basis, min_transfer=1e-3):
    """Remove from ``cube`` the part ``B Uf f`` can fit, at every ``k_perp``.

    ``B`` is diagonal in ``(k_perp, nu)``, so ``B Uf f`` spans, at each
    transverse wavenumber, the columns of ``B(k_perp, nu) Uf(nu)``; this
    subtracts the least-squares fit onto them (unweighted, on the full grid).
    Columns whose singular value is below ``min_transfer`` are left alone:
    where the beam has removed the sky, ``B Uf f`` can fit nothing, and an
    arbitrary basis for that null space must not be projected out.

    Parameters
    ----------
    cube : array (Nx, Ny, Nz)
    transfer : array (Nx, Ny, Nz)
        ``B`` on the full transverse grid (``Beam.full_transfer()``).
    fg_basis : array (n_modes, Nz), orthonormal rows
    """
    c = np.fft.fft2(np.asarray(cube, dtype=float), axes=(0, 1))
    A = transfer[..., None] * np.asarray(fg_basis).T            # (nx,ny,nz,m)
    Uv, sv, _ = np.linalg.svd(A, full_matrices=False)
    Uv = Uv * (sv > min_transfer)[..., None, :]
    c = c - np.einsum('ijfm,ijm->ijf', Uv,
                      np.einsum('ijfm,ijf->ijm', Uv, c))
    return np.fft.ifft2(c, axes=(0, 1)).real


def beam_project(basis, transfer, fg_basis, rows, min_transfer=1e-3):
    """``basis`` with ``B Uf`` projected out of its spectral ``rows``.

    A template that ``B Uf f`` can almost reproduce leaves a near-null
    direction in the solve: the data fix only the small part ``B Uf f``
    cannot fit, and the solver barely moves the amplitude (STATUS.md,
    finding 9 of "The beam in the MODEL", the smooth ground spill). Removing
    the reproducible part from the template removes the direction without
    changing what the model can fit: the removed part lies in the span of
    ``B Uf`` by construction, so ``f`` takes it instead. Amplitudes keep
    their meaning in K -- a component ``c x template`` is still fitted by
    ``g = c``.

    Parameters
    ----------
    basis : SystematicBasis
    transfer, fg_basis, min_transfer :
        As :func:`project_out_beamed`.
    rows : sequence of int
        Spectral template indices to project (e.g. ``[0]``, the smooth
        template when ``include_smooth`` is set).

    Returns
    -------
    TemplateBasis
    """
    eye = np.eye(basis.n_params).reshape((basis.n_params,) + basis.g_shape)
    out = []
    for e in eye:
        t = basis.cube(e)
        if np.flatnonzero(e.sum(axis=0))[0] in rows:
            t = project_out_beamed(t, transfer, fg_basis, min_transfer)
        out.append(t.ravel())
    return TemplateBasis(templates=np.array(out), shape=basis.shape,
                         g_shape=basis.g_shape)


def beam_project_all(basis, transfer, fg_basis, min_transfer=1e-3):
    """Every template of ``basis`` (each block of a composite) with ``B Uf``
    projected out (:func:`beam_project` on all rows).

    The cure for the one-map solve that stalls when channels are flagged and
    several blocks are modelled (ground spill, 1/f, leakage, gain): each is
    nearly reproducible by ``B Uf f`` or by another block through it, and the
    preconditioner's Woodbury correction is not exact under flags. With the
    ``B Uf``-fittable parts gone the near-degeneracies go with them
    (docs/STATUS.md, 2026-12-30). Exact for ONE map -- what was removed lies
    in the span of ``B Uf`` on the full grid, so ``f`` takes it, mask or
    not. Not with several dishes sharing ``f`` (each has its own beam).

    Returns a :class:`TemplateBasis`, or a :class:`CompositeBasis` of them
    with the same block names.
    """
    composite = isinstance(basis, CompositeBasis)
    parts = basis.parts if composite else [basis]
    out = [beam_project(p, transfer, fg_basis,
                        rows=range(int(np.prod(p.g_shape))),
                        min_transfer=min_transfer)
           for p in parts]
    return CompositeBasis(out, basis.names) if composite else out[0]


def groundspill_basis(freqs, shape, period=RIPPLE_PERIOD_MHZ, n_harmonics=1,
                      order=1, scan_axis=0, beta=ENVELOPE_INDEX,
                      include_smooth=False, fg_basis=None):
    """Build the ground-spill :class:`SystematicBasis` for one grid.

    The default is four parameters: {constant, scan gradient} x {cos, sin} at
    one standing-wave period.

    See :func:`spectral_templates` and :func:`scan_templates` for the
    arguments; ``include_smooth`` is off for the reason given in the module
    docstring.
    """
    return SystematicBasis(
        spatial=scan_templates(shape, order=order, scan_axis=scan_axis),
        spectral=spectral_templates(freqs, period=period,
                                    n_harmonics=n_harmonics, beta=beta,
                                    include_smooth=include_smooth,
                                    fg_basis=fg_basis),
        shape=tuple(int(n) for n in shape),
    )


# ---------------------------------------------------------------------------
# Injection
# ---------------------------------------------------------------------------

def groundspill_cube(freqs, shape, ripple_rms, spill_level=0.0,
                     period=RIPPLE_PERIOD_MHZ, beta=ENVELOPE_INDEX,
                     order=1, scan_axis=0, gradient=0.3, phase=0.0,
                     rng=None):
    """A ground-spill contaminant cube, in K, for injection.

    Parameters
    ----------
    freqs : array, MHz
    shape : tuple (Nx, Ny, Nz)
    ripple_rms : float
        RMS of the ripple over the cube, K. **This is the knob that matters.**
        For scale on the current grid: the simulated H I cube has an RMS of
        8.6e-4 K and the thermal noise 1.1e-3 K per voxel, so ``ripple_rms =
        1e-3`` is a systematic at roughly the level of the signal it sits on.
    spill_level : float
        RMS of the *smooth* spillover component, K. Defaults to zero. Setting
        it large (0.5 K is physically reasonable for a few 1e-3 of the beam on
        280 K ground) is a useful demonstration: it changes the recovered P(k)
        not at all, because the foreground block absorbs it completely.
    period, beta, order, scan_axis :
        As :func:`groundspill_basis`.
    gradient : float
        Amplitude of the scan-direction gradient relative to the constant
        term. ``0`` is the pure drift-scan limit -- spatially uniform, and
        therefore only distinguishable from the foreground by its spectrum.
    phase : float
        Standing-wave phase in radians, i.e. where the band cuts the wave.
    rng : numpy Generator, optional
        Only used if ``order > 1``, to fill the higher spatial terms.

    Returns
    -------
    cube : array (Nx, Ny, Nz), K
    truth : dict
        ``basis`` (the :class:`SystematicBasis` that spans the ripple) and
        ``g_true`` (the amplitudes of the ripple within it), so a recovery
        test has something exact to compare against. The smooth part is
        deliberately **not** in ``basis``.
    """
    freqs = np.asarray(freqs, dtype=float)
    rng = np.random.default_rng() if rng is None else rng

    basis = groundspill_basis(freqs, shape, period=period, n_harmonics=1,
                              order=order, scan_axis=scan_axis, beta=beta)

    # Spatial weights: constant + a gradient, then whatever is asked for above.
    weights = np.zeros(basis.n_s)
    weights[0] = 1.0
    if basis.n_s > 1:
        weights[1] = gradient
    if basis.n_s > 2:
        weights[2:] = gradient * rng.normal(scale=0.3, size=basis.n_s - 2)

    # cos/sin quadratures carry the phase.
    g_true = np.outer(weights, [np.cos(phase), np.sin(phase)])
    cube = basis.cube(g_true)
    # Scale amplitudes and cube by the SAME factor, so g_true stays the exact
    # answer for the cube that is returned. A recovery test is scored against
    # it, so the two must not drift apart.
    scale = ripple_rms / cube.std()
    cube = cube * scale
    g_true = g_true * scale

    if spill_level:
        smooth = SystematicBasis(
            spatial=basis.spatial,
            spectral=spectral_templates(freqs, period=period, n_harmonics=0,
                                        beta=beta, include_smooth=True),
            shape=basis.shape,
        )
        smooth_cube = smooth.cube(weights[:, None])
        cube = cube + smooth_cube * (spill_level / smooth_cube.std())

    return cube, {'basis': basis, 'g_true': g_true}


# ---------------------------------------------------------------------------
# Spatial patterns that are not tied to the scan direction
# ---------------------------------------------------------------------------

def poly2d_templates(shape, order=1):
    """Low-order 2D polynomial patterns across the map, unit RMS each.

    For a systematic whose spatial structure follows the *beam* rather than
    the scan — polarisation leakage, principally — the scan direction is not
    special, so :func:`scan_templates` is the wrong shape. This gives the
    separable Legendre products up to total degree ``order``: ``order=1`` is
    {1, x, y} and ``order=2`` adds {x^2, xy, y^2}.

    Returns
    -------
    array, shape ``(n_terms, Nx * Ny)`` with
    ``n_terms = (order + 1)(order + 2) / 2``.
    """
    nx, ny = shape[0], shape[1]
    vx = np.polynomial.legendre.legvander(np.linspace(-1, 1, nx), int(order)).T
    vy = np.polynomial.legendre.legvander(np.linspace(-1, 1, ny), int(order)).T

    rows = []
    for i in range(int(order) + 1):
        for j in range(int(order) + 1 - i):
            rows.append(np.outer(vx[i], vy[j]).ravel())

    out = np.array(rows)
    return out / np.sqrt(np.mean(out ** 2, axis=1))[:, None]


# ---------------------------------------------------------------------------
# Polarisation leakage
# ---------------------------------------------------------------------------

#: Speed of light in m MHz, so ``C_M_MHZ / nu_MHz`` is a wavelength in metres.
C_M_MHZ = 299.792458

#: Default Faraday depth, rad m^-2. Deliberately large -- see
#: :func:`faraday_templates` for why anything Galactic is invisible here.
RM_DEFAULT = 1000.0


def lambda_squared(freqs):
    """``lambda^2`` in m^2 for frequencies in MHz."""
    return (C_M_MHZ / np.asarray(freqs, dtype=float)) ** 2


def faraday_templates(freqs, rm=RM_DEFAULT, n_rm=1, rm_step=None,
                      fg_basis=None):
    """Polarisation-leakage templates: quadratures in ``lambda^2``, unit RMS.

    Polarised synchrotron is Faraday-rotated, so what leaks into total
    intensity oscillates as ``cos(2 chi_0 + 2 RM lambda^2)``. As with ground
    spill the two quadratures are carried separately, which makes the
    polarisation angle ``chi_0`` a *linear* parameter; ``RM`` is nonlinear and
    is fixed.

    **On this band, ordinary Galactic RM is invisible.** The band spans
    ``lambda^2 = 0.0859-0.0953 m^2``, a range of 0.0095, so the number of
    cycles is ``RM * 0.0095 / pi``. Measured against the 6-mode Legendre
    foreground basis:

    =====================  ========  ==================
    RM (rad m^-2)          cycles    absorbed by the FG
    =====================  ========  ==================
    10                     0.03      1.000
    100                    0.30      1.000
    300                    0.90      1.000
    500                    1.50      0.976
    1000                   3.01      0.186
    2000                   6.02      0.047
    =====================  ========  ==================

    Typical Galactic Faraday depths are tens of rad m^-2, so leakage from them
    is smooth across 52 MHz and the foreground block absorbs it completely --
    exactly like the smooth part of ground spill, and harmless for the same
    reason. Only high-RM structure, ``RM >~ 500``, is identifiable at all.
    Widening the band is what buys you sensitivity to lower RM.

    The oscillation is periodic in ``lambda^2``, so its local frequency period
    scales as ``nu^3``: it is a chirp, not a pure tone, and the period drifts
    by 17% across this band.

    **On this band that chirp is unresolved, and the distinction is academic.**
    The ``k_parallel`` modes are spaced ``2*pi/Lz = 0.0247 Mpc^-1``, which at
    ``k ~ 0.074`` is 33%. A 17% drift does not resolve: 98.5% of the power sits
    within 10% of the peak, against 99.8% for a fixed-period ripple. At 52 MHz
    leakage is indistinguishable from ground spill in ``k`` alone -- both are
    effectively single modes, and both land wholly in bin 0 of the sampler's
    binning. Telling them apart is what the model is for. On a wider band the
    chirp does resolve, which is one more argument for the 500-channel cut.

    Parameters
    ----------
    freqs : array, MHz
    rm : float
        Faraday depth, rad m^-2.
    n_rm : int
        Number of Faraday components. With ``rm_step`` they are spaced
        ``rm, rm + rm_step, ...`` -- a crude Faraday spectrum.
    rm_step : float, optional
        Spacing between components. Defaults to ``rm / n_rm``.

    Returns
    -------
    array, shape ``(2 * n_rm, n_freq)``
    """
    l2 = lambda_squared(freqs)
    if rm_step is None:
        rm_step = rm / max(int(n_rm), 1)

    rows = []
    for m in range(int(n_rm)):
        phase = 2.0 * (rm + m * rm_step) * l2
        rows.append(np.cos(phase))
        rows.append(np.sin(phase))

    out = np.array(rows)
    # Remove the mean: a constant is in the foreground span by construction,
    # so leaving it in would put a null direction in Ug.
    out = out - out.mean(axis=1)[:, None]
    out = out / np.sqrt(np.mean(out ** 2, axis=1))[:, None]
    return out if fg_basis is None else deflate_foreground(out, fg_basis)


def leakage_basis(freqs, shape, rm=RM_DEFAULT, n_rm=1, rm_step=None, order=1,
                  fg_basis=None):
    """Polarisation-leakage :class:`SystematicBasis`.

    Spatially this uses :func:`poly2d_templates`, not the scan-direction
    polynomial: leakage is set by the beam's polarisation response, which has
    no reason to align with the scan. Default is {1, x, y} x {cos, sin} at one
    Faraday depth — six parameters.
    """
    return SystematicBasis(
        spatial=poly2d_templates(shape, order=order),
        spectral=faraday_templates(freqs, rm=rm, n_rm=n_rm, rm_step=rm_step,
                                   fg_basis=fg_basis),
        shape=tuple(int(n) for n in shape),
    )


# ---------------------------------------------------------------------------
# 1/f noise
# ---------------------------------------------------------------------------

def onef_covariance(n, alpha=1.0, knee_cycles=1.0, drop_dc=True):
    """Covariance of a ``1/f`` process on ``n`` regularly spaced samples.

    Built from the power spectrum ``P(k) = 1 + (knee_cycles / k)^alpha``,
    where ``k`` counts cycles across the whole span. ``knee_cycles = 1`` puts
    the knee at one cycle across the scan: 1/f dominates on scales longer than
    the scan, white noise below.

    ``drop_dc`` removes the ``k = 0`` mode, which diverges and which carries no
    information the sampler can use anyway — a constant offset is degenerate
    with the foreground.
    """
    k = np.arange(n)
    psd = np.zeros(n)
    nz = k > 0
    psd[nz] = 1.0 + (knee_cycles / k[nz]) ** alpha
    if not drop_dc:
        psd[0] = psd[nz][0]
    # Real, symmetric PSD -> stationary covariance by inverse transform.
    acf = np.fft.irfft(np.r_[psd[:n // 2 + 1]], n=n)
    return np.array([np.roll(acf, i) for i in range(n)])


def _kl_modes(cov, n_keep, deflate=None):
    """Top ``n_keep`` Karhunen-Loeve modes of ``cov``, unit RMS, + eigenvalues.

    ``deflate`` is an orthonormal basis to project out first. Passing the
    foreground basis means the retained modes are orthogonal to it by
    construction, so the block carries only the part of the process the
    foreground cannot absorb -- the lesson from ground spill, applied before
    the fact rather than after.
    """
    if deflate is not None:
        P = np.eye(cov.shape[0]) - deflate.T @ deflate
        cov = P @ cov @ P
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    vecs, clusters = _canonical_eigenvectors(vals, vecs)
    n_keep = int(n_keep)
    for c in clusters:
        if c.start < n_keep < c.stop:
            warnings.warn(f'n_keep={n_keep} splits a degenerate group of '
                          f'eigenvectors ({c.start}-{c.stop - 1}); the half '
                          f'kept is fixed by convention, not by the '
                          f'covariance (an even count keeps cos/sin pairs '
                          f'whole)', stacklevel=3)
    vals, vecs = vals[:n_keep], vecs[:, :n_keep].T
    vecs = vecs / np.sqrt(np.mean(vecs ** 2, axis=1))[:, None]
    return vecs, np.maximum(vals, 0.0)


def _canonical_eigenvectors(vals, vecs, rtol=1e-9):
    """Remove the arbitrariness ``eigh`` leaves in its eigenvectors.

    ``vals`` sorted descending, ``vecs`` columns to match. A stationary
    (circulant) covariance has exactly degenerate cos/sin pairs, and
    ``eigh`` returns any rotation within each pair -- which one depends on
    the BLAS build and threading, so a basis rebuilt in another process
    need not match the one a chain was sampled in (docs/STATUS.md: a
    reloaded mock's 1/f basis did not reproduce its own cube). Each group of
    equal eigenvalues is replaced by a basis fixed by its span alone: a
    seeded reference projected onto the span, then QR with a positive
    diagonal. Single vectors just get a fixed sign.

    Returns ``(vecs, clusters)``; ``clusters`` are slices of the groups.
    """
    n = len(vals)
    scale = max(np.abs(vals).max(), 1e-300)
    clusters, start = [], 0
    for i in range(1, n + 1):
        if i == n or abs(vals[i] - vals[start]) > rtol * scale:
            clusters.append(slice(start, i))
            start = i
    ref = np.random.default_rng(20261215).normal(size=(vecs.shape[0], n))
    out = vecs.copy()
    for c in clusters:
        V = vecs[:, c]
        R = ref[:, c]
        q, r = np.linalg.qr(V @ (V.T @ R))
        out[:, c] = q * np.sign(np.diag(r))[None, :]
    return out, [c for c in clusters if c.stop - c.start > 1]


def onef_basis(freqs, shape, alpha=1.0, beta=1.0, knee_cycles=1.0,
               n_scan=2, n_spec=2, scan_axis=0, fg_basis=None):
    """A ``1/f`` :class:`SystematicBasis`, from a truncated KL decomposition.

    1/f is a stochastic process, not a fixed template, so it does not have a
    natural low-rank basis the way a standing wave does. What it does have is
    a covariance, and the leading Karhunen-Loeve modes of that covariance are
    the directions carrying most of its variance. Truncating there gives a
    basis in exactly the form this module already uses -- **and it gives ``G``
    a real derivation for once**, since the eigenvalues are the prior
    variances rather than a guess (compare ground spill, where ``G`` has to
    come from instrument characterisation).

    The process is taken separable, ``C = C_scan (x) C_freq``: 1/f in time
    along the scan direction with index ``alpha``, and correlated across
    frequency with index ``beta``.

    **The common mode is excluded.** A gain fluctuation that moves every
    channel together is constant in frequency and therefore inside the
    foreground span to machine precision -- the same statement as for smooth
    ground spill. Passing ``fg_basis`` deflates it, and anything else the
    foreground can absorb, out of the frequency covariance before the modes
    are taken.

    Parameters
    ----------
    freqs : array, MHz. Used only for its length.
    shape : tuple (Nx, Ny, Nz)
    alpha : float
        1/f index along the scan.
    beta : float
        Index of the correlation across frequency. Larger means smoother in
        frequency, hence more of it inside the foreground span.
    knee_cycles : float
        Knee position, in cycles across the scan.
    n_scan, n_spec : int
        KL modes kept in each direction. The basis has ``n_scan * n_spec``
        parameters.
    scan_axis : {0, 1}
    fg_basis : array (n_modes, n_freq), optional
        Orthonormal foreground basis to deflate out of the frequency
        covariance. **Strongly recommended.**

    Returns
    -------
    basis : SystematicBasis
    prior_var : array, shape ``(n_scan, n_spec)``
        Relative prior variances from the KL eigenvalues, normalised to sum to
        1. Scale by the expected total variance to get ``G``.
    """
    if scan_axis not in (0, 1):
        raise ValueError(f'scan_axis must be 0 or 1, got {scan_axis}')
    nx, ny, nz = shape
    n_along = (nx, ny)[scan_axis]

    scan_vecs, scan_vals = _kl_modes(
        onef_covariance(n_along, alpha=alpha, knee_cycles=knee_cycles), n_scan)
    spec_vecs, spec_vals = _kl_modes(
        onef_covariance(nz, alpha=beta, knee_cycles=knee_cycles), n_spec,
        deflate=fg_basis)

    # Lift the 1D scan modes onto the 2D map: constant across the other axis,
    # because the process varies with time and time maps onto the scan.
    rows = []
    for vec in scan_vecs:
        pattern = (np.repeat(vec[:, None], ny, axis=1) if scan_axis == 0
                   else np.repeat(vec[None, :], nx, axis=0))
        rows.append(pattern.ravel())
    spatial = np.array(rows)
    spatial = spatial / np.sqrt(np.mean(spatial ** 2, axis=1))[:, None]

    basis = SystematicBasis(spatial=spatial, spectral=spec_vecs,
                            shape=tuple(int(n) for n in shape))
    prior_var = np.outer(scan_vals, spec_vals)
    total = prior_var.sum()
    return basis, prior_var / (total if total > 0 else 1.0)


# ---------------------------------------------------------------------------
# Injection, for any basis
# ---------------------------------------------------------------------------

def best_fit_amplitudes(basis, cube):
    """Least-squares amplitudes of ``cube`` within ``basis``.

    For a systematic that is not exactly representable in the basis -- a 1/f
    realisation, say -- this is the best the block could possibly do. Scoring
    recovery against the injected *process* instead would charge the sampler
    for the truncation, which is a modelling choice, not a sampling failure.
    """
    rhs = basis.adjoint(np.asarray(cube).ravel()).ravel()
    return np.linalg.solve(basis.gram(), rhs).reshape(basis.g_shape)


def realise(basis, prior_var, rms, rng=None):
    """Draw a random cube from ``basis`` with the given relative variances.

    Used to inject a 1/f realisation: the amplitudes are drawn from the KL
    eigenvalues rather than set by hand, so the injected field has the
    covariance the model claims it has.

    Returns ``(cube, g_true)``, scaled so the cube has RMS ``rms``.
    """
    rng = np.random.default_rng() if rng is None else rng
    g = rng.normal(size=basis.g_shape) * np.sqrt(
        np.asarray(prior_var).reshape(basis.g_shape))
    cube = basis.cube(g)
    scale = rms / cube.std()
    return cube * scale, g * scale


# ---------------------------------------------------------------------------
# Multiplicative gain
# ---------------------------------------------------------------------------

class ModulatedBasis:
    """A systematic that multiplies a reference cube: ``Ug g = ref * (U g)``.

    A gain error ``gamma(x, nu)`` turns the sky the receiver sees into
    ``(1 + gamma) T``. To first order the contaminant is ``gamma * T``, which
    is linear in ``gamma`` once ``T`` is fixed. ``base`` spans ``gamma`` --
    the same separable scan x spectrum structure as the additive blocks --
    and ``ref`` is ``T``. The amplitudes are fractional gain errors, not K.

    ``ref`` is not known exactly in a fit. The data are foreground-dominated
    to ~1e-3, so their per-pixel projection onto the foreground basis is a
    good stand-in; the error that leaves is ``gamma`` times the HI and noise,
    second order.

    Attributes
    ----------
    base : SystematicBasis
        Spans ``gamma``; dimensionless.
    ref : array, length Nx*Ny*Nz
        The cube ``gamma`` multiplies, K.
    """

    def __init__(self, base, ref):
        self.base = base
        self.shape = tuple(base.shape)
        self.ref = np.asarray(ref, dtype=float).ravel()
        if self.ref.size != int(np.prod(self.shape)):
            raise ValueError(f'ref has {self.ref.size} voxels, basis grid is '
                             f'{self.shape}')

    @property
    def n_s(self):
        return self.base.n_s

    @property
    def n_t(self):
        return self.base.n_t

    @property
    def g_shape(self):
        return self.base.g_shape

    @property
    def n_params(self):
        return self.base.n_params

    def apply(self, g):
        return self.ref * self.base.apply(g)

    def adjoint(self, y):
        return self.base.adjoint(self.ref * np.asarray(y).ravel())

    def gram(self):
        cols = [np.asarray(self.adjoint(self.apply(e))).ravel()
                for e in np.eye(self.n_params)]
        return np.array(cols).T

    def cube(self, g):
        return self.apply(g).reshape(self.shape)


def gain_reference(data_cube, fg_basis):
    """A reference sky for :class:`ModulatedBasis`, from the data alone.

    The per-pixel least-squares fit of the data's unflagged channels with
    the (orthonormal) foreground basis: the beamed foreground plus whatever
    of the HI, noise and systematics is smooth in frequency. Flagged voxels
    (exactly zero) are left out of the fit and stay zero in the result, so
    the template is zero wherever the data carry no weight.

    A pixel with no flagged channels gets the plain projection
    ``d E^T E``. Projecting a partly flagged pixel that way would fit the
    zeros as data and pull the reference down (by ~5% with 5% of channels
    flagged), and with it the gain template; a weighted fit avoids that. A
    pixel with fewer unflagged channels than basis modes gets the
    minimum-norm fit (pseudo-inverse).
    """
    d = np.asarray(data_cube, dtype=float)
    d2 = d.reshape(-1, d.shape[-1])
    E = np.asarray(fg_basis, dtype=float)
    w = d2 != 0
    coef = d2 @ E.T                           # exact where nothing is flagged
    part = np.flatnonzero(~w.all(axis=1) & w.any(axis=1))
    if part.size:
        wp = w[part].astype(float)
        G = np.einsum('az,pz,bz->pab', E, wp, E)
        coef[part] = np.einsum('pab,pb->pa', np.linalg.pinv(G, hermitian=True),
                               (wp * d2[part]) @ E.T)
    return np.where(w, coef @ E, 0.0).reshape(d.shape)


def deflate_per_pixel(basis, fg_basis):
    """``basis`` with the foreground span projected out of every pixel.

    :func:`deflate_foreground` projects separable *spectral* templates; a
    :class:`ModulatedBasis` is not separable (each pixel's spectrum is
    ``T(x, nu)`` times a template), so this projects each template cube
    pixel by pixel instead. The part removed is exactly what ``Uf f`` can
    fit without a beam, so ``f`` takes it and amplitudes keep their meaning
    -- as for :func:`beam_project`. Returns a :class:`TemplateBasis`.
    """
    fg_basis = np.asarray(fg_basis, dtype=float)
    nz = basis.shape[2]
    out = []
    for e in np.eye(basis.n_params):
        t = np.asarray(basis.apply(e)).reshape(-1, nz)
        t = t - (t @ fg_basis.T) @ fg_basis
        out.append(t.ravel())
    return TemplateBasis(templates=np.array(out), shape=tuple(basis.shape),
                         g_shape=tuple(basis.g_shape))


def gain_basis(freqs, shape, ref, alpha=1.0, beta=1.0, knee_cycles=1.0,
               n_scan=2, n_spec=2, scan_axis=0):
    """A multiplicative-gain :class:`ModulatedBasis` and its prior shape.

    ``gamma`` is a 1/f process, separable in time (the scan) and frequency
    (the bandpass), truncated to its leading KL modes exactly as
    :func:`onef_basis` does -- but **not** deflated: the foreground span
    has to be removed from ``gamma * T``, not from ``gamma``. Use
    :func:`deflate_per_pixel` (no beam) or :func:`beam_project` (beam) on
    the result for that.

    The receiver-temperature part of a gain fluctuation, ``gamma * T_rx``,
    is additive and spatially uniform up to ``gamma``: that is the additive
    1/f block. This block is the sky part.

    Returns
    -------
    basis : ModulatedBasis
    prior_var : array ``(n_scan, n_spec)``, relative, summing to 1.
    """
    base, prior_var = onef_basis(freqs, shape, alpha=alpha, beta=beta,
                                 knee_cycles=knee_cycles, n_scan=n_scan,
                                 n_spec=n_spec, scan_axis=scan_axis,
                                 fg_basis=None)
    return ModulatedBasis(base, ref), prior_var


# ---------------------------------------------------------------------------
# Atmosphere
# ---------------------------------------------------------------------------

#: Zenith brightness temperature of the atmosphere near 1 GHz, K -- the dry
#: (oxygen) continuum dominates; ~2 K is the usual figure for L band.
T_ATM_ZENITH = 2.0

#: Elevations of the observing sessions in the default mock, deg. MeerKLASS
#: scans at fixed elevation; ~41.5 deg is typical, and some blocks were
#: taken lower (the 32 deg rising blocks of the box13 maps).
ATM_ELEVATIONS = (41.5, 32.0, 41.5)


def airmass(elevation_deg):
    """Plane-parallel airmass, ``1 / sin(el)``."""
    return 1.0 / np.sin(np.radians(np.asarray(elevation_deg, dtype=float)))


def session_fractions(shape, n_sessions=3, overlap=0.15, edge=1.5,
                      scan_axis=0):
    """The fraction of each map pixel's data taken in each session.

    A session at fixed elevation covers a strip of the map across the scan
    direction; sessions at different elevations cover different, overlapping
    strips. A pixel's atmosphere is the hit-weighted mean over the sessions
    that saw it, so these fractions are the spatial templates.

    Parameters
    ----------
    shape : tuple (Nx, Ny, Nz)
    n_sessions : int
    overlap : float
        Overlap between neighbouring strips, as a fraction of a strip.
    edge : float
        Softness of the strip edges, pixels.
    scan_axis : {0, 1}
        Strips run along this axis and are stacked across the other.

    Returns
    -------
    array ``(n_sessions, Nx * Ny)``; columns sum to 1.
    """
    nx, ny = shape[0], shape[1]
    n_across = (ny, nx)[scan_axis]
    width = n_across / n_sessions
    pos = np.arange(n_across) + 0.5
    hits = []
    for s in range(n_sessions):
        lo = s * width - overlap * width
        hi = (s + 1) * width + overlap * width
        if s == 0:
            lo = -np.inf
        if s == n_sessions - 1:
            hi = np.inf
        hits.append(0.5 * (np.tanh((pos - lo) / edge)
                           - np.tanh((pos - hi) / edge)))
    hits = np.array(hits)
    frac = hits / hits.sum(axis=0)
    rows = []
    for f in frac:
        rows.append((np.repeat(f[None, :], nx, axis=0) if scan_axis == 0
                     else np.repeat(f[:, None], ny, axis=1)).ravel())
    return np.array(rows)


def atmosphere_spectrum(freqs, index=0.0, nu_ref=None):
    """``(nu / nu_ref)^index``, equal to 1 at ``nu_ref`` (default: band centre).

    The dry continuum is smooth over any band this sampler sees; the index
    only matters in that it keeps the template inside the foreground span.
    """
    freqs = np.asarray(freqs, dtype=float)
    nu_ref = float(np.mean(freqs)) if nu_ref is None else float(nu_ref)
    return (freqs / nu_ref) ** index


def atmosphere_basis(freqs, shape, n_sessions=3, order=1, index=0.0,
                     overlap=0.15, edge=1.5, scan_axis=0):
    """Atmospheric emission as a :class:`SystematicBasis`.

    Spatially: each session's strip (:func:`session_fractions`) times a
    Legendre polynomial along the scan up to ``order`` -- the session's mean
    airmass, then a slow drift with time (weather). Spectrally: one smooth
    template, :func:`atmosphere_spectrum`, unit RMS. ``n_sessions * (order +
    1)`` amplitudes, in K.

    **Only useful with a beam.** The spectrum is smooth, so without a beam
    the foreground block absorbs the whole term pixel by pixel. With one,
    the atmosphere -- like the smooth ground spill -- is not beamed and
    ``B Uf f`` cannot fit its sharp session edges.
    """
    frac = session_fractions(shape, n_sessions=n_sessions, overlap=overlap,
                             edge=edge, scan_axis=scan_axis)
    scan = scan_templates(shape, order=order, scan_axis=scan_axis)
    spatial = np.array([f * p for f in frac for p in scan])
    spatial = spatial / np.sqrt(np.mean(spatial ** 2, axis=1))[:, None]
    spec = atmosphere_spectrum(freqs, index=index)[None, :]
    spec = spec / np.sqrt(np.mean(spec ** 2))
    return SystematicBasis(spatial=spatial, spectral=spec,
                           shape=tuple(int(n) for n in shape))


def atmosphere_cube(freqs, shape, t_zenith=T_ATM_ZENITH,
                    elevations=ATM_ELEVATIONS, rms=1e-2, order=1, index=0.0,
                    overlap=0.15, edge=1.5, scan_axis=0, rng=None):
    """An atmospheric emission cube, in K, for injection.

    Each session contributes ``t_zenith * airmass(el)`` times
    :func:`atmosphere_spectrum`, plus a weather drift along the scan (a
    random Legendre series of degree 1..``order`` with RMS ``rms`` K),
    weighted by the session's share of each pixel.

    Returns ``(cube, basis, g_true)``; the cube lies in ``basis`` exactly.
    """
    rng = np.random.default_rng() if rng is None else rng
    elevations = np.atleast_1d(np.asarray(elevations, dtype=float))
    n_sessions = len(elevations)
    nx, ny, nz = shape
    frac = session_fractions(shape, n_sessions=n_sessions, overlap=overlap,
                             edge=edge, scan_axis=scan_axis)
    n_along = (nx, ny)[scan_axis]
    vander = np.polynomial.legendre.legvander(
        np.linspace(-1, 1, n_along), int(order)).T
    level = np.zeros(nx * ny)
    for f, el in zip(frac, elevations):
        drift = np.zeros(n_along)
        if order > 0:
            c = rng.normal(size=order)
            drift = c @ vander[1:]
            drift *= rms / max(drift.std(), 1e-30)
        drift2 = (np.repeat(drift[:, None], ny, axis=1) if scan_axis == 0
                  else np.repeat(drift[None, :], nx, axis=0)).ravel()
        level += f * (t_zenith * airmass(el) + drift2)
    cube = np.outer(level, atmosphere_spectrum(freqs, index=index))
    cube = cube.reshape(shape)
    basis = atmosphere_basis(freqs, shape, n_sessions=n_sessions, order=order,
                             index=index, overlap=overlap, edge=edge,
                             scan_axis=scan_axis)
    return cube, basis, best_fit_amplitudes(basis, cube)
