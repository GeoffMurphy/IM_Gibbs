# IM_Gibbs

Bayesian component separation and power spectrum estimation for 21cm intensity
mapping data cubes.

Gibbs sampling with Gaussian Constrained Realisations, jointly inferring the
21cm signal `s`, the foreground amplitudes `f`, the signal covariance `S` (the
power spectrum), and the foreground covariance `F`. Each iteration draws

```
(s, f) | S, F, d     — one preconditioned LGMRES solve of A x = b
S      | s           — inverse-gamma, per radial k-bin
F      | f           — inverse-Wishart
```

Optionally a fourth component `g`, an instrumental systematic on a fixed
low-rank basis with a fixed prior, sampled in the same solve:
`(s, f, g) | S, F, d`. See [Systematics](#systematics).

Optionally a chromatic primary beam `B` on the sky (signal and foreground, not
the systematic): `d = w (B Us s + B Uf f + Ug g) + n`. See [Beam](#beam).

Foregrounds are marginalised over rather than projected out. Measured against a
PCA clean on the same mock, k-bins, estimator and truth (no beam), the sampler retains
substantially more signal at intermediate k — 0.86 against 0.46 at
k = 0.37 Mpc⁻¹, 0.99 against 0.71 at k = 0.87 — so that loss does not have to
be corrected for after the fact. **At the lowest bin the two are equivalent**
(0.13 against 0.16): both lose ~85%. That is because the foreground prior is
centred on the data's own projection and its variance is sampled about that
centre, so it collapses and pins the foreground to the data, which at the
lowest k amounts to a projection. Centring it on zero instead
(`--f-prior-mean zero`) leaks foreground into the signal there. See
`docs/STATUS.md`, "The beam in the MODEL", finding 4.

Everything runs on **mock observations generated in the repository**
(`imgibbs.mock`): FastBox H I and foregrounds, ground spill, 1/f and
polarisation leakage from the equations in `imgibbs.systematics`, a chromatic
beam and radiometer noise, on a drift-scan footprint. The grid is the MeerKAT
L band at 970.9–1023.0 MHz — a non-cubic (70, 45, 250) box with strongly
anisotropic voxels (~8.6 x 8.6 x 1.0 Mpc). Nothing has to be downloaded.
Earlier work used a cubic 72³ slice.

> **Looking for the paper?** The example notebook and cubic-grid sampler behind
> [Murphy et al. (2026)](https://scixplorer.org/abs/2026MNRAS.551g1503M/abstract) are
> tagged [`v1-paper`](../../tree/v1-paper). This branch has moved on
> considerably.

---

## Install

```bash
git clone https://github.com/GeoffMurphy/IM_Gibbs.git
cd IM_Gibbs
pip install -e .
```

`pip install -e .` pulls in FastBox, which generates the H I and foreground
mocks. For the notebooks, `pip install -e ".[notebooks]"`.

### FastBox

That is a fork of [philbull/FastBox](https://github.com/philbull/FastBox),
currently identical to upstream `main` (`883677f`). The fork exists as a pin,
not a patch: the simulated P(k) is the truth curve the sampler output is
compared against, so an upstream change should be something you adopt
deliberately rather than pick up on the next `pip install`. Sync it when you
want to.

Upstream added non-cubic grid support in 2026 — `nsamp` takes an `int` or a
3-tuple — along with `indexing='ij'` fixes in `filters.py` and a `meerklass.py`
module. Verified against this repository: the generation pipeline runs
end-to-end and `HITracer.signal_amplitude()` reproduces the recorded
`Tb_mK = 0.15048796349807` bit for bit.

The sampler itself (`imgibbs.run_chain`) does not import FastBox; everything
that builds a mock does.

---

## Mock data

```python
from imgibbs import make_mock

mock = make_mock(seed=0, beam_fwhm=1.5, systematic='all')
mock.cube        # what the sampler sees, K; flagged voxels exactly 0
mock.hi          # the answer
print(mock.summary())
```

| term | from |
|---|---|
| H I: lognormal density, H I bias, linear RSD | `fastbox.tracers.generate_hi_mock` |
| foreground: synchrotron + point sources, Santos et al. (2005) angular spectra, a power law per pixel with a varying index, plus the CMB | `fastbox.foregrounds.ForegroundModel` |
| beam: Gaussian, FWHM ∝ 1/ν | `imgibbs.gaussian_beam` |
| systematics: ground spill, 1/f, polarisation leakage, atmospheric emission, a multiplicative gain error, or any combination (`'all'` is the first three) | `imgibbs.systematics` |
| noise: `T_sys / sqrt(dnu dt)`, 16 K, 1000 s | — |
| footprint: a tilted drift-scan band, ~63% of the map | `imgibbs.drift_footprint` |

Each term has its own seed, spawned from one master seed, and each
systematic its own stream within that, so switching any of them off leaves
the rest untouched. With several systematics `mock.sys_basis` is a
`CompositeBasis`; its `overlap()` says which of them the data can tell apart.
On this band ground spill and leakage at RM 1000 cannot be told apart (they
overlap at 0.99), so only their sum is measurable. FastBox draws
from NumPy's global generator; a mock saves and restores it, so building one
never moves a chain's random stream. `Mock.save` / `load_mock` round-trip it.

The signal covariance starts at the *expected* H I power — the mean of
independent realisations — not the power of the realisation in the data
(`imgibbs.expected_hi_power`). It is built on the run's own k-bins, so it
cannot be attached to the wrong wavenumbers.

To sample a cube of your own, `run_gibbs.py --data cube.npy`: K, flagged voxels
exactly zero, frequency last, starting at L-band channel 550 (`imgibbs.grid`).

---

## Quickstart

```bash
# The whole analysis: mock, sampling, results, and PCA + transfer function
jupyter lab notebooks/1_end_to_end.ipynb

# The same chain as a batch job (writes the mock beside the traces)
python scripts/run_gibbs.py 6 --n-samples 2000 --seed 1 --out outputs/end_to_end \
    --mock-beam-fwhm 1.5 --mock-systematic all \
    --beam-fwhm 1.5 --groundspill --onef --leakage
sbatch scripts/submit_gibbs.sh 6 --n-samples 2000

# The systematics blocks, one at a time
jupyter lab notebooks/2_systematics.ipynb
```

`--mock-*` options describe the data; `--beam-*`, `--groundspill`, `--onef`
and `--leakage` describe the model. One sample takes ~4 s on this grid without a beam and ~10 s with
one; the notebook's default 300 samples is about an hour.

---

## Systematics

Three are implemented: **ground spill**, **1/f noise** and **polarisation
leakage**. All three reuse the same block, so adding another is a matter of
supplying templates rather than touching the sampler.

```bash
python scripts/systematics_injection.py --systematic onef --arm on
sbatch scripts/submit_systematics.sh leakage on --rm 1000     # on a cluster
```

A single lesson runs through all three: **whatever is smooth in frequency is
already inside the foreground block's span and cannot be separated from it —
and does not need to be.** The smooth part of ground spill, the 1/f common
mode, and polarisation leakage at ordinary Galactic Faraday depths are all
absorbed to machine precision. What is left is the identifiable part, and it
is usually a smaller and more structured thing than the systematic as a whole.

An instrumental systematic can be sampled as a fourth block,
`d = w * (Us s + Uf f + Ug g) + n`, where `Ug` is a fixed low-rank basis and
`g` a short vector of amplitudes. Ground spill, 1/f, leakage, atmosphere and
a multiplicative gain are implemented, alone or together
(`imgibbs.CompositeBasis` stacks them into one `g`):

```bash
python scripts/run_gibbs.py 6 --mock-systematic groundspill --groundspill --gs-period 17.5
python scripts/run_gibbs.py 6 --mock-systematic all --groundspill --onef --leakage
python scripts/run_gibbs.py 6 --mock-beam-fwhm 1.5 --beam-fwhm 1.5 \
    --mock-systematic atmosphere,gain --atmosphere --gain
```

The atmosphere (`imgibbs.atmosphere_basis`) is ~2 K x airmass, smooth in
frequency and not beamed, with a different level in each observing session
(strips across the scan). Without a beam the foreground block absorbs it, so
`--atmosphere` needs one. The gain block (`imgibbs.ModulatedBasis`) is a
fractional gain error `gamma` -- 1/f in scan and frequency -- times a
reference sky, by default the data's own per-pixel foreground projection.
On the mock sky, which is a 3.6 K monopole with only ~10 mK of spatial
structure, it is degenerate with the additive 1/f block (overlap 0.999):
`gamma x T` is then `gamma x constant`. The two only separate on a sky with
real spatial structure.

Two measured facts shape the whole thing, and both are worth knowing before
using it.

**The smooth part of ground spill is invisible, and harmlessly so.** The
foreground block has per-pixel free amplitudes on `n_modes` smooth frequency
modes, so a smooth spillover envelope lies inside its span to machine precision
at any `n_modes`. Inject 0.5 K of it — 600x the H I rms — and nothing moves.
**Not under a beam.** Spill is far-sidelobe pickup, so it is not convolved
with the main beam, but the beamed foreground model is `B Uf f`, which cannot
fit an unbeamed smooth term: the same 0.5 K put 22x the H I power into the
lowest bin. So with a beam the ground-spill block also carries one unbeamed
smooth template per spatial term (`--gs-smooth`, on by default when a beam is
modelled, with its own wide prior `--gs-smooth-prior`). That template is nearly
degenerate with `B Uf f` and `B Us s`, which stalls the joint solve. So with a
beam the block is integrated out of the linear solve and its amplitudes are
drawn afterwards, exactly (`--gs-solve marginal`, also the default with a beam).
On an L-band known-answer test this brings bin 0 from 22x back to 0.99 ± 0.16,
the same as without spill (`docs/STATUS.md`, finding 9 of "The beam in the
MODEL").

**The standing-wave ripple is the part that matters.** It is a single
`k_parallel` mode at `k = 2*pi*B/(Lz*P)`, so all of its power lands in one
k-bin rather than spreading. On this grid a 10–20 MHz period puts it at
k = 0.064–0.129 Mpc⁻¹, against bin centres `[0.068, 0.160, ...]` — the lowest
signal bins. A 6-mode foreground clean absorbs only 18% of a 17.5 MHz ripple;
20 modes absorbs it all, but `docs/STATUS.md` records that 20 modes removes the
21cm signal too, so that is not a fix.

The model is deliberately tight — four parameters by default (constant +
scan-direction gradient, times cos + sin at one period) with a fixed prior `G`.
Per-pixel amplitudes would just be more foreground modes. `G` is a prior rather
than a sampled covariance because `g` is a single short vector, unlike `F`,
which has `Npix` amplitude vectors behind it.

On real data you cannot distinguish a systematic that was removed from one that
was never there, so the thing to run first is the injection test:

```bash
python scripts/systematics_injection.py --arm off --n-samples 120
python scripts/systematics_injection.py --arm on  --n-samples 120
python scripts/systematics_injection.py --summarise
```

It builds a synthetic cube — FastBox H I and foreground, ground spill, noise —
on the live grid and samples it twice with
identical seeds, differing only in whether the block is on. The block can only
recover the part of the ripple the foreground does not already take; both
scripts print that ceiling before they start.

`notebooks/2_systematics.ipynb` shows the structure of the block — the
templates, the separability, and what a 6-mode clean leaves behind — without
running the sampler.

`sys_basis=None` is the default throughout, so the three-block sampler is
unchanged.

### Beam

```bash
python scripts/run_gibbs.py 6 --beam-fwhm 1.5 --beam-index 1
```

convolves the signal and foreground, not the systematic, with a chromatic
Gaussian beam, channel by channel (`imgibbs/beam.py`). `S` is then the power
spectrum of the unconvolved sky. With no beam option the sampler is
unchanged.

**Choosing the beam.** No beam model is distributed here; for real data,
use the measured beam for your band (see the warning below):

| option | beam |
|---|---|
| *(none)* | no beam |
| `--beam-fwhm DEG [--beam-index N] [--beam-nu-ref MHz]` | Gaussian, `FWHM(nu) = DEG (nu_ref/nu)^N` — for mocks made with the same Gaussian |
| `--beam-table FILE` | a measured beam, in any of three layouts, detected automatically: |
| | a radial table `B(\|k_perp\|, nu)` (`.npz`: `k`, `freq_MHz`, `transfer`) |
| | a transfer already on this map's grid (`.npz`: `beam` of shape `(Nx, Ny, n_freq)`, optional `freqs`) — any point-symmetric beam, including elliptical ones |
| | a pickle of azimuthally averaged power profiles (`freq`, `th`, `P_v_th`, `P_h_th`) |
| `--beam-width-scale X` | with either of the above: stretch the beam by `X` in angle (tests only) |

`scripts/build_beam_table.py` reduces a full Jones beam model (several GB)
or a profile pickle to a radial table. `scripts/build_beam_grid.py`
transforms a 2D Jones pattern onto the grid, keeping its ellipticity.

Three things change with a beam, and all are on by default:

- **The `S` step is collapsed.** `S` is drawn from the Fourier modes the beam
  leaves visible (`--beam-threshold`), and the rest are marginalised. Valid,
  but the injection test shows no measurable benefit so far.
- **The foreground block of the preconditioner is exact.** With the real
  mask it covers the stiff low-order modes (`--fg-dense-modes`), at about
  1.4 GB of memory. Without it LGMRES does not converge in useful time.
- **The foreground prior is centred on zero** (`--f-prior-mean auto`), not
  on the data's projection, which is already beamed and would be beamed
  twice by the model. The beamless default is unchanged.

A beamed sample takes ~9 s on a laptop. A smooth Gaussian leaks almost no
foreground, but a measured MeerKAT beam's spectral ripple pushed ~0.4 mK
(about half the HI rms) outside the foreground basis at the 17.4 MHz
standing-wave period, and leaving the beam out of the model put that into the
lowest k-bin.

**Do not model a real MeerKAT beam with a Gaussian.** On a mock made with a
measured MeerKAT beam, a Gaussian model beam, even one matched to the
measured FWHM and chromatic index, put 114x the true power into the lowest
k-bin and 5x into the next. Leaving the beam out entirely gave 15x. The
Gaussian examples here are for mocks made with the same Gaussian. On real
data the model needs the beam's spectral structure, from a measured
`--beam-table` for the right band. Getting its width 2% wrong did no
measurable harm, but a measured beam from the wrong band (UHF on an L-band
mock) still gave 4x in the lowest bin. `scripts/beam_injection.py` and
`submit_beam_injection.sh` run the known-answer test. **Caveat:** `S` starts
at the expected H I power, which is within cosmic variance of the truth, so a
chain that never moves still looks right; start with `--S-start-scale` (e.g.
0.1 and 10) and trust only the bins where both ends converge. (Before 2026-11
it started at the power of the injected realisation itself.) On the injection mock that
is bins 0–3 without a beam and bins 0–2 with one; the top bin is prior in
both. See `docs/STATUS.md`, "The beam in the MODEL".

### Disk

`x_sample` traces are ~6.5 MB each, so a 500-sample chain is ~3.3 GB;
`--save-x-every 0` skips them (the posterior-mean maps are written anyway). `S` is
piecewise-constant over the k-bins, so `Pk_trace` plus the bin metadata
reconstructs it exactly — writing the full cube each iteration costs another
~6 MB per sample for no extra information, and is now opt-in behind `--save-S`.
`outputs/` is gitignored.

### Several dishes

`imgibbs.multidish` fits several dishes jointly: one H I sky and one
foreground, each dish with its own beam, mask, noise and systematics (the
per-dish amplitudes integrated out of the solve, so its size does not grow
with the dish count). `run_multidish.py` runs it on a multi-dish mock, or
the same mock as one averaged map for comparison:

```bash
python scripts/run_multidish.py 6 --n-dish 8 --n-samples 2000 \
    --mock-systematic groundspill,onef,leakage,gain --out outputs/md8
python scripts/run_multidish.py 6 --n-dish 8 --fit average ...   # the baseline
sbatch scripts/submit_multidish.sh        # the arms, as a Slurm array
python scripts/multidish_summary.py outputs/multidish
```

Give BLAS one thread and the FFTs the cores (`OPENBLAS_NUM_THREADS=1`,
`IMGIBBS_FFT_WORKERS`); the submit script does. Systematics can also be
shared by the whole array (`--shared-systematic`). The atmosphere is not
modelled: selfcal removes it. See `docs/STATUS.md`, "multi-dish joint fit".

---

## Layout

```
imgibbs/
  mock.py           mock observations: H I, foreground, beam, systematic, noise
  sampler.py        the Gibbs chain, shared by run_gibbs.py and the notebooks
  grid.py           channels + pixels -> frequencies, redshifts, box_dims
  kbins.py          radial k-binning and the P(k) estimator
  linear_system.py  A, b, and the block-diagonal preconditioner
  covariance.py     the inverse-gamma and inverse-Wishart draws
  systematics.py    instrumental systematics: the ground-spill block
  beam.py           chromatic primary beam B on the sky, Gaussian or measured
  multidish.py      the joint fit of several dishes, and its mock
  _fft.py           multi-threaded FFTs (scipy.fft workers)
  data.py           where optional inputs of your own go
notebooks/
  1_end_to_end.ipynb        mock -> sampling -> results, against PCA + T(k)
  2_systematics.ipynb       structure of the three systematics
scripts/
  run_gibbs.py              the end-to-end chain without the plots
  systematics_injection.py  systematics injection test, known answer
  systematics_report.py     tables and figures from a finished injection run
  pca_benchmark.py          PCA + transfer function, on the sampler's k-bins
  build_beam_table.py       tabulate a primary-beam model for --beam-table
  beam_injection.py         beam known-answer test: mocks and summary
  fg_precond_spectrum.py    preconditioner spectra on a sub-box of the mask
  submit_beam_injection.sh  SLURM wrapper, one job per beam arm
  submit_gibbs.sh           SLURM wrapper
  run_multidish.py          joint fit of several dishes (or their averaged map)
  submit_multidish.sh       SLURM array, one task per multi-dish arm
  multidish_summary.py      P(k), R-hat and g recovery across the arms
  submit_systematics.sh     SLURM wrapper, one job per arm
tests/              regression tests on the geometry, binning, systematics and beam
docs/STATUS.md      what is settled, what is open, what is known to be wrong
```

### Why the geometry lives in one module

`S` is a per-voxel array indexed by k-bins derived from `box_dims`. If the
code that *builds* `S` and the code that *consumes* it disagree about the
grid, the signal prior is silently attached to the wrong wavenumbers and the
sampler produces plausible-looking nonsense with no error anywhere.

The mocks, the notebooks and the scripts therefore all derive the geometry
from `imgibbs.grid` (`mock_grid(shape)`), and `S` is built in the run, on the
run's own k-bins. `tests/` pins the geometry and the binning to the values
every result in `docs/STATUS.md` was measured on.

---

## Status

`docs/STATUS.md` is the working record: the grid and its justification, the
k-binning rationale, and the open issues — the inpainting operating ~200x
outside its design case, the suspected `S` feedback loop, and the light-cone
approximation in `box_dims`. Results recorded before 2026-11 were measured on
mocks built around the MeerKLASS 2021 footprint and a Legendre projection of
its foreground; the switch to fully generated mocks is described there.

Read it before trusting a number out of this repository.

---

## Citation

If you use this code, please cite [Murphy et al. (2026)](https://scixplorer.org/abs/2026MNRAS.551g1503M/abstract).

## Licence

MIT — see [LICENSE](LICENSE). FastBox is a separate project with its own terms.
