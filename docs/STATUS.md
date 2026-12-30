# Status

The working record for this repository: what the current configuration is, why
it is that way, and what is still wrong with it. Read this before trusting a
number out of here.

Last substantive update: 2026-12-30 (multi-dish runs on ilifu: the joint
fit against the averaged map; changelog entry of that date).

> **Since 2026-11-05 nothing here reads observational data.** Every notebook,
> script and test runs on mocks built by `imgibbs.mock` — FastBox H I and
> foregrounds, the systematics equations, a Gaussian beam, radiometer noise,
> a parametric drift-scan footprint — and `S` starts at the *expected* H I
> power on the run's own k-bins. See the changelog entry of that date.
> Results recorded before it were measured on mocks built around the
> MeerKLASS 2021 footprint, with the 6-mode Legendre projection of the real
> sky as the foreground and `S` started at the injected realisation's own
> power. They stand as findings, but expect the numbers to move in detail if
> rerun: the FastBox foreground is ~40x the H I rms rather than ~140x, and
> the footprint and H I realisation differ. References below to
> `S_starting_point_cropped.npy`, `Fastbox_cube_cropped.npy` and notebooks
> 1–3 describe that earlier setup; those files are gone.

---

## Current configuration

```python
SHAPE    = (70, 45, 250)       # imgibbs.mock.MOCK_SHAPE; L-band channels 550-799
box_dims = (601.10, 386.42, 254.39)                          # Mpc
n_k_bins = 5           # a CEILING; kbins_from_crop chose 5
n_modes  = 6           # foreground modes (Legendre)
T_sys    = 16 K,  del_nu = 0.208984 MHz,  del_t = 1000 s
```

- **Redshift** 0.3885 – 0.4629, midpoint 0.4257.
- **Voxels** 8.59 x 8.59 x 1.02 Mpc — strongly anisotropic, which is exactly
  why a cubic `box_dims` (the old `(232, 232, 232)`) was wrong: it mismaps every
  mode to the wrong |k| bin.
- **Modes per bin** `[934, 13200, 108186, 209190, 452778]` on the mock
  footprint (`drift_footprint`), `k` from 0.0460 to 3.129 Mpc⁻¹. (On the
  earlier MeerKLASS-shaped footprint: `[898, 12474, 106814, 209276, 454834]`
  from 0.0447.)
- **Units** everything in K, so `S` is in K². `HITracer.signal_amplitude()`
  returns mK — the generation notebook divides by 1000. Getting this wrong
  misscales `S` by 10⁶.
- **`box_dims` describes the FFT grid** (21.0 x 13.5 deg), *not* the ~200 deg²
  scanned footprint. The footprint mask is handled by the `w` weights.

`tests/test_imgibbs.py` pins the geometry and the binning on the mock
footprint. `S` is built on the bins each run derives, so it cannot be
attached to the wrong wavenumbers.

> **Note on an earlier draft of this document.** It quoted the grid as
> (70, 45, 500) with `box_dims = (558.4, 359.0, 494.7)`. That was the
> 500-channel configuration; the working grid has been the 250-channel cut
> since 2026-08-24.

---

## The grid and the footprint

The (70, 45) map size was chosen as the tight bounding box of the MeerKLASS
2021 drift-scan footprint: it lost **zero** observed voxels while fill went
19.2% → 59.1%, at 3.08x fewer voxels than the full map. The footprint was a
diagonal band about 30 pixels tall with rounded ends and no per-channel
flags. The 250 channels are L-band channels 550–799 (the low sub-band of
Wang et al. 2021), 0.3 deg pixels.

The mocks keep the grid and replace the footprint with a parametric band of
the same kind (`imgibbs.drift_footprint`: tilted, rounded ends, 62.7% fill).
Its k-bins land within 3% of the real-footprint ones (0.070 / 0.163 / 0.379 /
0.882 / 2.052 against 0.068 / 0.160 / 0.374 / 0.875 / 2.046 Mpc⁻¹).

The crop was a **fill-fraction decision, not a fastbox one**. Both the full
map and the crop are non-cubic; un-cropping recovers no additional sky while
tripling the voxel count.

---

## Why the k-binning changed

Chasing dips in the recovered P(k) on the 250-channel cut. Three separate
problems wearing one coat.

**The lowest k-bins contained no information.** `make_kbins` took `k_min` from
the *box*, but the cube is a bounding box round a diagonal band filling 59% of
it. Modes longer than the band are set by the zero padding, not by data. On the
250-channel cut this was stark: **bin 1 was 100% kz = 0** — modes exactly
constant in frequency, the smoothest possible spectrum and therefore degenerate
with the foreground. The sampler split that power by prior and the chain
wandered (tau_int 47 in bin 3, ESS 16).

**Why 500 channels hid it.** At 500 channels Lz = 495 Mpc so kz_min = 0.0127,
almost equal to kx_min = 0.0113 — a near-isotropic box, so every spherical
shell mixes radial and transverse modes. At 250, kz_min = 0.0247 = 2.4x kx_min,
and the lowest shells can only be reached transversally. Halving the band did
not create the problem, it *segregated* the kz = 0 modes into their own bins.

`kbins_from_crop` (in `imgibbs/kbins.py`) fixes four things:

1. `k_min` from the survey footprint, measured from the non-zero mask, so it
   follows the crop the way `box_dims` does.
2. Drops the kz = 0 plane — 0.4% of modes, and they are the
   foreground-degenerate ones.
3. Picks the bin count from occupancy rather than by hand.
4. Pins the lowest bin edge: `logspace(log10(x), ...)` does not round-trip, and
   the smallest modes were being silently binned with DC.

(1) and (2) did the work. (3) never bound — with (1) and (2) in place, 12 bins
is fine on every cut tried (250, 500, 125 channels). The current ceiling of 5
is a deliberately coarse choice for chain stability, not a constraint.

Both notebooks were verified to produce **identical** `sig_k` and `idxs`; that
is now enforced by construction, since they call the same function on the same
`survey_grid` output.

### One change here is a modelling decision, not a bug fix

`S[idxs == 0] = 1e30` became

```python
S[idxs == 0] = 1e-12 * np.median(PkSample)   # suppress the degenerate plane
S[kbin_meta['dc_index']] = 1e30              # keep the overall mean free
```

Bin 0 went from 1 voxel to ~3200, and a flat 1e30 prior across that plane
invites the signal to absorb foreground power in exactly the degenerate modes.

**Consequence:** the foreground model must now account for all
frequency-constant structure. Correct if `Uf` has the freedom; if not, it lands
in the noise term instead. Check the foreground residual after any change here.

**Never comment these lines out.** `1/S` appears in `construct_A`, `1/S` and
`1/np.sqrt(S)` in `construct_b`, and `1.0/S_rfft` in the preconditioner. `S`
starts as `np.zeros(...)`, so removing the assignment gives `1/0` and NaNs the
whole solve. If reverting to `make_kbins`, restore the original
`S[idxs == 0] = 1e30` — there bin 0 is only the DC mode and 1e30 is correct.

---

## `n_modes` is a trade with no unbiased setting

Measured on the 250-channel cut (foreground residual relative to the H I, and
the PCA transfer function T):

| n_modes | FG residual / HI, low k | T(k), low k | low-k tau_int |
|---|---|---|---|
| 6  | 1.3 – 2.5 (above the signal) | 0.10 – 0.26 | 1.2 – 1.7 |
| 10 | 0.24 – 0.86 | 0.056 – 0.17 | 1.8 – 17 |
| 20 | 0.06 – 0.13 | **0.006 – 0.06** | **54 – 105** |

Too few leaves foreground above the signal; too many removes the signal *and*
destroys convergence, because there is then nothing left for the sampler to
constrain. 10 was the working compromise; 6 converges best but is biased high.

---

## The comparison cannot work without injection

The sampler only ever sees `data_cube` — `construct_b(..., data_cube, ...)`.
The `inj` in the transfer-function cell is used *only* inside the PCA loop.

`true_pk` is the mean of 100 simulated mocks: an expectation of what H I would
look like at this redshift, not anything present in the L2021 map. So
`Gibbs / True` and `Corrected / True` are both "leftover divided by an
expectation", not recovery fractions. **Without injection you cannot
distinguish "the method destroyed the signal" from "there was no signal"** —
and for L-band single-dish auto-power the latter is the expected answer.

Note also that `corrected_PS = pca_pk / T_m` divides an *auto* power by T and is
inflated at both ends for different reasons: ~10x amplification of residual
foreground at low k, while at high k `pca_pk` is already 18x the mock power
because the data is noise-dominated (T ~ 0.95 there, so no amplification at
all). Do not treat that curve as a target to match.

The fix is `T_gibbs` vs `T_pca` on a shared injected mock, using
`data/mock_ref_injection.npy` so both arms and any later session use an
identical injected signal. (Removed 2026-11-05: on a mock the truth is known,
and `notebooks/1_end_to_end.ipynb` compares against it directly.)

---

## Systematics: the ground-spill block

Added 2026-09-23. `imgibbs/systematics.py` plus an optional fourth block in
`construct_A` / `construct_b` / `construct_preconditioner`, so the model can be

    d = w * (Us s + Uf f + Ug g) + n

`sys_basis=None` is the default everywhere and leaves the published three-block
system numerically identical term for term — `tests/test_systematics.py` pins
that with an exact-equality check, not a tolerance.

### What is and is not identifiable, measured

The foreground block already has per-pixel free amplitudes on `n_modes` smooth
frequency modes, so **anything smooth in frequency is inside its span whatever
its spatial structure**. Fraction of a template's power the Legendre foreground
basis absorbs, on this band:

| template | n=6 | n=10 | n=20 |
|---|---|---|---|
| smooth spill, `nu^beta` | 1.0000 | 1.0000 | 1.0000 |
| ripple, 40 MHz period | 0.9945 | 1.0000 | 1.0000 |
| ripple, 20 MHz period | 0.2872 | 0.9886 | 1.0000 |
| ripple, 17.5 MHz period | 0.1837 | 0.9378 | 1.0000 |
| ripple, 10 MHz period | 0.0577 | 0.2155 | 0.9987 |
| ripple, 5 MHz period | 0.0149 | 0.0526 | 0.1954 |

Two consequences, and they are the entire design:

**The smooth part of ground spill is unidentifiable, and does not need to be
identified.** Absorbed to machine precision at every `n_modes`. Injecting 0.5 K
of it — 600x the H I rms — changes nothing. Putting a smooth template in `Ug`
would only add a direction the data cannot constrain, so
`spectral_templates(include_smooth=False)` is the default.

**The ripple is identifiable and lands in the signal bins.** A ripple of period
`P` is a *single* `k_parallel` mode at `k = 2*pi*B/(Lz*P)`, so it does not
spread — it dumps all of its power into one bin. With B = 52.04 MHz and
Lz = 254.39 Mpc: 20 MHz -> k = 0.064, 17.5 -> 0.073, 10 -> 0.129, against bin
centres `[0.068, 0.160, 0.374, 0.875, 2.046]`. Anything in the 10–20 MHz range
sits on the lowest one or two bins.

**Raising `n_modes` is not the fix.** The table says 20 modes absorbs the
ripple completely — but "`n_modes` is a trade with no unbiased setting" above
records that 20 modes removes the 21cm signal too (T(k) 0.006–0.06) and pushes
tau_int to 54–105. That is the argument for a tight-prior systematic block
rather than more free polynomials.

### Modelling decisions worth the reasoning

- **Cosine/sine quadratures, not amplitude and phase.** Amplitude and phase are
  a nonlinear pair; the two quadratures are linear parameters. That is what
  keeps the block inside the constrained realisation with no Metropolis step.
  The *period* is genuinely nonlinear and is **fixed**, not sampled.
- **Low-order spatial structure, not per-pixel.** Per-pixel amplitudes on a
  frequency template is exactly what `Uf` already is, so a systematic with that
  much spatial freedom is unidentifiable however distinctive its spectrum. The
  physics agrees: ground pickup is fixed in the telescope frame and varies only
  with pointing. Default is constant + scan-direction gradient, giving **four
  parameters** total.
- **`G` is a prior, not a sampled covariance.** `F` can be drawn from an
  inverse-Wishart because there are `Npix` independent amplitude vectors to
  estimate it from. `g` is a single vector of four numbers — its covariance is
  not identified by the data. It has to come from instrument characterisation,
  and `--gs-prior` is deliberately generous.
- **The Gram matrix factorises exactly.** Templates are separable, so
  `Ug^T Ug = kron(spatial Gram, spectral Gram)` — an identity, not an
  approximation, which is why the preconditioner block costs nothing.

### `construct_A` is not symmetric, and that predates this

Found while testing the new block. `Us(..., True)` is `rfftn`, which is the
*pseudo-inverse* of `irfftn`, not its transpose: `irfftn` sums each interior
mode with its conjugate, so the true adjoint is `2 x rfftn` there and
`1 x rfftn` on the `kz = 0` and `kz = Nz/2` planes. Measured on a small grid,
the blocks coupling `s` to real space differ from their transpose by exactly
that factor of 2; the `s-s`, `f-f` and `f-g` blocks are symmetric to 1e-17.

This is **pre-existing** — the signal-foreground block has always had it — and
**not** changed here. It does not affect the MAP solution: `b0` is built with
the same `Us(..., True)` convention, so the `s` rows are consistently scaled
and the linear system is equivalent. It is a question for the *sampling* step,
where the omega terms' covariance then does not exactly match the operator, on
the Hermitian-redundant modes only (2 of `Nz+2` packed planes, ~0.8% at
Nz = 250, and the `kz = 0` plane is already suppressed deliberately). Worth a
look; not touched, because changing the operator silently would re-baseline the
published sampler.

`test_groundspill_block_matches_the_existing_hermitian_convention` pins that
the new block follows the same convention, so there is one convention in the
operator and not two.

### Running it

    python scripts/run_gibbs.py 6 --groundspill --gs-period 17.5

writes a `g_trace` alongside the others. On real data you cannot tell a
systematic that was removed from one that was never there — the same lesson as
"The comparison cannot work without injection" — so the thing to run first is

    python scripts/systematics_injection.py --arm off --n-samples 120
    python scripts/systematics_injection.py --arm on  --n-samples 120
    python scripts/systematics_injection.py --summarise

which builds a synthetic cube (simulated H I + the real cube's Legendre
foreground + ground spill + noise) on the live grid and samples it twice with
identical seeds, differing only in whether the block is on.

**The recoverable fraction is capped by the table above.** The table is a
*power* fraction, so the ceiling on a recovered *amplitude* is
`sqrt(1 - absorbed)` — 90.3% at 17.5 MHz with 6 modes. Both scripts print the
ceiling before they start, and warn if the period chosen is one the foreground
already takes.

`notebooks/2_systematics.ipynb` shows the structure of the block — the
templates, the separability, and what a 6-mode clean leaves behind — without
running the sampler. It needs only data shipped with the repository.

### Measured, 2026-09-23

80 samples per arm, burn 20, identical seeds, on the live grid. Injected:
1e-3 K ripple at 17.5 MHz (1.16x the simulated H I rms) plus 0.5 K of smooth
spill. Footprint-restricted P(k), as a ratio to the true injected H I power:

| bin | k | s + f | s + f + g |
|---|---|---|---|
| 0 | 0.0684 | **88.49** | **15.04** | <- the ripple |
| 1 | 0.1599 | 1.03 | 0.78 |
| 2 | 0.3740 | 0.90 | 0.88 |
| 3 | 0.8748 | 1.00 | 0.99 |
| 4 | 2.0462 | 1.07 | 1.07 |

- The 0.5 K smooth component is **600x the H I rms and does nothing**, in
  either arm. That is the degeneracy table working as advertised.
- The contamination is **confined to one bin**, as a single `k_parallel` mode
  must be. Away from it, both arms recover the injected P(k) to within ~10%.
- The block cuts the contaminated bin from 88x to 15x — a large improvement,
  and **not a fix**. Bin 0 is still an order of magnitude high.

> **Estimator note, and it is not a detail.** These are per-sample footprint
> P(k), averaged over samples. An earlier draft of this table computed P(k)
> from the *posterior-mean* signal cube instead, which gave 0.85 / 0.64 / 0.36
> / 0.07 in bins 1-4 and looked like a severe high-k bias. It is not: the
> posterior mean is Wiener-suppressed, so its power is biased low by
> construction. The same distinction is already recorded above, where the Gibbs
> and PCA curves "legitimately diverge" above k = 0.24 for exactly this reason.
> Average the per-sample spectra, never the cubes.

### Two more systematics, 2026-09-23

Both reuse `SystematicBasis`, so the linear system, preconditioner and
samplers are untouched. `scripts/systematics_injection.py` (renamed from
`groundspill_injection.py`) takes `--systematic {groundspill,onef,leakage}`;
use a separate `--out` per systematic.

**Polarisation leakage.** Faraday rotation makes the leaked signal oscillate
as `cos(2 chi_0 + 2 RM lambda^2)`, carried as quadratures so `chi_0` is linear
and `RM` is the one fixed nonlinear parameter. The band spans
`lambda^2 = 0.0859-0.0953 m^2`, so the cycle count is `RM * 0.0095 / pi`, and
the 6-mode foreground basis absorbs:

| RM (rad m^-2) | 10 | 100 | 300 | 500 | 1000 | 2000 |
|---|---|---|---|---|---|---|
| absorbed | 1.000 | 1.000 | 1.000 | 0.976 | 0.186 | 0.047 |

**Ordinary Galactic Faraday depths are tens of rad m^-2, so leakage from them
is invisible here** — smooth across 52 MHz and absorbed whole, exactly like
smooth ground spill and harmless for the same reason. Only `RM >~ 500` is
identifiable. Widening the band is what buys sensitivity to lower RM; this is
an argument for the 500-channel cut if leakage ever matters.

Being periodic in `lambda^2` it is a chirp: the local frequency period goes as
`nu^3` and drifts 17% across the band. **On this band that does not spread it.**
The `k_parallel` spacing is `2*pi/Lz = 0.0247`, i.e. 33% at `k ~ 0.074`, so a
17% drift falls inside one mode — 98.5% of the power sits within 10% of the
peak, against 99.8% for a fixed-period ripple, and both land wholly in bin 0.
At 52 MHz leakage and ground spill are indistinguishable from the binned P(k)
alone; separating them is what the model is for. The chirp resolves on a wider
band, which is one more argument for the 500-channel cut.

(An earlier draft of this section claimed the power "spreads over a range of k
and cannot be dealt with by excising one bin". That is what the chirp would do
given enough bandwidth; it is not what it does here. Measured in
`notebooks/2_systematics.ipynb` §9.)

Spatially it uses a 2D polynomial, not the scan-direction one: leakage follows
the beam's polarisation response.

**1/f.** A stochastic process, so it has no natural low-rank basis — but it
has a covariance, and the leading Karhunen-Loeve modes of that covariance are
a basis in the form this module already uses. **That gives `G` a derivation
for once**: the eigenvalues *are* the prior variances, rather than coming from
instrument characterisation as they must for ground spill.

The common mode — a gain fluctuation moving every channel together — is
constant in frequency and so inside the foreground span to machine precision.
Passing `fg_basis` deflates it, and everything else the foreground can absorb,
out of the frequency covariance *before* the modes are taken. The retained
modes are then orthogonal to the foreground by construction, which is the
ground-spill lesson applied before the fact rather than after: the run log
reports `absorbs 0.0% of the onef templates`.

`best_fit_amplitudes()` scores recovery against the best the block could do
rather than the injected process, since a realisation is not exactly
representable in a truncated basis and charging the sampler for the truncation
would be wrong.

### Running on ilifu

`~/imgibbs-sys` is a clone of this branch; `scripts/submit_systematics.sh`
submits one arm per job. The interpreter is `~/ska/.venv` (Python 3.12.13),
which carries numpy, scipy, pyccl and tqdm. (Since 2026-11-05 the mocks need
FastBox too; that environment did not have it.)

**Validated against the laptop 2026-09-23**, which is worth doing rather than
assuming — pyccl 3.3.0/numpy 2.4.2 here against 3.3.6/2.5.3 there:

- `box_dims` bit-identical to all 15 decimals;
- the per-voxel bin assignment `idxs` bit-identical, md5
  `63b43f2c09533c439f090da11c5a768b`;
- a 5-sample chain at the same seed agrees to ~12 significant figures in
  every bin, the residual being BLAS/FFT ordering.

Two tests failed there before this check and neither was a real difference;
both are now version-robust. See the changelog. The second one is worth
knowing about: on a **cubic** toy grid many modes share exactly the same `|k|`
and a whole shell sits on a bin edge, where numpy 2.4 and 2.5 tie-break
differently. The production grid is non-cubic and has no such ties — so the
geometry that caused this project so much trouble is exactly what makes its
binning reproducible.

### 2500-sample run, 2026-09-23 — `outputs/groundspill_run1`

Four arms, 2500 samples each, identical chain seed and identical H I /
foreground / noise realisation. Traces flat from ~sample 250; ESS 100–2250 in
bins 0–3. Bin 4 has tau_int ~180 (ESS 12) in every arm — it is noise-dominated
and always has been, see "Smaller open items".

Footprint-restricted P(k), per sample then averaged, as a ratio to the true
injected H I:

| bin | k | control (no systematic) | s + f | s + f + g | s + f + g, S held |
|---|---|---|---|---|---|
| 0 | 0.0684 | **0.13** | 88.57 | 15.29 | 3.15 |
| 1 | 0.1599 | **0.59** | 1.02 | 0.77 | 0.78 |
| 2 | 0.3740 | 0.86 | 0.89 | 0.87 | 0.91 |
| 3 | 0.8748 | 0.99 | 1.00 | 1.00 | 0.99 |
| 4 | 2.0462 | 1.17 | 1.17 | 1.15 | 1.06 |

Ground-spill amplitude, and map correlation against the truth:

| arm | g[0,0] / true | map r | slope |
|---|---|---|---|
| control | — | 0.725 | 0.50 |
| s + f | — | 0.416 | 0.50 |
| s + f + g | 76.4% | 0.626 | 0.51 |
| s + f + g, S held | **90.1%** | 0.705 | 0.52 |

**Posterior width, (84th-16th)/2 as a fraction of the median:**

| arm | estimator | bin 0 | bin 1 | bin 2 | bin 3 | bin 4 |
|---|---|---|---|---|---|---|
| control | footprint, per sample | 10.3% | 1.6% | 0.5% | 1.2% | 4.5% |
| control | `S` draw | 14.9% | 2.2% | 0.8% | 1.3% | 4.6% |
| s+f+g | footprint, per sample | 1.2% | 1.4% | 0.5% | 1.3% | 3.2% |
| s+f+g | `S` draw | 5.2% | 2.2% | 0.8% | 1.3% | 3.2% |

**Do not read the contaminated bin's error bar as an accuracy.** In bin 0 the
s+f+g posterior is 1.2% wide and the answer is 15x high — *tighter* than the
control's 10.3% because the contamination pins the chain. Same behaviour as the
`g` pulls of -22: the width measures the conditional draw, not the model error.

**Bin 1 in the s+f+g arm looks better than the control, and is not.** It reads
0.77 against the control's 0.59, which invites the reading that the block
improves recovery there. It does not — that is leftover ripple power partly
filling the foreground-induced deficit. The ripple residual contributes 0.17x
the H I power to bin 1 (measured in `notebooks/2_systematics.ipynb`), and
0.59 + 0.17 = 0.76 against the measured 0.77. Bin 1 is contaminated too; it
just happens to be contaminated in the direction that hides the loss.

- The block roughly halves the map damage: r goes 0.416 -> 0.626, and with S
  held 0.705, against the control's 0.725. `figures/hi_map.png` shows why —
  without the block the systematic's **scan-direction gradient is imprinted
  straight onto the recovered H I map**, a red-to-blue ramp across RA.
- The slope is ~0.50 in every arm including the control. That is the
  posterior-mean Wiener suppression, not a bias introduced by the systematic.

### The control arm loses low-k power, and it is the foreground basis

**This is the result that matters most, and it has nothing to do with
systematics.** With *nothing* injected, the sampler recovers **13% of the true
P(k) in bin 0 and 59% in bin 1**. The trace is flat from sample 250, so it is
converged, not burn-in.

It is not signal-to-noise. Thermal noise P(k) is flat at 1.225e-6 K^2, so:

| bin | H I / noise | recovered |
|---|---|---|
| 0 | 5.84 | 0.13 |
| 1 | 4.25 | 0.59 |
| 2 | 2.76 | 0.86 |
| 3 | 0.53 | 0.99 |
| 4 | 0.05 | 1.17 |

The *most* signal-dominated bin recovers worst and the noise-dominated bins
recover perfectly — the opposite of a noise explanation.

It is the foreground basis. `kbins_from_crop` drops `kz = 0`, so the lowest
surviving modes are 1, 2, 3 cycles across the 52 MHz band — periods of 52, 26
and 17 MHz. Project each `kz` mode onto the 6-mode Legendre basis, average
within each k-bin, and the predicted surviving fraction is:

| bin | mean absorbed | predicted survival | measured |
|---|---|---|---|
| 0 | 0.693 | 0.307 | 0.13 |
| 1 | 0.319 | 0.681 | 0.59 |
| 2 | 0.097 | 0.903 | 0.86 |
| 3 | 0.002 | 0.998 | 0.99 |
| 4 | 0.000 | 1.000 | 1.17 |

Bins 1–4 are predicted from first principles with no free parameters. Bin 0
measured lower than predicted (0.13 vs 0.31), so a fifth arm — control with `S`
held at the prior — was run to test whether the `S` step supplies the rest. It
does:

| bin | predicted from the FG basis | control, S held | control, S sampled |
|---|---|---|---|
| 0 | 0.307 | **0.35** | **0.13** |
| 1 | 0.681 | 0.72 | 0.59 |
| 2 | 0.903 | 0.89 | 0.86 |
| 3 | 0.998 | 0.99 | 0.99 |
| 4 | 1.000 | 1.06 | 1.17 |

With `S` held, every bin matches the first-principles prediction. So the low-k
loss splits cleanly in two: **the foreground basis takes most of it (1.00 ->
0.31 in bin 0), and the `S` sampling step takes a further 2.7x on top (0.35 ->
0.13)**, and 1.2x in bin 1.

### One mechanism, both directions

The `S` step and the ripple result are the same pathology seen twice:

- **Contaminated bin:** the ripple adds power, `S` inflates, the signal block
  can afford to absorb more of the contaminant, `g` gives it up. 90.1% -> 76.4%.
- **Foreground-degenerate bin:** the foreground removes power, `S` deflates,
  the signal block is penalised for holding power there, and loses more. 0.35
  -> 0.13.

In both cases `S` is estimated from a signal field whose power has already been
distorted by another component, and the next draw amplifies the distortion.
`S` has no anchor other than the data it is trying to help separate. This is
also the shape of the suspected inpainting feedback below — three symptoms, one
cause, and worth treating as one problem.

**This bears directly on the `S_samp` task left to the student** (see the MSc
scope note): estimating `S` from footprint-restricted power addresses the
inpainting arm of it. It does not by itself address the degeneracy arm.

**Why this matters beyond this experiment.** The README says foregrounds are
marginalised over rather than projected out, "so the signal loss that a PCA
clean incurs at low k does not have to be corrected for after the fact". The
measured low-k loss here is comparable to the PCA transfer function recorded
above for the same `n_modes = 6` (T(k) 0.10–0.26 at low k). These are not
identical quantities — `T_pca` is the fraction of an *injected* mock that
survives a clean, this is the ratio of recovered to true P(k) for the signal
actually present — so a like-for-like comparison is still owed. But the claim
should not be repeated until that comparison is done.

> **Done, 2026-09-24** — see "The PCA comparison, done like-for-like" below.
> The claim holds at every bin except the lowest, where PCA (0.16) and the
> sampler (0.13) lose the same ~85%. The README needs narrowing to match.

### The `S` step steals from `g` — open, and the most interesting result

`g` is recovered at **76%** of the injected amplitude, against a ceiling of
90.3%. The traces say why, and they are unambiguous:

```
g[0,0]     9.14e-4 -> 8.40e-4 -> 7.53e-4 -> ... -> 7.33e-4   (true 9.58e-4)
P(k) bin 0 8.81e-6 -> 4.45e-5 -> 8.79e-5 -> ... -> 9.90e-5   (true 7.15e-6)
```

At iteration 0, before `S` has adapted, `g` is recovered almost perfectly and
bin 0 is close to the true H I power. As the chain runs, `S` in bin 0 inflates
on the contaminated data, which makes it progressively cheaper for the *signal*
block to absorb ripple power — and `g` gives it up. The two traces are
anti-correlated throughout.

This is the same class of problem as the suspected inpainting feedback below:
`S` is estimated from data that contains the thing `S` is then used to
separate. It is worth treating as one problem rather than two.

Consequences for anyone using this:

- **Do not read the `g` posterior width as an error bar.** It is ~1e-5 while
  the bias is ~2.2e-4, so the pulls are -22 and -7. The scatter measures the
  conditional draw, not the model competition.
- A tighter `--gs-prior` will not help; it shrinks `g` further, the wrong way.
- Directions not yet tried: hold `S` fixed at the prior in the contaminated
  bin, sample the systematic before `S` rather than after, or down-weight the
  affected modes in the `S` draw.

### Open

- **The period is fixed, not sampled.** Getting it wrong is the interesting
  failure mode and is untested. A search over it needs a nonlinear step.
- **The preconditioner's `g` block uses the unmasked Gram**, consistent with
  the existing `N_inv_scalar` choice. For `f` the mask barely matters; for the
  spatial templates here the fill fraction is 59%, so the approximation is
  cruder. Convergence only, not correctness.
- **Only ground spill so far.** A multiplicative systematic (gain) does not fit
  this block at all — it would need linearisation or a separate Metropolis
  step.

## Picking this up again — state at 2026-09-24

Stopping point agreed after the deflation test, before the beam. Nothing is
half-finished on disk; the items below are decisions and follow-ups, in the
order they are worth doing.

1. **Fix `build_truth` and re-run the leakage deflated arm.** The only real
   loose end. Everything except ground spill is dispatched through
   `build_basis`, which applies `--deflate`, so the deflated leakage and 1/f
   runs *injected* a foreground-orthogonal signal rather than modelling the
   identifiable part of a realistic one. Build the truth from the undeflated
   basis and let `best_fit_amplitudes` project onto the deflated model basis,
   exactly as ground spill already does. ~2 line change, then a 2 h job.
   Until then **ground spill is the only clean evidence for deflation** — it
   is strong, but 1/f and leakage must not be cited as independent support.

2. **Make deflation the default for new bases.** The ground-spill result is
   unambiguous: recovery 76.4% -> 89.6% against a 90.4% ceiling, the
   contaminated bin 15.29 -> 0.12 against a control of 0.13, posterior width
   5x smaller and runtime 3x shorter. Any new systematic basis should be built
   with `fg_basis=evecs` unless there is a reason not to.

3. **Narrow the README's claim about low-k signal loss.** The like-for-like
   PCA comparison supports it at every bin except the lowest, where PCA (0.16)
   and the sampler (0.13) lose the same ~85%. As written the README overstates
   it.

4. **The beam.** Added 2026-10-19 on branch `beam` — see "The beam in the
   MODEL" below. With the measured UHF beam it matters: its ripple leaks
   ~0.4 mK of foreground at the 17.4 MHz period, and a sampler without the
   beam puts 15x the true power into bin 0. Two consequences were fixed (a
   collapsed `S` step, an exact-mask foreground preconditioner); the
   known-answer arms are on ilifu.

### Where things live

- The systematics work was merged to `main` as PR #1 on 2026-09-25. The beam
  is on branch `beam`, not yet merged.
- ilifu: `~/imgibbs-sys`, run with `~/ska/.venv`, always through Slurm — the
  login node is throttled and blocks `rsync`. The transfer node
  (`ilifu-transfer`) needs its own OTP, so bulk cube transfer needs a human at
  a terminal. `systematics_report.py --export-arms/--import-arms` exists to
  avoid needing one: it ships ~5 MB per arm instead of 0.8 GB of cubes.
- `outputs/groundspill_run1` (local, gitignored, ~3 GB) holds five arms plus
  the imported deflated one. **Do not delete it** — the ilifu copy has only
  the deflated arm, and the baselines are a 7 h rerun.
- `pyccl` and `fastbox` are installed *nowhere* reachable, including ilifu.
  `systematics_report.py` and `pca_benchmark.py` are written to work without
  them. (Since 2026-11-05 building any mock needs both.)

## Open issues

### The inpainting is ~200x outside the job it was designed for

It was meant for a handful of pixels lost to RFI flagging, but on this grid
**1285 of 3150 pixels (40.8%) have no valid data at any frequency** — they are
filled entirely from the prior. The other 1865 pixels have a median **499 of
500** good channels, i.e. ~0.2% flagged. Note 1865 × 0.998 / 3150 = 0.591, the
fill fraction to three decimals: essentially *all* the missing volume is empty
sky, and genuine per-channel flagging is a rounding error on top.

This matters because `Pk_trace` measures the power of the **whole** cube, so it
is a box average blending observed sky with prior draws. Restricting P(k) to the
footprint (mask, then normalise by `<w²>`) raises mid-k power by up to **15x** at
k ≈ 0.09, converging back to ~1 by k ≳ 0.6. The footprint cells in
`2_gibbs_sampling.ipynb` (removed 2026-11-05; in git history) did this, with a mask-response control built in (mocks
with fluctuations switched off outside the footprint come back at 0.90–1.11, so
the effect is not mask leakage).

Cross-check on the 500-sample chain: over 0.02 < k < 0.2 the footprint estimate
agrees with the PCA + injection transfer function (Cunnington et al. 2023) to a
**median ratio of 1.03**, against **0.16** for the box average. Above k ≈ 0.24
the two legitimately diverge — PCA keeps the full thermal noise while the Gibbs
`s` field is Wiener-suppressed — so that is an estimator difference, not a
disagreement about the H I.

### Suspected `S` feedback loop (hypothesis, not yet tested)

`S` is estimated from the box-average power each iteration, the flagged voxels
are then filled at that `S`, and those fills are counted in the next box
average — so the inpainted volume pulls `S` down and the lowered `S` makes the
next fill smoother. This would explain why the gap peaks at k ≈ 0.09 rather
than sitting flat at the fill fraction.

The fix is to estimate `S` from the footprint-restricted power inside the
`S_samp` block instead of the box power. **Not a drop-in:** masking correlates
Fourier modes, so both the inverse-gamma draw's per-mode independence and its
`N_k/2 - 1` degrees of freedom need revisiting first.

Cropping cannot avoid this — the bounding box already loses zero valid voxels
at 59.1% fill, so the footprint is genuinely irregular.

### 1/f and leakage, 2500 samples each, 2026-09-24 — and what the difference means

Run on ilifu, `~/imgibbs-sys/outputs/{onef,leakage}_run`. Same seed, same H I /
foreground / noise realisation, same 1e-3 K injected amplitude as the ground
spill run. Footprint-restricted P(k), ratio to the true injected H I:

| bin | k | control | **1/f** off / on | **leakage** off / on | ground spill off / on |
|---|---|---|---|---|---|
| 0 | 0.0684 | 0.13 | 106.44 / **0.11** | 79.65 / **11.84** | 88.57 / 15.29 |
| 1 | 0.1599 | 0.59 | 1.29 / 0.60 | 1.29 / 0.91 | 1.02 / 0.77 |
| 2 | 0.3740 | 0.86 | 0.90 / 0.86 | 0.92 / 0.89 | 0.89 / 0.87 |
| 3 | 0.8748 | 0.99 | 0.99 / 0.98 | 0.99 / 0.99 | 1.00 / 1.00 |
| 4 | 2.0462 | 1.17 | 1.17 / 1.16 | 1.22 / 1.16 | 1.17 / 1.15 |

Amplitude recovery:

| systematic | recovered | FG absorbs the templates |
|---|---|---|
| **1/f** | **100.3 - 103.5%** | **0.0%** (deflated by construction) |
| leakage | 71 - 90% | 18.6% |
| ground spill | 76% | 18.4% |

> **Read the 1/f row with care.** Its basis is deflated in *both* the truth and
> the model, so its 100% is partly by construction and is not independent
> evidence that deflation helps. See "But the leakage arm does not test this"
> below. The ground-spill `--deflate` arm is the clean test.

**1/f is removed completely.** Bin 0 goes 106 -> 0.11 against a control of
0.13, and every other bin lands on the control to two decimals. In
`figures/power_spectrum.png` the `s+f+g` curve lies on top of the control
everywhere. The amplitudes come back at 100%, not at a ceiling.

### The likely reason, and it is actionable

**The 1/f basis is the only one deflated against the foreground.**
`onef_basis` projects the foreground span out of the frequency covariance
*before* taking the KL modes, so its templates are orthogonal to `Uf` by
construction — the run log reports `absorbs 0.0%`. Ground spill and leakage use
physical templates with 18% of their power inside the foreground span, and
both recover badly and leave an order-of-magnitude residual in bin 0.

The hypothesis is that the residual is not the foreground absorbing its share
harmlessly, but a genuine `f`-`g` degeneracy: in the overlapping direction the
split is set by the priors, and with `G` much tighter than `F` neither block
claims it cleanly, so it lands in `s` and inflates `S` — the feedback recorded
above.

**Concrete test, and it is cheap:** deflate the ground-spill templates against
`evecs` the same way `onef_basis` does, and re-run the `on` arm. The prediction
is that recovery goes from 76% toward the 90.3% ceiling and bin 0 drops from
15x toward the control. If it does, deflation should become the default for
every basis, and the module's advice changes from "omit the smooth template"
to "project out the whole foreground span".

**Submitted 2026-09-24** as `--deflate` (jobs 13875233 ground spill, 13875234
leakage, 2500 samples, seed 1, same realisation as every other arm).

Reading the result when it lands:

- **Leakage is self-contained.** `outputs/leakage_run` on ilifu already holds
  `clean`, `off` and `on`, so the deflated arm joins them and
  `scripts/systematics_report.py --out outputs/leakage_run` gives the four-way
  comparison directly.
- **Ground spill is not.** Its baseline ran on the laptop
  (`outputs/groundspill_run1`), and only the deflated arm is on ilifu. Either
  compare against the recorded numbers above — 88.57 in bin 0, 76% recovery —
  which is valid because the seed and the realisation are identical and the
  data cube's md5 matches, or copy the deflated arm's `samples/` down into
  `outputs/groundspill_run1` and run the report on all six arms at once.

What counts as confirmation: `g` recovering ~100% **of the deflated target**,
which is itself 90.4% of the undeflated injected amplitude — the deflation
rescales `g_true` to the `sqrt(1 - 0.184)` ceiling, so 100% of it means the
block found everything it was given. Plus bin 0 dropping from 15x toward the
control's 0.13.

What would falsify it: recovery staying near 76% of the new target, or bin 0
staying high. That would mean the `f`-`g` degeneracy was not the mechanism and
the residual is something else — most likely the `S` feedback acting on its
own, in which case the `--fix-S` arm is the one to look at next.

### The PCA comparison, done like-for-like, 2026-09-24

The comparison owed above is now in `scripts/pca_benchmark.py`, overlaid on the
power spectrum figure with `systematics_report.py --pca`. Same simulated cube
the `clean` arm saw, same footprint estimator, same five `kbins_from_crop`
bins, same truth. Both methods then report the same quantity: **the fraction
of the true H I power that survives.**

| bin | k | PCA, 8 modes | Gibbs control | Gibbs `ondeflated` |
|---|---|---|---|---|
| 0 | 0.0684 | 0.162 | 0.13 | 0.12 |
| 1 | 0.1599 | 0.355 | **0.59** | 0.59 |
| 2 | 0.3740 | 0.460 | **0.86** | 0.86 |
| 3 | 0.8748 | 0.706 | **0.99** | 0.99 |
| 4 | 2.0462 | 1.000 | 1.17 | 1.15 |

**The sampler retains more signal than PCA everywhere except the lowest bin**,
and the gap is large in the middle: 0.86 against 0.46 at k = 0.37, 0.99 against
0.71 at k = 0.87. At bin 0 the two are equivalent (0.13 vs 0.16) — both lose
~85% — so the README's claim that marginalising avoids the low-k signal loss a
PCA clean incurs is **not** supported at the lowest bin, and is supported at
every other. That is a narrower claim than the README currently makes and it
should be rewritten to match.

Two things were needed to make the numbers comparable, and both change the
answer materially:

- **Noise debias.** PCA leaves the full thermal noise in the map; the Gibbs
  `s` field is Wiener-filtered. Raw, PCA "recovers" 21.8x the truth in bin 4,
  all of it noise. The script pushes independent noise-only draws through the
  same projector and subtracts. The debiased `(PCA - noise)/true` reproduces
  the exact `T(k)` to a few per cent in every bin, which validates both.
- **The transfer function is computed exactly**, as `P(F s_true)/P(s_true)`
  with the known signal and the same projector, rather than by injection. In
  a simulation the signal is known, so the injection estimator is a needless
  layer in front of a quantity already in hand.

**The injection estimator is badly biased with Gaussian mocks**, which is worth
recording because it is the on-sky procedure. With mocks built by randomising
the phases of the H I cube — reproducing its power spectrum mode for mode — the
injection TF came back 1.3-1.8x too high:

| bin | T exact | T injected (Gaussian mocks) | ratio |
|---|---|---|---|
| 0 | 0.162 | 0.210 | 1.30 |
| 1 | 0.355 | 0.581 | 1.64 |
| 2 | 0.460 | 0.813 | 1.77 |
| 3 | 0.706 | 0.984 | 1.39 |
| 4 | 1.000 | 0.995 | 1.00 |

`F = I - A A^T` acts along frequency, so in Fourier space it is a *coherent*
sum over `k_par` at fixed `k_perp`; the surviving power depends on the relative
phases across `k_par`, which a Gaussian field with the right P(k) does not
carry. Matching the power spectrum is not enough — the mocks have to match the
phase structure, i.e. be lognormal with RSD, as Cunnington et al. use.
Reproduce with `--injection-tf N`.

**Structural caveat on all of the above.** The simulated foreground is exactly
rank 6 by construction, so any clean with >= 6 modes removes it completely.
This flatters PCA relative to real data, where the foreground is only
approximately low rank. What the table measures is **signal loss, not
foreground residual** — the right quantity for this comparison, but not a claim
that PCA cleans the real sky this well. On real data PCA would also carry a
foreground residual that the Gibbs run, by construction, does not.

### Result, 2026-09-24 — confirmed for ground spill, confounded for leakage

Both jobs `COMPLETED`, exit 0 (13875233 ground spill 1:59:17, 13875234 leakage
2:02:35). Report: job 13878080.

**Ground spill is the clean test and it confirms the hypothesis.**
`groundspill_cube` builds the injected cube itself and never sees `fg_basis`,
so the deflated arm was given *the same contaminated data* as `on` and differs
only in the model basis.

| | injected | recovered | of injected |
|---|---|---|---|
| `on` (undeflated) | 9.578e-4 | 7.321e-4 +- 9.9e-6 | 76.4% |
| `ondeflated` | 9.578e-4 | 8.583e-4 +- 2.0e-6 | **89.6%** |

The ceiling is `sqrt(1 - 0.184)` = 90.37%, and `g_true` was rescaled to
8.656e-4 = 0.9037 x 9.578e-4, confirming the rescaling is correct. Recovery is
99.2% of what the block could reach. Footprint P(k), ratio to true H I:

| bin | k | control | ground spill `on` | ground spill `ondeflated` |
|---|---|---|---|---|
| 0 | 0.0684 | 0.13 | 15.29 | **0.12** |
| 1 | 0.1599 | 0.59 | 0.77 | 0.59 |
| 2 | 0.3740 | 0.86 | 0.87 | 0.86 |
| 3 | 0.8748 | 0.99 | 1.00 | 0.99 |
| 4 | 2.0462 | 1.17 | 1.15 | 1.15 |

**The deflated arm is indistinguishable from the uncontaminated control in
every bin.** Bin 0 goes 15.29 -> 0.12 against a control of 0.13. The bin-1
excess (0.77 vs 0.59) also disappears — that excess was leftover ripple
filling the foreground-degenerate deficit, not improved recovery.

Two effects that were not predicted:

- **Error bars shrink 5x** (9.9e-6 -> 2.0e-6). Deflation tightens the
  posterior far more than it moves the mean, because the removed direction was
  the one carrying almost all the `f`-`g` covariance.
- **Runtime drops 3x**: 9.14 -> 2.86 s/sample, 6.3 h -> 2.0 h for 2500
  samples. The near-degenerate direction was what LGMRES was struggling on.
  Deflation is a conditioning fix as much as a bias fix.

**So deflation should become the default**, as the test proposed. The module's
advice changes from "omit the smooth template" to "project out the whole
foreground span".

### But the leakage arm does not test this, and neither did 1/f

`build_truth` dispatches everything except ground spill through `build_basis`,
which applies `--deflate`. So the deflated leakage run **injected a different
signal** — drawn from the already-orthogonalised basis — rather than injecting
the same leakage and modelling only its identifiable part. The tell is in the
logs: `g_true` moved 7.420e-4 -> 7.408e-4, a ratio of 0.998, where ground
spill's moved by the expected 0.904.

Its numbers (bin 0 = 0.10, amplitudes 95.5 - 101.9%) are therefore close to
tautological: model basis = injection basis, nothing degenerate to lose. They
show a clean systematic is recoverable, not that deflating a realistic one
helps.

**The same wiring affects 1/f**, since `onef_basis` always deflates, in both
truth and model. The table above already labels it "deflated by construction",
but its 100% recovery was then used as evidence *for* deflation, which
double-counts. **Ground spill is the only clean evidence.** It does hold, and
it holds strongly, but the 1/f and leakage rows should not be cited as
independent confirmation.

**Fix before this goes in a paper:** build the truth from the *undeflated*
basis and let `best_fit_amplitudes` project onto the deflated model basis —
exactly what ground spill already does. Then re-run the leakage `ondeflated`
arm. Roughly a two-line change in `build_truth` plus a 2 h job.

### Reporting bugs found while checking the above

Cosmetic, but they mislead anyone reading a run log:

- **`absorbed` is a power fraction**, so `scripts/systematics_injection.py`
  printing `ceiling on recoverable amplitude: 1 - absorbed` is wrong: for
  ground spill it printed 81.6% where the amplitude ceiling is
  `sqrt(0.816)` = 90.3%. `g_true` is computed by `best_fit_amplitudes` and is
  unaffected, so only the printed line is wrong.
- **For non-groundspill systematics `absorbed` is measured after deflation**,
  because the probe comes from `build_basis` which applies `--deflate`. That
  is why the deflated leakage log claims `absorbs 0.0%` where the undeflated
  run correctly reported 18.6%.
- **`scripts/systematics_report.py` prints nonsense percentages** for
  templates whose true amplitude is ~1e-12 (`-3670896.7%`). Suppress the
  column when `|true|` is below the error bar.

### Smaller things from the same run

- **Both 1/f and leakage contaminate bin 1**, unlike ground spill: `off` reads
  1.29 in bin 1 against the control's 0.59. For 1/f that is expected — it is
  broadband. For leakage it is the chirp's wings, which
  `notebooks/2_systematics.ipynb` §9 predicted at ~10x the ground-spill level.
  The block removes most of it (1/f 0.60, leakage 0.91).
- **`--fix-S` chains mix far better.** With `S` held, `tau_int` is 1.0 in every
  bin (ESS 2250) against 6-28 when it is sampled. Sampling `S` is most of the
  autocorrelation in this sampler.
- **Bin 4 remains poorly converged in every arm**, `tau_int` 144-202, ESS ~12 at
  2500 samples. Unchanged from the ground spill run and from the pre-systematics
  numbers; it is noise-dominated and always has been.
- Runtimes on ilifu, 8 CPUs: 1.4-9.1 s/sample depending on arm.

### The beam in the MODEL — added 2026-10-19, branch `beam`

Distinct from "No beam in the simulation" below, which is about the truth
curve. This is the forward model itself:

    d = w * (B Us s + B Uf f + Ug g) + n

`imgibbs/beam.py` plus a `beam=` argument on `construct_A`, `construct_b` and
`construct_preconditioner`; `scripts/run_gibbs.py --beam-fwhm DEG
[--beam-nu-ref MHz] [--beam-index 1]` (a Gaussian) or `--beam-table FILE`
(any tabulated `B(|k_perp|, nu)`, `imgibbs.load_beam_table` format). `beam=None` is the default and is a
separate code path, not a multiplication by one, so the published sampler is
untouched — `tests/test_beam.py` pins that with exact equality, and pins that
an identity beam reproduces the beamless operator to rounding.

**Which components B acts on is the structurally important part**, and it is
not "all of them":

| component | beam? | why |
|---|---|---|
| signal `s` | **yes** | it is sky |
| foreground `f` | **yes** | also sky |
| ground spill, 1/f (`g`) | **no** | far-sidelobe and receiver effects; they enter *after* the main beam |
| polarisation leakage | **no** (own operator) | leakage *is* a beam effect — the leakage beam, not the total-intensity one |
| noise `n` | **no** | |

`S` is now the power spectrum of the **unconvolved** sky, so it compares
directly with the FastBox truth curve and `S_starting_point_cropped.npy`
needs no change.

**The operator.** `B` is diagonal in `(k_perp, nu)`: `rfftn` over the two
transverse axes, multiply per channel, transform back. Real, even transfer
function, so `B^T = B` and one call serves both ways. Periodic boundaries,
matching the periodic box `s` lives on. Peak-normalised, `B(k_perp=0) = 1`.
`gaussian_beam` builds `FWHM(nu) = fwhm_ref (nu_ref/nu)^index`; the `Beam`
class takes an arbitrary `B(k_perp, nu)`, so a measured beam drops in without
code changes — `tabulated_beam` / `load_beam_table` interpolate a measured
`B(|k_perp|, nu)` onto the grid. ~15 ms per application on the live grid. No
default Gaussian FWHM is shipped on purpose; use the measured table. (The
1.55 deg used for the Gaussian rows below is the `1.22 lambda/D` figure, a
placeholder for scale; the measured beam is ~4% narrower.)

#### Measured, 2026-10-19

**1. The measured beam DOES leak foreground — through its ripple, not its
1/nu scaling.** Measured with `chromatic_leakage` on the real cube's own
Legendre fit (fg rms 3.40 K), against simulated H I rms 0.86 mK:

| beam | left outside the foreground span |
|---|---|
| achromatic | 0 (to rounding) |
| Gaussian, 1.55 deg, `FWHM ∝ 1/nu` | 0.0007 mK (n=6), 0.0033 (n=3), 0.13 (n=2) |
| Gaussian, measured FWHM, index 0.63 | 0.0004 mK (n=6) |
| Gaussian + 2% width ripple, 20 MHz period | 5.3 mK (n=6) |
| **measured MeerKAT UHF beam** | **0.43 mK (n=3), 0.39 (n=6), 0.12 (n=10)** |

A Gaussian whose width follows a power law is smooth in frequency, so it stays
inside the Legendre span — the first draft of this section stopped there and
concluded the beam was harmless to the foreground model. The measured beam is
not: its width departs from a power law by only 0.13% rms (0.25% max), but
the foreground is ~1e4x the H I, so that leaves 0.39 mK — **~45% of the H I
rms** — outside 6 modes. The residual's dominant period is **17.4 MHz**, the
MeerKAT standing-wave period, which is also the ripple the ground-spill block
was built around (`--gs-period 17.5`). Part of what that block absorbs on real
data may be beam ripple acting on the foreground rather than ground pickup;
with the beam in the model the two are now separately represented. The
absorbed-fraction tables in `imgibbs/systematics.py` hold for the
*systematic's* templates (which sit outside `B`), but the foreground is no
longer exactly smooth per pixel once the measured beam is applied.

The measured beam is the MeerKAT UHF primary-beam model (array average),
which is **not public and not distributed here**; nothing in the repository
needs it. `scripts/build_beam_table.py` reduces such a model to a
`--beam-table` (Stokes I, azimuthally averaged, +-6 deg). Its properties: FWHM 1.510 deg at
960.5 MHz -> 1.441 deg at 1034.9 MHz, i.e. **1.15-1.17 lambda/D** (not 1.22),
effective chromatic index **0.63** (not 1), instantaneous ellipticity ~5%
(1.52 vs 1.45 deg) removed by the azimuthal average. **It is the UHF beam on
L-band data** — same dish, different feed — so the ripple's amplitude and
phase are a realistic stand-in, not the L-band truth. Without access to a
measured beam, the Gaussian rows above are what can be reproduced; the
leakage needs spectral structure in the beam, which a Gaussian does not have.

**2. The beam starves the `S` step of data. The collapsed step is valid but
the injection test (finding 4) shows no measurable benefit.**
Fraction of modes per bin where the data outweigh the prior,
`q = N^-1 <w> <|B|^2> S > 1`, with `S` from `S_starting_point_cropped.npy`:

| bin | k | modes | no beam | Gaussian 1.55 deg | measured UHF |
|---|---|---|---|---|---|
| 1 | 0.068 | 898 | 1.000 | 0.425 | 0.559 |
| 2 | 0.160 | 12474 | 1.000 | 0.038 | 0.051 |
| 3 | 0.374 | 106814 | 1.000 | 0.006 | 0.007 |
| 4 | 0.875 | 209276 | 0.000 | 0.000 | 0.000 |
| 5 | 2.046 | 454834 | 0.000 | 0.000 | 0.000 |

Every |k| shell above bin 1 is mostly transverse modes past the beam cutoff.
In those, each `s` draw fills the mode from the current `S`, and the
inverse-gamma step re-estimates `S` mostly from its own draw: valid in the
limit, but a near random walk (a 3-sample smoke run showed bins 1–2 climbing
faster with the beam). The Gibbs step is not *wrong*, it mixes badly.

**Partially collapsed Gibbs step (`run_gibbs.py`, on by default with a
beam).** Draw `S` from `p(S | s_visible)` — the inverse-gamma over the modes
with band-averaged `|B|^2 >= --beam-threshold` (default 1e-3) — then apply it
to *every* mode in the bin and draw all of `s` from `p(s | S, d)` as before.
If the excluded modes carry no data information, marginalising them out of
the `S` step is exact (they integrate to one under `p(s_excl | S)`), and the
following full `s` draw refreshes them, so the chain still targets the right
posterior; it reduces to the old sampler as the threshold goes to zero. At
1e-3 an excluded mode carries at most `q = 2.3e-3` of its prior's precision
(99th percentile 1e-4) and the bins keep 898 / 5494 / 10400 / 23762 / 53763
modes. The run warns if `S` grows enough that excluded modes could carry
more than 5%. `--no-collapse` restores the old step for comparison.

Do **not** start a beamed run from flat `S = 1e30`. That trick relies on the
data constraining every mode (see "Gibbs flat-S burn-in"); a mode with
`|B|^2 ~ 1e-21` at the transverse Nyquist is constrained to a posterior
variance ~1e15 K² and would hold `S` up indefinitely. `run_gibbs.py` starts
from `S_starting_point_cropped.npy`, which is fine.

**3. The solver: beam x mask, in the foreground block — fixed with an
exact-mask preconditioner.** One solve, live grid, real mask, `rtol=1e-6`:
33 matvecs without the beam, **653** with it; on the beamed injection mock it
did not finish one sample in 9 min on an ilifu node. Switching the mask and
the chromaticity independently (capped at 700):

| | no mask | real mask |
|---|---|---|
| no beam | 26 | 33 |
| achromatic beam | 25 | > 700 |
| chromatic beam | 20 | 653 / > 700 |

Splitting the system: the **signal** sub-system is fine with the beam (16 →
18 matvecs); the **foreground** sub-system goes 8 → > 600. The reason is
scale: `N^-1 F_m` is ~1.4e9, 1.1e5, 1.2e2 for modes 0–2 (and ~10 above), so
the low-order foreground modes are almost entirely data-determined, and any
coverage the preconditioner gets wrong becomes a continuum of eigenvalues
over nine decades. Without a beam the block is pixel-local and the empty
pixels all share one eigenvalue, which LGMRES disposes of at once; with a
beam it is not.

On a 28 x 20 sub-box of the real mask (62% fill, 38% empty pixels) the exact
foreground block was formed densely and the preconditioned spectrum measured
(`scripts/fg_precond_spectrum.py 10 38 5 25`; iterations at `rtol=1e-6`):

| foreground preconditioner | LGMRES | CG | condition no. |
|---|---|---|---|
| none | > 60000 | > 5000 | 1.5e9 |
| uniform-coverage Fourier (the old one) | > 60000 | 1074 | 1.6e6 |
| two-region (prior-only where coverage < 0.1) | — | — | (full grid: > 600) |
| exact mask, achromatic beam | 236 | 150 | 790 |
| **exact mask, beam in 5 channel groups** | **14** | **10** | **1.5** |
| exact mask, 25 groups | 8 | 5 | 1.0 |
| exact (5 grp) for modes 0–2, Fourier for 3–5 | 32 | 23 | 7.9 |
| exact (5 grp), all modes, `F` stale by 20% / 100% | 20 / 32 | 15 / 19 | 2.9 / 4.7 |

Chromaticity, irrelevant to the *uniform-coverage* block, matters here: with
`N^-1 F_0 ~ 1e9`, a 1% operator error is a large eigenvalue error.

**Fix: `MaskedForegroundBlock`** (`imgibbs/linear_system.py`). Forms
`N^-1 sum_g B_g diag(Omega_g) B_g` for the lowest `n_dense` modes exactly in
pixel space (`B_g` the beam averaged over a channel group, `Omega_g` the
masked mode overlaps), adds `F^-1`, and keeps the explicit inverse
(Cholesky + `dpotri`; a dense matvec is 26 ms against 98 ms for two
triangular solves and 1.5 s for `scipy.linalg.cho_solve`, which copies the
factor on every call). The rest of the modes keep the Fourier block.
`K` is fixed for a run; only `F` changes, so the inverse is rebuilt every
`--fg-refresh` samples or when a solve takes more than twice the matvecs of
the first one after the last rebuild (in burn-in `F` moves fast: 25 → 56
matvecs over four samples, then steady at ~33). On by default with a beam:
`--fg-dense-modes 3 --fg-beam-groups 5`. Memory ~1.4 GB; build ~25 s;
rebuild ~25 s.

Live grid, full solve: **653 → 25 matvecs** (real cube), 26 (beamed mock);
**45 → 9 s per sample** on the laptop including rebuilds.
`tests/test_beam.py` pins that with one group per channel and every mode
dense the block is the *exact* inverse of the masked foreground block.

As always (see "Gibbs preconditioner trade-off" above), `tol` is a sampling
parameter and matvecs are not the figure of merit — but a sampler that does
not finish a sample has no samples to converge in, so this one is not
optional.

**4. Known-answer injection test — and the chains start at the answer.**
(`scripts/beam_injection.py`, `submit_beam_injection.sh`; ilifu,
`~/imgibbs-beam`, outputs in scratch;
these runs used the measured UHF beam, while the scripts default to a
Gaussian.) Mock: simulated H I (0.86 mK rms) + the real cube's 6-mode
Legendre foreground (0.12 K rms) convolved with the beam, real mask, sampler
noise (1.1 mK). Finished 2026-10-20; 300 samples burn-in.

Ratio of the posterior-mean P(k) (the `S` chain) to the true H I power:

| arm | bin 0 (0.068) | 1 (0.160) | 2 (0.374) | 3 (0.875) | 4 (2.046) |
|---|---|---|---|---|---|
| control: unbeamed mock, no beam (1500) | 0.13 ± 0.02 | 0.68 ± 0.02 | 0.92 ± 0.01 | 0.98 ± 0.01 | 1.00 ± 0.02 |
| nobeam: beamed mock, no beam in the model (1500) | **15.0 ± 0.8** | 0.31 ± 0.01 | 0.010 ± 0.002 | 0.06 ± 0.02 | 0.59 ± 0.07 |
| beam: beam modelled, collapsed `S` (3000) | 1.02 ± 0.16 | 1.13 ± 0.08 | 0.89 ± 0.05 | 0.77 ± 0.15 | 1.51 ± 0.18 |
| nocollapse: beam modelled, old `S` step (3000) | 1.02 ± 0.16 | 1.13 ± 0.08 | 0.90 ± 0.06 | 0.73 ± 0.05 | 1.31 ± 0.13 |

Drift (second half / first half of the post-burn-in chain): control
0.98–1.02; beam 1.08, 1.02, 1.01, **1.31, 1.19**; nocollapse 1.08, 1.03,
0.99, 0.97, 1.16; nobeam bins 2–3 0.66, 0.62.

**Those ratios are not the test on their own.** The shipped
`S_starting_point` is the power of the *same* simulated H I realisation the
mocks inject — equal to it to <1% in every bin (`7.31e-6` vs `7.30e-6` in
bin 0, and so on) — so every chain starts at the answer, and wherever the
data do not constrain `S` it stays there. So control and beam were rerun
from `S` x 0.1 and x 10 (`--S-start-scale`, `TAG=_S0.1` / `_S10`; same seed,
1500 / 2000 samples). Where both ends meet, the data constrain the bin;
where they stay apart, it is prior:

| arm | start | bin 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|---|
| control | x 0.1 | 0.13 | 0.68 | 0.92 | 0.98 | **0.14** |
| | x 1 | 0.13 | 0.68 | 0.92 | 0.98 | 1.00 |
| | x 10 | 0.13 | 0.68 | 0.92 | 0.98 | **1.18** |
| beam | x 0.1 | 1.00 | 1.12 | 0.88 | **0.10** | **0.14** |
| | x 1 | 1.02 | 1.13 | 0.89 | 0.77 | 1.51 |
| | x 10 | 1.00 | 1.12 | 0.88 | **0.70** | **3.2** |

With a shared seed the chains are coupled, so once they forget their start
they coincide: the x 0.1 and x 10 `S` chains agree to < 0.1% from sample 21–187
(control bins 0–3) and 136–350 (beam bins 0–2), and never in the rest
(final ratio x0.1/x10: control bin 4 0.16; beam bins 3, 4 0.17, 0.06). Both
ends coalescing is the convergence evidence; the means then agree by
construction.

Cross-power of the recovered `s` with the true H I (`x_sample` every 50th,
from sample 400), over every mode in the bin and over the modes the beam
passes (band-mean `|B(k_perp)|^2 >= 0.5`, which is 28 / 3.8 / 1.1 / 1.3 /
1.3% of the modes in bins 0–4):

| arm | modes | bin 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|---|
| control | all | 0.072 | 0.33 | 0.40 | 0.20 | 0.03 |
| | `|B|^2 >= 0.5` | 0.13 | 0.45 | 0.45 | 0.19 | 0.03 |
| beam (any start) | all | 0.16 | 0.071 | 0.011 | 0.000–0.003 | 0.000 |
| | `|B|^2 >= 0.5` | 0.30 | 0.50 | 0.42 | 0.02–0.13 | 0.003–0.06 |
| nobeam | all | 0.17 | 0.05 | 0.000 | 0.001 | 0.000 |

Read together:

- **Leaving the beam out is wrong, robustly.** Its bin 0 is 15x the truth
  with no more H I in it than the beamed arm — the data dragged `S` *away*
  from a correct start, which no prior memory can explain. That is the
  17.4 MHz beam-ripple leakage (finding 1) landing at `k_par = 0.073`.
- **With the beam modelled, bins 0–2 are measured, bins 3–4 are prior.**
  The x 0.1 and x 10 chains coalesce in bins 0–2 (1.00, 1.12, 0.88 of the
  true power) and stay a factor 6–16 apart in bins 3–4. Against the
  beamless control the beam costs one bin: the control is data-determined
  through bin 3 and prior in bin 4.
- **An earlier reading of the cross-power was wrong.** All-mode cross/true
  of 0.07 and 0.011 in bins 1–2 looked like "the right power, none of the
  H I". It is dilution: 96–99% of the modes in those bins are past the beam
  cutoff and filled from `S`. In the modes the beam passes, the beamed
  recovery correlates with the H I as well as the control does (0.50 / 0.42
  vs 0.45 / 0.45). `S` is constrained by those few percent of modes, which
  is what finding 2's `q` table predicts.
- **Bin 0: the difference is the foreground prior, not the beam.** Both
  arms converge there and disagree (control 0.13, beam 1.00), so both were
  rerun with `S` held at the truth (`run_gibbs.py --fix-S`, 1000 samples,
  `TAG=_fixS`):

  | arm, `S` held | bin 0 | 1 | 2 | 3 | 4 |
  |---|---|---|---|---|---|
  | control: power of the `s` samples / true | **0.61** | 0.88 | 0.97 | 1.00 | 1.00 |
  | beam: power of the `s` samples / true | **1.00** | 1.01 | 0.99 | 1.00 | 1.00 |
  | cross / true, control | 0.15 | 0.37 | 0.41 | 0.20 | 0.03 |
  | cross / true, beam (`|B|^2 >= 0.5`) | 0.30 | 0.48 | 0.45 | 0.17 | 0.02 |

  With `S` fixed at the truth and a correct model, the power of a posterior
  sample should come out at the truth. The control is 0.61, so its bin-0
  modes are being held below their prior by something other than the data.
  (The S-held control from `systematics_injection.py`, 0.35, used that
  script's own mock; 0.61 is the like-for-like number here.)
  The cause is the foreground prior. `run_gibbs.py` centres it on the data's
  own Legendre projection (`f_mean = Uf^T d`) and samples its variance `F`
  from the scatter of `f` about that mean. The sampled `F` (mean of samples
  400–1000, modes 0–5):

  | arm | F_0 | F_1 | F_2 | F_3 | F_4 | F_5 |
  |---|---|---|---|---|---|---|
  | control (`S` held or sampled) | 4e-9 – 7e-9 | ~1e-8 | ~2e-8 | ~1e-8 | ~2e-8 | ~2e-8 |
  | beam (`S` held or sampled) | **92** | 0.10 | 3e-4 | 6e-5 | 5e-5 | 3e-5 |

  (K², per pixel amplitude.) **Without the beam the foreground prior
  collapses onto the data**: `f` lands next to `f_mean`, so the scatter is
  tiny, `F` shrinks to ~1e-8 K² (0.1 mK), and that pins `f` harder. The data's
  projection onto the foreground basis, H I included, then belongs to `f` at
  no cost, and `s` is pushed out of the foreground-degenerate modes. In
  practice that is a projection, not a marginalisation. It explains why the
  sampler and a PCA clean lose the same ~85% at bin 0 (0.13 vs 0.16, "The
  PCA comparison" above), and why holding `S` only partly undoes it.
  **With the beam the same prior is inconsistent**: the model term is
  `B Uf f`, but `f_mean` is the projection of data that are already beamed,
  so `B Uf f_mean` applies the beam twice. `f` has to move away from
  `f_mean`, `F` grows to 92 K² in mode 0, and the prior is effectively flat.
  The foreground-degenerate modes are then genuinely marginalised: `s` there
  is drawn from `S`, and `S` is set by the modes the foreground cannot mimic.
  That gives the beamed arm's 1.00. It is the H I-correlated part that
  matters, and that is the same in both (all-mode cross/true 0.16 vs 0.15).

  So the beamed bin 0 is not better recovery. It is the behaviour the
  README describes for marginalisation, reached by accident, because the
  beam broke a data-centred prior.

  **The zero-mean prior was tested, and it is not the fix without a beam.**
  `run_gibbs.py --f-prior-mean zero` centres the prior on zero, so `F` is
  sampled from the foregrounds' own scatter (`TAG=_f0`; 1500 samples, or
  1000 with `S` held):

  | arm, zero-mean prior | bin 0 | 1 | 2 | 3 | 4 |
  |---|---|---|---|---|---|
  | control, `S` sampled: ratio | **24.2 ± 1.9** | 1.21 | 1.06 | 0.98 | 1.00 |
  | control, `S` sampled: cross / true | 0.46 | 0.43 | 0.43 | 0.20 | 0.03 |
  | control, `S` held: power / true | **1.59** | 1.04 | 1.01 | 1.00 | 1.00 |
  | control, `S` held: cross / true | 0.19 | 0.40 | 0.42 | 0.20 | 0.03 |
  | beam, `S` sampled: ratio | 0.99 ± 0.15 | 1.12 | 0.88 | 0.65 | 1.37 |
  | beam, `S` sampled: cross / true | 0.15 | 0.07 | 0.011 | 0.003 | 0.001 |

  Sampled `F` (K², modes 0–5): control `1.7e3, 0.14, 2.5e-4, 1.3e-5,
  4.0e-6, 4.6e-6`; beam `2.7e3, 1.2, 1.9e-3, 1.7e-4, 1.4e-4, 7.9e-5`.

  Without a beam the bin-0 failure flips sign. The high-order foreground
  amplitudes are small, so `F_3`–`F_5` come out at 4e-6 to 1e-5 K² — the
  same size as the H I power in bin 0 (7.3e-6). In those directions the
  foreground prior is no wider than the signal prior, so the posterior
  splits the real foreground between `f` and `s` in roughly equal shares.
  `s` picks up foreground (power 1.6x with `S` held), `S` inflates, and the
  feedback carries it to 24x. The H I-correlated part does improve
  (cross/true 0.46 vs 0.07), which is the point of not pinning `f`, but it
  is buried. So **a Gaussian foreground prior whose variance is sampled from
  `f` itself fails at the lowest k whichever way it is centred**: centred
  on the data it projects the H I out, centred on zero it leaks foreground
  in. What would genuinely marginalise is a prior much wider than the
  signal in every foreground direction — flat, or `F` fixed well above any
  plausible H I power. That is a change to the published sampler and is
  left open.

  **With a beam both centres give the same answer** (bin 0 0.99 vs 1.00,
  bins 1–2 identical). The foreground modes the beam removes are not
  constrained by the data, so they are filled from the prior, which keeps
  `F` broad — 8e-5 K² in mode 5, ten times the bin-0 H I power — and
  neither failure mode appears. **`run_gibbs.py` therefore defaults to
  `--f-prior-mean auto`**: the data-centred prior without a beam (the
  published behaviour, unchanged), and the zero-centred one with a beam,
  which removes the double-beamed `B Uf f_mean`. The beamed results above
  were all run with the data-centred prior and stand. They agree with the
  zero-centred run.
- **The collapsed `S` step made no measurable difference.** Identical to the
  old step in bins 0–2; in bins 3–4, which are prior-dominated in both, it
  wanders more (drift 1.31 vs 0.97). The random walk predicted from the
  3-sample smoke run did not show up. The collapse is valid and stays on,
  but it is not a demonstrated fix.
- **The beamless sampler: bin 3 is measured, bin 4 is start memory.** The
  control's 1.00 in bin 4 is 0.14 or 1.18 from the other starts. The
  systematics injection runs start from the same `S` and inject the same
  H I cube, so their absolute bin-4 numbers (e.g. "1.17" in the S-held
  comparison above) are prior, not recovery. Arm *differences* there are
  unaffected (same start in both arms), and bins 0–3 stand.

**5. Deflation was not revisited.** `deflate_foreground` projects the span of
`Uf` out of a systematic's templates. With a beam the model's foreground span
is `B Uf`; by (1) the two differ negligibly for a smooth beam, but a rippled
measured beam would need the deflation done against `B Uf`. (Since tested
for ground spill, finding 9: under a beam, deflation made no difference, and
the smooth spill needs the opposite treatment.)

**6. How accurately the beam must be known — the width is forgiving, the
spectral structure is not.** (2026-10-26.) Same beamed mock (made with the
measured UHF table), fitted with a model beam that differs from it (`fit`
arm of `submit_beam_injection.sh`, `TAG=_gauss` etc.; 1500 samples, burn-in
300, zero-centred foreground prior):

| model beam | bin 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| exact (the table the mock was made with) | 0.99 ± 0.15 | 1.12 ± 0.08 | 0.88 ± 0.05 | *prior* | *prior* |
| table, 2% wider (`--beam-width-scale 1.02`) | 0.98 ± 0.15 | 1.18 ± 0.09 | 0.91 ± 0.06 | *prior* | *prior* |
| table, 2% narrower (0.98) | 1.09 ± 0.16 | 1.08 ± 0.08 | 0.86 ± 0.05 | *prior* | *prior* |
| Gaussian matched to the table (1.472 deg at 997 MHz, index 0.657; FWHM within 0.07% across the band) | **114 ± 10** | **5.0 ± 0.3** | 0.99 ± 0.06 | *prior* | *prior* |
| textbook Gaussian (1.55 deg = 1.22 lambda/D, index 1) | **147 ± 12** | **5.4 ± 0.4** | 1.06 ± 0.07 | *prior* | *prior* |
| no beam in the model (from finding 4) | **15.0 ± 0.8** | 0.31 | 0.010 | 0.06 | 0.59 |

(Ratio of the `S` chain to the true H I power; bins 3–4 are prior-dominated
in every beamed arm, see finding 4. In the beam-passed modes of bin 0 the
Gaussian arms' cross-power with the true H I is *negative*, -0.23 and -0.29:
the recovered field there is foreground.)

- **A 2% width error is harmless.** Bins 0–2 move by less than their error
  bars. The 2% beams were chosen as a plausible FWHM error. So the
  transverse shape of the main lobe does not need to be known better than
  that.
- **A Gaussian model is worse than no beam at all — 8–10x worse in bin 0.**
  Matching the FWHM to 0.07% across the band does not help. The Gaussian
  lacks the measured beam's spectral ripple, which is what leaks (finding
  1). The likely reason it is worse than nothing (not yet checked
  directly, e.g. by comparing `f` between arms): the Gaussian falls off far
  faster than the real beam outside the main lobe, so to reproduce the data
  at those `k_perp` the model has to deconvolve: `f` is inflated by `B_true / B_gauss`, and the ratio's
  frequency structure is amplified with it. With no beam the ratio is just
  `B_true`, which is at most 1. The damage sits in bins 0–1, the 17.4 MHz
  ripple's `k_par`. Bin 2 is unaffected.
- **Consequence for real data:** the beam model has to carry the true
  beam's spectral structure. The Gaussian path in this repository is only
  right for mocks made with the same Gaussian, and the README now says so.
  For MeerKLASS L-band this sharpens the open question from finding 1: the
  measured beam used here is the UHF one. Whether the UHF beam's ripple is a
  good enough model for the L-band beam's is untested. Possible tests: shift
  the model table in frequency against the mock (a ripple-phase error), or
  fit an L-band holographic model if one is available.

The new default (zero-centred foreground prior under a beam) passes the
start-offset test of finding 4. The `S` x 0.1 and x 10 chains coalesce in
bins 0–2 by samples 129–189, at 0.98 / 1.12 / 0.88, and stay apart in bins
3–4 (final ratio 0.12, 0.05).

**7. L-band: the L-band beam works, the UHF stand-in does not.**
(2026-10-27.) The L-band beam model on Ilifu is a set of azimuthally averaged
power profiles (2 MHz spacing, 0.1 deg radial steps). `build_beam_table.py`
now reads that layout. Over 960–1036 MHz its FWHM goes 1.556 -> 1.416 deg,
chromatic index **1.23** against the UHF beam's 0.63. Its ripple leaks
almost as much: **0.35 mK outside 6 modes, also at 17.4 MHz** (UHF 0.39 mK;
n=3 / 10: 0.39 / 0.05 mK against 0.43 / 0.12). The UHF numbers reproduce
finding 1 exactly. So the 17.4 MHz ripple is a property of the dish, not of
one band's model.

New mock made with the L-band beam (otherwise identical to finding 4's),
1500 samples, burn-in 300:

| model beam | bin 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| L-band (exact) | 0.97 ± 0.14 | 1.12 ± 0.08 | 0.88 ± 0.05 | *prior* | *prior* |
| UHF (the stand-in used so far) | **3.9 ± 0.5** | **3.4 ± 0.2** | 0.88 ± 0.05 | *prior* | *prior* |
| none | **12.9 ± 0.7** | 0.13 | 0.009 | 0.06 | 0.59 |

Cross-power with the true H I in the beam-passed modes (`|B|^2 >= 0.5`),
L-band model: 0.27 / 0.50 / 0.43 in bins 0–2, the same as the UHF mock
fitted with the UHF model (finding 4).

- **With the right beam, L-band behaves exactly like UHF.** Bins 0–2 agree
  with the UHF-on-UHF run to within 0.03.
- **The UHF beam is not an adequate stand-in for L-band data.** It
  overestimates bins 0 and 1 by 4x and 3.4x. That is better than no beam in
  bin 0 (13x) but worse in bin 1, where no beam *loses* signal (0.13).
  Bin 2 is unaffected in both cases. Every UHF-on-L-band caveat above
  therefore resolves to: **use the L-band beam.**
- **What this says about required beam accuracy.** A uniform 2% width error
  is harmless (finding 6); the UHF-to-L-band difference is not. The two
  beams' FWHMs differ by at most 2.5% (at the low end of the band, 0.6% at
  the top), but the difference changes with frequency and their ripples
  need not be in phase. So the model has to get the beam's *frequency*
  dependence right, not just its size. The L-band model itself is an
  approximation (2 MHz spacing, one azimuthal average for all dishes, no
  parallactic rotation). How much error of that kind is tolerable is the
  remaining real-data question; these runs bound it between "harmless" and
  "4x".

**8. How good the L-band model is: frequency sampling is fine, the
azimuthal average is not (without parallactic rotation).** (2026-10-27.)
The 1-D profiles are the azimuthal average of a full 2D L-band pattern
(Jones terms on a polar grid, 2 MHz) — checked: the two agree to 9e-5.
`build_beam_grid.py` transforms the 2D pattern straight onto the map's
`(kx, ky)` grid, and `load_beam_table` accepts the result. The pattern is
about 2.4% elliptical (FWHM along the two axes). The transfer must be
symmetric, so the odd part of the pattern is dropped; it is up to 3% of
`B(0)`, and no run here tests it (mock and model both omit it). Against the
1-D table, the 2D transfer differs by up to 1.2e-2 (rms 2.1e-3); the same
table thinned to 4 MHz and re-interpolated differs by up to 1.5e-4.

Mocks made with the unrotated 2D beam (`beam_injection_L2d`) and with the
2 MHz 1-D table (finding 7's), 1500 samples, burn-in 300:

| truth | model | bin 0 | 1 | 2 |
|---|---|---|---|---|
| 2D, unrotated | 2D (exact) | 1.01 ± 0.15 | 1.11 ± 0.08 | 0.88 ± 0.05 |
| 2D, unrotated | 1-D azimuthal average | **199 ± 24** | **3.0 ± 0.2** | 0.89 ± 0.05 |
| 1-D, 2 MHz | 1-D at 4 MHz, interpolated | 1.54 ± 0.20 | 1.17 ± 0.08 | 0.97 ± 0.06 |

(Bins 3–4 prior-dominated throughout. Beam-passed cross-power with the true
H I in bin 0: 0.26 for the exact 2D model, 0.03 for the 1-D one.)

- **The 2D path works.** Fitted with its own beam, the 2D mock recovers
  exactly what the 1-D mock did.
- **Frequency sampling is adequate at 2 MHz.** Halving the sampling moves bin
  0 by +0.5 (2.7 sigma), bins 1–2 within errors. Linear interpolation error
  falls as the square of the spacing, so 2 MHz against a finer model should
  be ~16x smaller in power. That is an extrapolation, not a run.
- **A pattern fixed on the sky is badly modelled by its azimuthal average:
  199x in bin 0.** The transfer error is only 1% at most, smaller than the
  2% width error of finding 6 that was harmless, so it is not the size of
  the error that matters. A width error keeps the beam's frequency structure
  in step at every `k_perp`, so foreground modes absorb it. The azimuthal
  structure of an offset-Gregorian beam is not in step: plausibly the ripple
  differs with azimuth (not checked directly). But a fixed orientation is
  the worst case. Parallactic rotation during a scan, and co-adding nights,
  average the pattern towards the azimuthal mean. ±90 deg of rotation
  reproduces the 1-D table to 1e-4.

**How much rotation is enough.** Mocks made with the 2D pattern averaged over
orientations within ±R (`build_beam_grid.py --rotate R`), each fitted with
the exact (rotated) grid and with the 1-D table, 1500 samples:

| truth: rotation | rms of B_truth - B_1D | 1-D model: bin 0 | bin 1 | exact model: bin 0 |
|---|---|---|---|---|
| none | 2.1e-3 | **199 ± 24** | **3.0** | 1.01 ± 0.15 |
| ±15 deg | 2.0e-3 | **165 ± 21** | **2.8** | 1.00 ± 0.15 |
| ±45 deg | 1.3e-3 | **48 ± 4** | **1.8** | 0.98 ± 0.15 |
| ±90 deg | 2.2e-5 | (not run: same transfer as the 1-D table to 1e-4) | | |

(Bin 2 is 0.88–0.89 in every arm; bins 3–4 prior.)

- **The exact model recovers every rotated truth** (bin 0 0.98–1.01), so
  `--rotate` and the 2D path are right.
- **The excess in bin 0 tracks the square of the transfer error**, roughly:
  excess / rms^2 is 4.6e7, 4.1e7, 2.7e7 for the three rows. On that
  scaling the excess falls below the bin-0 error bar (0.15) only once the
  rms is below ~7e-5, i.e. near-uniform coverage of all orientations. This
  is an extrapolation from three points, not a run.
- **For real data this is the open question.** The 1-D (azimuthally
  averaged) model is adequate only if every pixel is seen over close to a
  full 180 deg of parallactic angle, across scans and nights. If not, the
  model should be the pattern averaged over each map's actual coverage
  (`--rotate` approximates a uniform spread). Coverage that varies across
  the map is not diagonal in `k_perp` at all, so the operator here would
  itself be an approximation. Next step: the parallactic-angle distribution
  per pixel of the MeerKLASS scans. Not done; it needs the real pointing
  data.

**9. Ground spill and the beam together.** (2026-10-27.) Mock: the L-band 1-D
beam on H I and foreground, plus an unbeamed ground-spill term (spill level
0.5 K, ripple 1 mK rms at 17.5 MHz, gradient 0.3), 1500 samples:

| model | bin 0 | 1 | 2 | `g` recovered |
|---|---|---|---|---|
| beam, no ground-spill block | **150 ± 9** | **2.3 ± 0.2** | 0.89 ± 0.05 | — |
| beam + ground-spill block, not deflated | **22 ± 2.5** | 1.39 ± 0.12 | 0.91 ± 0.06 | 1.11 ± 0.02 |
| beam + ground-spill block, deflated (`--gs-deflate`) | **24 ± 2.6** | 1.39 ± 0.12 | 0.91 ± 0.06 | (not comparable) |
| ground-spill block, no beam | **14.5 ± 0.9** | 0.38 | 0.010 | 0.60 ± 0.01 |
| beam + ground-spill block + smooth template (`--gs-smooth`) | **16 ± 1.7** | 1.36 ± 0.11 | 0.89 ± 0.05 | 1.09 ± 0.01 |
| ... + smooth template with `B Uf` projected out | **22 ± 2.6** | 1.34 ± 0.10 | 0.89 ± 0.05 | 1.11 ± 0.02 |
| ... + smooth template, `g` marginalised, old preconditioner | **10.6 ± 2.9** (drift 0.66) | 1.35 ± 0.09 | 0.92 ± 0.05 | 1.06 ± 0.02 |
| ... + smooth template, `g` marginalised (`--gs-solve marginal`, the default with a beam) | **0.99 ± 0.16** | 1.15 ± 0.08 | 0.91 ± 0.05 | 1.00 ± 0.005 |
| *for reference: the same beam, no ground spill (finding 7)* | *0.97 ± 0.14* | *1.12 ± 0.08* | *0.88 ± 0.05* | — |

**Fixed (2026-11-02): marginalise `g`, and correct the preconditioner for
it.** With both, the run matches the no-spill run to within its error bars
in bins 0-2. The truth cross-correlation agrees too: 0.24 / 0.51 / 0.43
against 0.27 / 0.50 / 0.43 without spill, in modes with `|B|^2 >= 0.5`. All six
spill amplitudes come back. The smooth gradient is 0.4987 ± 0.0015
(truth 0.4975), the ripple's constant term 9.55e-4 (truth 9.58e-4) and its
gradient 2.84e-4 (truth 2.87e-4). The `sin` terms are 0 within 1 sigma. The
smooth constant term comes out at 0.34 against 1.66. At `k_perp = 0` it is
exactly degenerate with `f`, so only their sum is determined, and it does not
touch `s`. Solves average 88 matvecs, against 83 for the
uncorrected marginal solve and 69 for the joint one. The bullets below are
the route there.

**The cause: the smooth spill, not the ripple.** The mock's spill is 0.5 K
of smooth spillover plus the 1 mK ripple, and it enters *after* the beam
(far-sidelobe pickup). Without a beam the smooth part lies in span(`Uf`) and
vanishes (the README's "invisible, and harmlessly so"). With a beam the
foreground model is `B Uf f`, and an unbeamed smooth term is not in its
span at any `k_perp` where `B` departs from 1. A noise-free least-squares fit
of `B Uf f + Ug g` to the injected spill alone (scratch `gjoint.py`,
`gsmooth.py` on ilifu) reproduces the run:

| `g` templates | ripple amplitude fitted | leftover / P_HI, beam-passed modes, bin 0 |
|---|---|---|
| none | — | 373 |
| ripple only (the run above) | 1.08 (run: 1.11) | **23** (run: 22) |
| ripple + one unbeamed smooth template | — | 8e-13 |

The smooth template is the ripple's envelope, `nu^-2`, which is what was
injected, so that row is circular. Injecting the smooth spill as `nu^-1`, or
`nu^(-2.7 + 0.3 ln nu)`, and fitting with the same `nu^-2` template leaves
3e-4 and 1e-4 of P_HI: over a 76 MHz band one smooth template is enough.
An unbeamed copy of the 6 Legendre modes gets closer still (1e-11), but
both are negligible, so the single template was kept.

- **Deflation cannot fix this and did not** (24x against 22x). It removes
  the smooth part from the `g` templates, which is the opposite of what is
  needed.
- **Part of the fix: `run_gibbs.py --gs-smooth`** (default `auto`: on when a
  beam is modelled). It adds the envelope as a spectral template for each spatial
  term, with its own prior, `--gs-smooth-prior` (default 10 K; spill is ~0.5
  K, and the ripple prior of 1e-2 K would pin it to zero). It refuses
  `--gs-deflate`, which would project it out.
- **But in the sampler the fix only gets bin 0 from 22x to 16x**
  (2026-10-28), against ~1 predicted. The sampled smooth amplitudes are
  wrong: the constant term sits at 0.088 K (truth 1.66), with a posterior
  spread of 1e-5 K in a direction whose prior allows 10 K, unchanged from the
  first sample. The gradient term creeps from 0.021 to 0.024 over 1500
  samples (truth 0.50). Matvecs per solve fell from 69 to 32 when the
  template was added. Reading: the smooth template is nearly degenerate with
  `B Uf f` (exactly so at `k_perp = 0`, where `B = 1`), and the warm-started
  LGMRES solves (rtol 1e-6) meet the tolerance without moving along that
  direction. **Confirmed with `--tol 1e-9`** (2026-10-29, cancelled after
  12 samples in 22 h): every solve hit the LGMRES iteration limit, and the
  gradient term then moved ~0.003 per sample instead of ~2e-6 (0.015 ->
  0.039 over 12 samples). It would need ~150 samples, about 12 days, to
  reach the truth. The constant term still did not move. That one is
  exactly degenerate with `f` at `k_perp = 0` and harmless to `s`. So the
  conditioning is the problem, and out-solving it is not practical.
  The cleaner fix is to remove the degeneracy, e.g. a smooth
  template with its `B Uf` component projected out (deflation against
  `B Uf`, as finding 5 anticipated; the templates are then no longer
  separable).
- **Projecting `B Uf` out of the smooth template does not fix it either**
  (`beam_project`, commit 957ffce; local 9-sample test on a UHF mock with
  the same spill, 2026-10-29). It did remove the `f` degeneracy: the
  constant term, whose projected template is ~0, now samples its 10 K prior
  freely, as it should. The gradient term still sticks: -0.033 from sample 1
  on, moving ~3e-4 per sample (truth 0.50). Reading: the part of the
  template that `B Uf f` cannot fit sits in beam-passed modes, where `B Us s`
  can fit it, so the near-null direction is now `g` against `s`. The
  ripple's own gradient term shows the same thing in every run so far:
  5.6e-4 against a truth of 2.9e-4, still rising. The block-diagonal
  preconditioner has no `g`-`s` coupling, and a warm-started solve at rtol
  1e-6 of `||b||` stops before it resolves the direction.
- **Marginalising `g` is the other part, `--gs-solve marginal`** (commit
  dcc68a4; default `auto`, which picks it when a beam is modelled). The `(s, f)` system
  is solved with noise `N + Ug G Ug^T`, applied through a rank-6 Woodbury
  update to `w N^-1` (`linear_system.MarginalNoise`), and then `g | s, f, d`
  is drawn exactly. It is the same joint posterior, and the tests check that
  it reproduces the joint solve. The projection is then unnecessary, and is
  only applied with `--gs-solve joint`.
- **On its own it got bin 0 to 10.6x, still drifting** (2026-10-31). The
  smooth gradient crept from 0.072 to 0.115 over 1500 samples. Reproduced
  locally to four digits on the L-band mock. A UHF-mock local test had
  happened to converge. The cause is that the marginal system is
  `A0 - C P^-1 (wC)^T`, the old system minus a rank-6 term, while the
  preconditioner still approximated `A0`. The six directions that term
  changes were barely preconditioned, so the solver met its tolerance before
  resolving them. The near-null direction had moved, not gone.
- **The fix is a Woodbury correction to the preconditioner** (commit dcc68a4):
  `M^-1 r = u + Y K^-1 (wC) u`, with `u = M1 r`, `Y = M1 C^T` and
  `K = P - (wC) Y`. It is exact whenever `M1` is exactly `A0^-1`, which a test
  checks. One subtlety: `s` is stored as a packed real FFT, whose true
  adjoint weights the interior `k_z` planes by 2 (`rfft_adjoint_weight`). So
  `A` is not symmetric (see "`construct_A` is not symmetric" above), and the
  correction needs that weight. Locally the smooth gradient was right from the
  first sample (0.498-0.501), and the full run is the last table row.
- **The spatial shape still has to be right.** The smooth template
  inherits the ripple block's spatial terms (constant + scan gradient,
  `--gs-order`). Real spill varies with elevation and azimuth; a mock whose
  smooth spill has spatial structure outside those terms would leak in the
  same way. Not tested.

**Related but separate work — check before extending this.** Geoff's
observational analysis (outside this repository) builds its beam
transfer from the same L-band 1-D profiles, and its transfer table
matches `build_beam_table.py`'s output to 5e-5, so the two agree. The MSc
student's beam (added on ilifu since 2026-09-13) is a separate, unsampled
implementation in her own project. Decided 2026-11-02: it stays there, and
this branch, with the beam fully in the sampled model, is the one for this
repository. They are not to be reconciled. The `museek` ripple-beam
project (UHF, `~/beam_correction/NOTES.md`) shares physics, not code.

### Smaller open items

- **The sampler hard-codes `data_cube`.** The `T_gibbs` comparison needs runs
  on `inj_ref` too; parameterising this (e.g. `sampler_input = data_cube` near
  the top) is the last piece before that comparison works.
- **`mask_flagged` must match across both arms** — it moves T's high-k plateau
  between ~0.55 and ~0.95.
- **High-k bins sit at tau_int ~ 100, ESS 7–13.** ~10x more samples would be
  needed, but the data is noise-dominated there anyway, so it buys little.
- **No beam in the simulation.** The MeerKAT primary beam is ~1 deg FWHM
  ≈ 26.6 Mpc at this redshift, about 3.3 voxels. The real data is smoothed on
  scales where the simulated cube still has full power, so the two P(k) curves
  will diverge at high k⊥ for reasons unrelated to the sampler. Decide whether
  to convolve before using `Fastbox_Pk_cropped.npy` as a truth curve.
- **`T_sys` is now 16 K**, from Wang et al. (2021) Table 1. Earlier runs used
  30 K; the switch lowered the noise by (30/16)² ≈ 3.5x, which materially
  changes the weighting between data and prior. Any comparison against a
  pre-2026-08 run is not like for like.
- **Light-cone approximation.** `Lx`/`Ly` use a single `D_M` at the midpoint
  redshift, but 21 deg subtends 465 Mpc at z = 0.32 and 647 Mpc at z = 0.46.
  Fine for a prior; revisit for precision P(k).
- ~~**`3_pca_transfer_function.ipynb` uses a different grid**~~ — removed
  2026-11-05. The PCA + transfer-function comparison in
  `1_end_to_end.ipynb` and `scripts/pca_benchmark.py` both use the sampler's
  own k-bins.

### Known landmine

**`Us` breaks on an odd number of frequency channels.** `fft.irfftn` in
`imgibbs/linear_system.py` has no `s=` argument, so it infers the last-axis
length and always returns an even count. Dormant at 250 and 500 channels;
silently drops a channel if you re-channelise to an odd number. Pinned by
`test_Us_loses_a_channel_on_an_odd_count` so the behaviour cannot change
unnoticed.

---

## Future grid options (measured 2026-08-13, not acted on)

Cropping *tighter*, accepting a little loss, is the direction that helps.
Brute force over all 18,331,840 sub-rectangles of the (133, 73) pixel grid:

| keep ≥ | best fill | retained | crop | shape |
|---|---|---|---|---|
| 100% | 59.11% | 100.00% | `[33:103, 14:59, :]` | (70, 45, 500) ← current |
| 99% | 65.18% | 99.04% | `[33:102, 17:58, :]` | (69, 41, 500) |
| 95% | 73.61% | 95.08% | `[35:100, 20:57, :]` | (65, 37, 500) |
| 90% | 79.52% | 90.21% | `[35:99, 22:55, :]` | (64, 33, 500) |

**But the footprint is a diagonal band** (constant-elevation drift scan, so it
is tilted in RA/Dec by a fixed angle), which is why a rectangle fits it so
poorly. Shearing the grid — shifting y by one pixel every N rows, **pure integer
re-indexing, no interpolation** — fits it far better:

| shear dy/dx | fill @ 99% kept | fill @ 95% kept | shape @ 99% |
|---|---|---|---|
| 0.00 | 65.18% | 73.61% | (69, 41, 500) |
| 0.20 | 84.74% | 92.46% | (68, 32, 500) |
| **0.25** | **88.78%** | **95.43%** | **(67, 31, 500)** |
| 0.30 | 87.61% | 95.22% | (68, 31, 500) |
| 0.40 | 77.64% | 86.58% | (68, 35, 500) |

At dy/dx = 0.25 (one pixel every four rows) fill goes **59% → 89%** keeping 99%
of the data, and the grid shrinks to 1,038,500 voxels — **34% fewer than now**.
Inpainted volume would drop from 40.8% to ~11%, roughly the regime the
inpainting was actually designed for. It improves the inpainting problem and the
runtime at once, and is a much cheaper fix than reworking `S_samp`.

**Two things to get right before using it.**

1. **The k-binning must use the sheared metric.** Shearing the sampling lattice
   shears the reciprocal lattice, so grid modes no longer have
   |k| = √(kx² + ky² + kz²) — roughly kx → kx − a·ky. Both binners here assume
   a diagonal metric and take only `(Lx, Ly, Lz)`. Skip this and the binning is
   silently wrong in exactly the way the old cubic `box_dims` was.
2. **`round(0.25·i)` is a staircase, not a true shear**, so there is a residual
   ±0.5 pixel jitter between row groups. That is well under the ~1 deg beam
   (3.3 voxels), but it is a real distortion and should be checked rather than
   assumed harmless. A true shear needs interpolation, which correlates the
   noise.

---

## Changelog

### 2026-12-30 — the one-map stall was LGMRES stagnation

The solve that stalled with flagged channels and all four systematic blocks
(next entry, "Why D is not in run 1") was neither the model nor the
preconditioner: SciPy's LGMRES Krylov space per restart (`inner_m` 30,
`outer_k` 3) stagnates on it. Local tests on that setup (1 dish, averaged
path, 5% of channels flagged, the four blocks):

| | per solve | |
|---|---|---|
| `inner_m` 30, `outer_k` 3 (SciPy default) | residual flat at ~1.4e-5 for 150 restarts | never converged |
| the same, all 6 foreground modes exact in the preconditioner | flat at 4e-6 | never converged |
| `inner_m` 60, `outer_k` 10 | 7-12 restarts | converged |
| **`inner_m` 150, `outer_k` 10** | **2-4 restarts, median 207 matvecs** | **10/10 converged** |

The operator was ruled out too: the Woodbury matrix `P` has condition
number 6.8e3 with or without flags, and `N'^-1 y` is accurate to ~1e-13 on
data-like vectors. **The defaults are now 150 and 10** (`sampler.INNER_M`,
`OUTER_K`; `--lgmres-inner-m`, `--lgmres-outer-k` in `run_gibbs.py` and
`run_multidish.py`). It speeds up unflagged runs as well: the same setup
without flags takes 62 matvecs per solve instead of 157 (15.6 against
87 s/sample). Memory: one solve-length vector per inner iteration, ~6.5 MB
here, so ~1 GB more; peak 4.6 GB for one dish. Every chain before this
used 30 and 3; where they converged, the result is the same.

**Tried first and dropped: projecting `B Uf` out of every systematic
template.** It made the solve converge (52 matvecs) and is exact in the
model's span, but not with the priors: the removed part moves into `f`,
whose prior was not built for it. In a paired test (no flags, same seed, 30
samples) the foreground variance ran away (mode 0 2.7e8 against 2e4) and
P/truth in bins 0-2 went to 100, 6.2, 2.7 against 6.5, 1.3, 1.7. The same
failure as the multi-dish attempt of 2026-12-15. Projecting the gain block
alone left bins 1-7 alone but moved bin 0, and did not cure the stall.

What it does not fix: the averaged-map arm D on the *flagged* 8-dish mock.
There the plain noise-weighted average switches each dish's systematics on
and off at that dish's flags, which no template set fits; only an average
over the common unflagged set is in the templates' span, and that is not in
the code (it was a scratch test, and it stalled -- now, presumably, it
would not). A flagged D needs that average added first.

### 2026-12-30 — multi-dish runs on ilifu: run 1 and the no-flag baseline

Two Slurm arrays from `scripts/submit_multidish.sh`: 8 dishes, 2000
samples, ground spill + 1/f + leakage + gain per dish, no atmosphere, mock
seed 0, `--mock-del-t` 1000 s (the default), burn 500 below (50 for A).
**Run 1** has the default flags (5% of channels and 3 scan rows per dish);
the **baseline** is the same mock with none (`--channel-frac 0 --drop-rows
0`), so that the averaged-map arm D can run at all (below). Numbers are
posterior median and 16-84% of P(k) over the injected H I's P(k), split-
chain R-hat per run. Bins 8-11 are beam-invisible and never converge; they
are left out.

| bin | k [Mpc⁻¹] | joint, no flags | average, no flags | joint, flagged (run 1) | 1 dish, 2x noise (`snr05`) |
|---|---|---|---|---|---|
| 0 | 0.055 | 0.94 [0.69, 1.27] | 1.30 [0.95, 1.78] | 0.63 [0.40, 0.91] | 0.49 [0.18, 0.99] |
| 1 | 0.078 | 0.97 [0.81, 1.14] | 1.00 [0.81, 1.20] | 1.03 [0.87, 1.23] | 0.87 [0.53, 1.19] |
| 2 | 0.111 | 1.18 [1.03, 1.35] | 1.21 [1.08, 1.36] | 1.14 [0.99, 1.32] | 0.81 [0.59, 1.12] |
| 3 | 0.158 | 0.96 [0.84, 1.14] | 0.93 [0.80, 1.05] | 0.98 [0.86, 1.17] | 1.17 [0.92, 1.49] |
| 4 | 0.224 | 1.00 [0.88, 1.14] | 1.01 [0.89, 1.14] | 1.02 [0.89, 1.16] | 1.31 [1.07, 1.56] |
| 5 | 0.318 | 0.83 [0.73, 0.93] | 0.81 [0.73, 0.91] | 0.80 [0.70, 0.90] | 0.77 [0.56, 1.03] |
| 6 | 0.452 | 0.81 [0.71, 0.96] | 0.76 [0.65, 0.88] | 0.88 [0.77, 1.04] | 0.59 [0.45, 0.79] |
| 7 | 0.643 | 0.75 [0.67, 0.86] | 0.72 [0.62, 0.87] | 0.75 [0.67, 0.86] | 1.33 [0.93, 1.65] |

(S started at the expected power, `x1`; the `flat` starts agree.)

![P(k)/truth, bins 0-7. Left: joint fit against the averaged map, same mock, no flags. Right: the joint fit with and without flags, and one dish at 2x the noise rms.](figures/multidish_pk_x1.png)

`figures/multidish_pk_x1.png` (above) and `figures/multidish_pk_flat.png`,
with PDFs beside them; error bars are the 16-84% interval. Medians of every
run:

| run | n | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | max R-hat, bins 0-5 |
|---|---|---|---|---|---|---|---|---|---|---|
| run 1 A joint | 150 | 1.11 | 1.05 | 1.23 | 1.04 | 0.99 | 0.84 | 0.84 | 0.83 | 1.89 |
| run 1 A average | 150 | 0.87 | 1.10 | 1.17 | 1.04 | 1.08 | 0.92 | 0.77 | 0.79 | 1.11 |
| run 1 B x0.5 | 1500 | 0.61 | 1.07 | 1.09 | 0.96 | 1.02 | 0.77 | 0.89 | 0.79 | 1.07 |
| run 1 B x1 | 1500 | 0.63 | 1.03 | 1.14 | 0.98 | 1.02 | 0.80 | 0.88 | 0.75 | 1.08 |
| run 1 B x2 | 1500 | 0.71 | 1.08 | 1.13 | 0.95 | 0.99 | 0.78 | 0.89 | 0.75 | 1.06 |
| run 1 B flat | 1500 | 0.63 | 1.03 | 1.14 | 0.93 | 1.01 | 0.80 | 0.89 | 0.78 | 1.06 |
| run 1 C x1 | 1500 | 0.59 | 1.07 | 1.17 | 0.94 | 0.97 | 0.77 | 0.92 | 0.82 | 1.10 |
| run 1 C flat | 1500 | 0.64 | 1.07 | 1.11 | 0.94 | 1.03 | 0.78 | 0.94 | 0.75 | 1.10 |
| no flags B x1 | 1500 | 0.94 | 0.97 | 1.18 | 0.96 | 1.00 | 0.83 | 0.81 | 0.75 | 1.09 |
| no flags B flat | 1500 | 0.91 | 0.95 | 1.17 | 0.91 | 1.00 | 0.83 | 0.82 | 0.78 | 1.07 |
| no flags D x1 | 1500 | 1.30 | 1.00 | 1.21 | 0.93 | 1.01 | 0.81 | 0.76 | 0.72 | 1.03 |
| no flags D flat | 1500 | 1.30 | 0.99 | 1.23 | 0.95 | 0.99 | 0.82 | 0.83 | 0.75 | 1.12 |

What it shows:

- **On the same data, the joint fit is no more precise than fitting the
  noise-weighted average map.** Without flags, B and D agree in bins 1-7
  and their intervals are the same width (16-84% over the median, bins
  1-7: 0.24-0.34 joint, 0.22-0.39 average). Per-dish beams that differ by
  ~1% in width and per-dish systematics of tens of mK do not cost the
  average map anything measurable at this noise level.
- **Bin 0 is the one difference**: joint 0.94, average 1.30, about 1σ
  apart on the same realisation. A hint that the average map leaves some
  low-k residual (each dish's systematics switching at its own flags and
  mask edges, under one template set), not a result.
- **The joint fit's advantage is that it runs with flags.** The averaged
  arm stalls when channels are flagged (below); the joint fit, where no
  channel is flagged in every dish, does not. Flags cost the joint fit in
  bin 0 only: 0.94 without, 0.63 with, interval 0.61 → 0.80 of the median;
  bins 1-7 do not move.
- **Bins 5-7 at ~0.8** appear in every arm, A (identical dishes, no
  systematics) included: a beam effect, not the systematics or the joint
  model.
- **C == B**: giving every dish the array-mean beam costs nothing at 1%
  width scatter. **A joint == A average** within its (short) chains, as the
  exact checks say it must.
- **The comparison with one dish is not like for like.** The single-dish
  `snr05` chains (job 14611839) used `del_t` = 256 s; the multi-dish mocks
  use 1000 s for the combined array, so the one dish has 2x the noise rms,
  and its mock has no gain block. Its intervals are ~2x wider (bins 1-5:
  0.38-0.76 of the median against 0.24-0.34) mostly for that reason. Bin 6
  is low in every single-dish start (0.11-0.59) and not with 8 dishes;
  whether that is the sensitivity or the dishes cannot be told apart here.
  A fair comparison needs a one-dish chain at `--mock-del-t 1000` with the
  same four systematics.

**Convergence.** R-hat ≤ 1.12 in bins 0-5 for every B, C and D run. B flat
has bins 6-7 at 1.4 in both arrays (the same chain seed, 104): treat those
two bins in that run as unconverged. The A arms ran 200 samples (they carry
no systematics and are only an exactness check), too few for R-hat to mean
much (A joint bin 3: 1.89).

**Why D is not in run 1, and the one-map solver.** The averaged map of a
flagged multi-dish mock switches each dish's systematics on and off at that
dish's flags: 54 mK rms, 250-5000x P_HI in every bin, which no template set
fits. Averaging over the common unflagged set puts it back in the span of
the templates (residual ~0), but the solve still stalls. Local one-dish
tests (lgmres capped, matvecs per solve) traced it to the one-map solver
itself, not to averaging: `run_chain`, or the joint code with one dish,
stalls (median 4658 matvecs) with fully flagged channels and all four
blocks; each block alone converges with flags (ground spill + gain slowly,
608), all but gain converges (13-14 outer iterations), and nothing stalls
without flags. Near-degeneracies accumulate (smooth ground spill; gain ≈ a
constant times the smooth sky; gain against 1/f, overlap 0.999) and the
Woodbury preconditioner is not exact under flags. The joint fit escapes it
because no channel is flagged in every dish. The averaged beam is not the
cause (0.05 mK rms mismatch). **Since found and fixed: LGMRES stagnation,
see the entry above.** `--array=8-9` runs D; with
`EXTRA="--channel-frac 0 --drop-rows 0"` it runs as the baseline did.

**`gain_reference` counted flagged zeros** as data (fixed in PR #8: a
weighted fit to the unflagged channels; identical when nothing is flagged).
With 2 of 40 channels flagged the reference was off by up to 0.23 K on a
0.54 K sky. Run 1 used the old one; with the gain injected at 1e-3 rms the
error is ≤ ~0.2 mK, under the 0.46 mK H I rms. The baseline has no flags
and is unaffected. The fix does not cure the stall.

**Cost on ilifu** (8 CPUs, 2000 samples): run 1 B and C 28-47 h, A < 1 h;
baseline B 35-38 h (64-67 s/sample, median 54 matvecs per solve), D 14-22 h
(25-40 s/sample, 87 matvecs). One solve in D flat (sample 761) hit
`--maxiter`; none in B.
`submit_multidish.sh` now asks for 6 days.

**Reproduce the numbers and the figure.**
`multidish_summary.py ROOT --burn 500 --json pk.json` once per output root
(add `--match 'snr05_*'` for single-dish runs; the A arms need `--burn 50`),
then `multidish_figure.py pk.json --prior x1` (or `flat`) writes
`multidish_pk_<prior>.{png,pdf}`: joint against average without flags, and
the joint fit with and without flags against one dish. The trace files
stay on ilifu; the JSON for all 16 runs is ~30 kB and is not committed.
The figures in `docs/figures/` were made this way.

**Open:** a fair one-dish comparison at `--mock-del-t 1000` (running,
ilifu job 14862311); D with flags, which needs a common-mask average
before the (now converging) one-map solve can help (entry above); and
whether `--tol 1e-6` is enough for bin 0 (not yet checked).

### 2026-12-15/16 — multi-dish joint fit (branch `multidish`)

`imgibbs.multidish` fits several dishes at once: one H I sky `s` and one
foreground `f`, seen through each dish's own beam, mask, noise level and
systematics, `d_i = w_i (B_i (Us s + Uf f) + Ug g_i) + n_i`. Each dish's
`g_i` is integrated out (`MarginalNoise`, per dish), so the solve is for
`(s, f)` only and its size does not grow with the number of dishes; the
normal operator is `sum_i B_i N'_i^-1 B_i`. `g_i` is drawn dish by dish
after the solve, and `S`, `F` exactly as in `run_chain`. The preconditioner
is the one-dish one on an "effective dish" (noise-weighted
`sum B_i^2 / N_i`), except for its exact-mask foreground block, summed over
the dishes (see below), plus the stacked Woodbury rows of every dish. `scripts/run_multidish.py` runs it on a
multi-dish mock (`make_multidish_mock`: per-dish beam width and ripple
phase/amplitude, per-dish noise level, channel and scan-row flags, and each
systematic a mix of an array-common and a per-dish part, `COMMON_FRAC`), or
the same mock as one averaged map through `run_chain` (`--fit average`).
`scripts/submit_multidish.sh` is the Slurm array; `multidish_summary.py`
reads it back.

**Exact checks** (`tests/test_multidish.py`): with identical dishes the
joint `A` and `b` equal `construct_A` / `construct_b` for the noise-weighted
mean map, to machine precision; a one-dish joint chain reproduces
`run_chain` on the full grid (same F, same matvec counts).

**Threads.** FFTs now go through `imgibbs._fft` (scipy.fft with
`workers`, from `IMGIBBS_FFT_WORKERS` or `SLURM_CPUS_PER_TASK`); 3.7x on a
full-grid `rfftn` with 8 workers. And **BLAS must get one thread**: with
OpenBLAS at 12 threads lgmres's small vector operations ran ~50x slower
than at 1 (oversubscription), which is what made the first 4-dish run
look hung. `submit_multidish.sh` sets `OPENBLAS/OMP/MKL_NUM_THREADS=1`; the
older submit scripts set nothing, so earlier Ilifu runs may have paid this.

**Solver: the exact foreground block must be summed over dishes.** The
first version built the preconditioner's exact-mask foreground block
(`MaskedForegroundBlock`) for one "effective dish" (noise-weighted mean beam
and mask). With per-dish flags and beams that is wrong enough to stall
any per-dish template the beamed foregrounds almost reproduce -- the smooth
ground spill, the atmosphere: the Woodbury correction
`K = P - (w C) M1 C^T` is then the small difference of two ~1e10 terms and
the approximate `M1` gets it wrong. Ground spill alone, 4 dishes, first
solve: 1 dish 157 matvecs; 4 identical dishes without flags 26; 4 dishes
with their own beams and spill, no flags, 469; the same with their own
flags, > 1240 (never converged). `summed_foreground_block` builds each
dish's block and adds them (the data part is kept apart from `F`), exact in
every dish's mask, beam and noise; tested against the joint operator. The
same ground-spill solve then takes **32 matvecs**. Default; `--fg-block
effective` restores the old one. Cost ~30 s per dish to build, once.

The single-dish cure for a near-degenerate template (finding 9: project
`B Uf` out of it, `beam_project`) is NOT available here. With one dish it
is an exact reparametrisation; with several, `f` is shared while each dish
has its own beam and amplitudes, so dish `i` would need `f - c_i g_i`: the
projection gives every dish foreground freedom of its own. Tried on the way:
the first sample's foreground variance came out at ~1e10 against ~5e3 and F
ran away, with or without restricting it to the low modes or to where the
beam passes > 0.3.

**Shared systematic blocks** (`DishStack(shared=(basis, H))`,
`--shared-systematic`): one set of amplitudes common to every dish,
marginalised by a second Woodbury step on top of each dish's own; exact
draws of `h` then `g_i | h`; tested equal to a single update over all the
amplitudes. A block may be both shared and per dish (array-common part plus
each dish's deviation, split by the priors). Ground spill can now be
modelled as `gs_ripple` and `gs_smooth` separately.

**The atmosphere is not modelled** (decided with Geoff, 2026-12-16). The
data are calibrated by selfcal (museek `gain_selfcalibration_plugin`), which
removes each receiver's time mean and a polynomial baseline in time; at
constant elevation that takes the atmosphere out, and the point-source
calibration models it explicitly. It was also the one block nothing made
work: per dish, shared, or left to `f`, the solve stalled (1e-6 to 6e-4) or
F inflated. The mock's 0.3 K session steps with 1.5-pixel edges are mostly
high `k_perp`, where the beam passes little; that is what an unbeamed
template with a flat spectrum costs, and the calibrated data do not have it.

**Ground spill per dish works once the dishes differ realistically.** The
mock's per-dish smooth spill was ~0.35 K (half the variance of a 0.5 K
spill); Geoff expects tens of mK (different ground under each antenna), so
the mock now has an array-common 0.5 K smooth spill plus each dish's own,
std `--spill-scatter` 30 mK. 4 dishes, ground spill + 1/f + leakage + gain,
3 samples each:

| model | matvecs per solve | F |
|---|---|---|
| per dish, smooth prior 10 K (default) | 123, 94, 94 | sane |
| per dish, smooth prior 1 K | 122, 124, 94 | sane, identical |
| smooth shared, ripple per dish | 122, then > 1872 twice | runs away (1e12) |
| smooth shared + per dish (0.1 K), ripple per dish | 124, 188, 219 | sane |

The shared-only model fails because nothing absorbs each dish's own 30 mK;
the hierarchical one works but costs more than plain per-dish blocks. With
0.35 K per dish the per-dish model had stalled near 1.5e-6. **Default: every
block per dish, no atmosphere.**

**The tolerance matters for bins 0-2.** The same solve (4 dishes, the four
blocks) stopped at a relative residual of 2.9e-6 instead of 7e-7 gave
P(k) 1.85x, 1.38x, 1.12x in bins 0-2 (bins 3+ within 0.1%), and `f` off by
0.5-5 `sqrt(F)`; at 9.6e-5, 21x in bin 0. A chain whose solves stall just
above `tol` biases the lowest bins and, through `f`, inflates F. `--tol`
stays 1e-6, and a solve that does not reach it is logged
(`--solve-log-every` shows the residual). Worth checking whether 1e-6 is
itself enough for bin 0 in the one-dish chains.

**Cost** (laptop, 12 cores, BLAS 1 thread, FFT 12 workers; ground spill,
1/f, leakage and gain per dish, 6 Legendre modes, 12 k-bins, 6 samples):
**8 dishes 79 s/sample** (median 107 matvecs, all solves converged), peak
memory 9.0 GB; 4 dishes 5.5 GB. Roughly linear in the dish count, so 16
dishes would be ~160 s/sample: 2000 samples > 72 h. The first run is
therefore **8 dishes, 2000 samples** (~44 h). Building the summed
foreground block takes ~4 min at 8 dishes. Without ground spill (1/f,
leakage, gain only) 8 dishes ran at 33.5 s/sample. **Do not run more than
two of these at once on a 16 GB machine**: four 4-dish runs together
crashed WSL twice (out of memory).

### 2026-12-15 — atmosphere and multiplicative gain blocks

Two more systematics, as mock terms (`make_mock(systematic='atmosphere')`,
`'gain'`) and as model blocks (`run_gibbs.py --atmosphere`, `--gain`). Both
go in the same `g` as the other three and work with the marginal `g` solve.
`systematic='all'` still means ground spill + 1/f + leakage
(`mock.ALL_SYSTEMATICS`), so every earlier `'all'` command is unchanged, and
the new systematics draw from streams of their own, so adding them does not
move the existing draws.

- **Atmosphere** (`atmosphere_basis`, `atmosphere_cube`): ~2 K at zenith x
  airmass, smooth in frequency (index 0 by default), not beamed. Each
  observing session (default: three strips across the scan at el 41.5 / 32 /
  41.5 deg, soft overlapping edges) has its own level, plus a weather drift
  along the scan (Legendre order 1, 10 mK). The templates are the sessions'
  shares of each pixel x the scan polynomial: 6 amplitudes, in K. Without a
  beam the foreground absorbs it exactly (tested), so `--atmosphere` refuses
  to run without one.
- **Gain** (`ModulatedBasis`, `gain_basis`, `gain_reference`,
  `deflate_per_pixel`): `gamma(x, nu) x T`, gamma a 1/f process in scan x
  frequency (the 1/f KL modes, not deflated), T the beamed sky. In the mock T
  is the true beamed sky; in the fit it is the data's per-pixel projection
  onto the foreground basis (`--gain-ref data`; `mock` for the truth).
  Amplitudes are fractional. `--gain-deflate auto` mirrors `--onef-deflate`.

**Injection arms** (laptop, 2026-12-15): Gaussian 1.5 deg beam in mock and
model, 6 Legendre modes, 12 k-bins, mock seed 0, ONE chain of 80 samples
each, median over samples 20-79, P(k) over the all-mode truth (beam-visible
modes make bins 2-4 differ from 1 in the control too -- compare to the
control, not to 1):

| arm | bin 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| control (nothing injected) | 1.23 | 1.22 | 1.48 | 1.74 | 2.39 | 1.01 | 0.76 | 0.93 |
| atmosphere, not modelled | 1.28 | 1.21 | 1.52 | 1.75 | 2.39 | 1.01 | 0.76 | 0.93 |
| atmosphere, `--atmosphere` | 1.53 | 1.35 | 1.77 | 1.85 | 2.56 | 1.25 | 0.91 | 1.01 |
| gain (1 mK), not modelled | **20.4** | 2.66 | 1.83 | 1.70 | 2.36 | 1.00 | 0.76 | 0.93 |
| gain, `--gain` | 1.12 | 1.19 | 1.63 | 1.54 | 2.11 | 1.04 | 0.89 | 0.83 |
| gain, `--onef` only | 1.12 | 1.18 | 1.63 | 1.55 | 2.11 | 1.04 | 0.89 | 0.83 |

What this says, at the depth one short chain per arm allows:

1. **An unmodelled gain error is as damaging as unmodelled 1/f under a
   beam** (bin 0 20x; the 1/f equivalent was 35x on 2026-11-12), and the
   block removes it. Gain amplitudes recovered to 1-9% of truth.
2. **On the mock sky the gain block is the additive 1/f block.** The mock
   sky is a 3.6 K monopole (mostly CMB) with only 10 mK rms of spatial
   structure over the 21 x 13.5 deg map, so `gamma x T` is `gamma x
   constant`: template overlap 0.999, and `--onef` alone gives the same
   P(k) to two decimals. The block only becomes distinct on a sky with real
   spatial structure (bright sources, a Galactic gradient) -- and the real
   L-band sky is likely much more structured than this mock. Not checked
   here; worth doing before reading anything into gain-vs-1/f comparisons.
3. **The atmosphere did no damage even unmodelled** with this Gaussian
   beam: ~0.3 K session steps with 1.5-pixel edges are mostly absorbed by
   `B Uf f`. Modelling it moved bins 0-2 up 10-25%, within what one 80-sample
   chain can resolve. Its session levels are not identifiable (the common
   level sits in `f`'s k_perp = 0 mode; recovered 0.10 / 0.47 / 0.10 K
   against 1.64 / 1.91 / 1.64 K), but the summed cube is recovered to
   2.4 mK of 289 mK. Not yet tested with the measured L-band beam, where
   the smooth ground spill DID need modelling (finding 9).

**A latent bug fixed on the way: the 1/f KL basis was not reproducible
across processes.** The 1/f covariance is circulant, so its eigenvectors are
exactly degenerate cos/sin pairs and `eigh` returns any rotation within
each pair (the "swapped modes" trap noted on 2026-11-14). A mock reloaded
in another process rebuilt a rotated basis, and even the TRUE `g` left a
0.67 mK residual against a 1 mK systematic. `_kl_modes` now replaces each
degenerate group by a basis fixed by its span (`_canonical_eigenvectors`);
the cross-process residual is 4e-18 K. The span is unchanged, so earlier
chains are statistically unaffected, but saved 1/f `g` traces from before
this commit are in an arbitrary rotation of today's basis. An odd number of
KL modes splits a pair and now warns.

Cost, same machine with five chains sharing 12 cores: control 10 s/sample,
atmosphere 18-21 s, gain 12-15 s; alone with 4 threads, `--onef` 4.3 s.

### 2026-11-05 — mock data throughout

- **`imgibbs.mock`** builds every term of the data model from public inputs:
  FastBox H I (`generate_hi_mock`) and foregrounds (`ForegroundModel`:
  synchrotron + point sources with Santos et al. 2005 angular spectra and a
  spatially varying power-law index, plus the CMB), ground spill / 1/f /
  leakage from `imgibbs.systematics`, a Gaussian beam, radiometer noise and a
  parametric drift-scan footprint. One seed per component, spawned from a
  master seed; the global NumPy state FastBox uses is saved and restored.
  The foreground lies inside the 6-mode Legendre span to ~1e-10 K, beamed or
  not, and is ~40x the H I rms.
- **`imgibbs.sampler.run_chain`** is the sampling loop lifted out of
  `run_gibbs.py`. Verified bit for bit against the previous `run_gibbs.py`
  (P(k), F and g traces and matvec counts, 3 samples each) in three
  configurations: plain, joint ground spill, and beam + ground spill with the
  marginal g solve.
- **`S` now starts at the expected power**, the mean binned power of 8 H I
  realisations independent of the one in the data (`expected_hi_power`),
  built on the run's own k-bins (`signal_prior`). It used to be the power of
  the injected realisation itself, so every chain started at the answer.
  The expected power is within cosmic variance of the truth (3–8% per bin on
  this grid), so `--S-start-scale 0.1` / `10` is still the test of whether a
  bin is constrained.
- `run_gibbs.py` samples a mock by default (`--mock-*` options; the mock is
  written to `<out>/mock.npz`), or `--data` for your own cube. The S/grid
  consistency check is gone with the shipped `S`: `S` is now built on the
  bins the run derives. `--burn` sets where the saved posterior-mean maps
  start.
- The injection scripts (`systematics_injection.py`, `beam_injection.py`,
  `systematics_report.py`, `pca_benchmark.py`) and `fg_precond_spectrum.py`
  take their H I, foreground and footprint from `mock.injection_base`.
- Notebooks: `1_end_to_end.ipynb` (new) runs mock → sampling → results and
  compares with PCA + transfer function; `4_systematics.ipynb` is now
  `2_systematics.ipynb`, with its k-bins and H I generated in place. The
  real-data notebooks 1–3 and every file in `data/` were removed;
  `load_l2021_cube` and `FOOTPRINT_CROP` are gone from the package.
- **End-to-end result** (`1_end_to_end.ipynb`, beam 1.5 deg + ground spill in
  mock and model, marginal g solve, 300 samples, burn 100; 9.5 s/sample on
  the laptop). Posterior median / true, bins 0–4: **0.78 (+0.10/−0.08),
  1.08, 0.81 (±0.06)**, then 0.96 and 1.08 in the prior-dominated bins 3–4.
  Ripple amplitudes recovered to 0.1% (pulls < 1.6). `<s>` correlates 0.48
  with the beamed H I. PCA + injection T(k) on the same data: 1.14, 1.17,
  0.25 (bin 2 noise-dominated after the beam correction). **Not converged:**
  tau 5–15 in bins 0–2 (a lower bound on 200 draws; bin 2 drifts 1.0 → 0.75
  → 0.85 across the chain), so bins 0 and 2 at ~0.8 are not yet a finding.
- **Start-scale test, same configuration, 2000 samples, burn 300** (ilifu,
  seed 1, `S` started at 0.1x / 1x / 10x the expected power). Bins 0–2 reach
  the same posterior from all three starts (median ratio x10/x0.1: 1.003,
  1.000, 1.000; the 0.1x and 10x traces first cross at samples 41, 279 and
  958). Bins 3–4 stay where they start (ratio 4.3 and 22), as the Fisher
  forecast said. Posterior / true, bins 0–2: **0.86 (0.75–0.98), 1.08
  (1.01–1.17), 0.82 (0.76–0.88)**; tau 40 / 32 / 22, ESS 43 / 54 / 78.
- **Bin 2's 0.82 is the truth being anisotropic, not the sampler.** With a
  beam, `S` is drawn from the beam-visible modes (low `k_perp`, so high
  `k_par`). FastBox's H I is not isotropic within a bin: RSD and the
  `sigma_nl` damping depend on `mu`, and in bin 2 the visible modes carry
  **0.774x** the bin-average power (0.76 ± 0.03 over six other
  realisations; bin 1 1.01, bin 3 0.82). Against that, bin 2 recovers
  **1.06**. Bin 0 has every mode visible, so its 0.86 stands (1.3 sigma
  low, ESS 43). The end-to-end notebook now plots both truths. Comparing
  the two is a test of the mock's isotropy, not of the method. On the sky
  the same applies: a beamed, collapsed `S` step measures the power of the
  modes the beam leaves, which in a bin with anisotropic power is not the
  bin average.
- **All three systematics at once.** `make_mock(systematic='all')` sums
  ground spill, 1/f and leakage, each from its own random stream;
  `imgibbs.CompositeBasis` stacks their template blocks into one `g`
  (`run_gibbs.py --groundspill --onef --leakage`). The model's 1/f block is
  deflated against the foreground span; the injected 1/f is not.
  - **Ground spill and leakage are degenerate on this band**: overlap
    (largest principal-angle cosine over the footprint) 0.993. At RM 1000
    the leakage completes 3.0 cycles over 971–1023 MHz, the 17.5 MHz ripple
    2.97, and their spatial templates share the constant and a gradient. The
    data fix the sum; the prior splits it. The deflated 1/f overlaps each at
    ~0.74. The injected 1/f is 99% inside the foreground span (1 mK rms,
    0.011 mK after a 6-mode smooth fit).
  - End-to-end notebook, beam + all three in mock and model, 300 samples,
    burn 100: **35 s/sample** (median 88 matvecs, against 32 with ground
    spill alone). Systematics recovered to 6% rms (0.09 of 1.49 mK, smooth
    part removed); ground spill + leakage sum to 8%. Posterior / true, bins
    0–2: 1.40 (+1.09/−0.26), 1.06, 0.82 (1.40, 1.05, 1.05 against the
    visible-mode truth). **Bin 0 starts at ~4x and takes ~180 samples to come
    down**, so burn 100 leaves part of the descent in (tau 25, ESS 8). The
    likely mechanism is the 0.7% of the leakage the ripple does not span:
    it sits at bin 0's `k_par`, is held only by the 10 mK prior, and trades
    against the signal there (cf. "The `S` step steals from `g`").
    Modelling ground spill alone on the same mock puts bin 0 at 33x after 25
    samples.
  - **Start-scale test, all three systematics, 2000 samples, burn 300**
    (ilifu, 2026-11-05/06, seed 1 for all three starts, 17–28 s/sample,
    median ~85 matvecs). Bins 0–2 reach the same posterior from 0.1x, 1x and
    10x (max/min of medians 1.012, 1.002, 1.001); bins 3–4 stay where they
    start (6.1 and 24). Posterior / true: **1.24 (1.03–1.47), 1.05
    (0.96–1.11), 0.815 (0.76–0.88)**; against the visible-mode truth 1.24,
    1.03, **1.05**. tau 20–36 in bins 0–2. So the 300-sample notebook's
    bin 0 tail was burn-in, as read. With all three systematics bin 0
    settles about 1 sigma high, ~0.4 above the ground-spill-only value (0.86),
    consistent with the near-degenerate ground-spill/leakage direction
    trading some power into bin 0.
  - Longer chains for paper figures (2026-11-06, ilifu job 14573453): same
    configuration, 5000 samples, burn 500, four independent seeds, started at
    0.5x / 1x / 2x the expected power and at a flat spectrum with the
    expected geometric-mean amplitude (`--S-start flat`).
    Cancelled after ~2.7 h (~300 samples per chain) to move to 12 k-bins;
    resubmitted as job 14575332 with `--n-kbins 12` (new flag, default 5),
    otherwise identical. With 12 bins the Fisher forecast gives
    sigma_P/P <= 0.21 in bins 0–7 (k 0.055–0.64), 0.35 in bin 8, and > 0.7
    in bins 9–11. Visible-mode / all-mode power per bin: 1.0 (bins 0–3),
    0.87, 0.78, 0.72, 0.75, 0.90, 0.93, 0.98, 1.0.
- The PCA comparison's noise subtraction is biased high. The noise-only
  realisations are cleaned with the data's PCA modes held fixed, but those
  modes were fitted to the data, noise included, and remove ~1.2% of the
  data's own noise at k > 0.3 (cleaning the mock's noise with modes from
  the noise-free cube instead matches the realisations to 0.4%). Since the
  signal is 2.4% / 0.6% / 0.1% of the cleaned power in bins 2 / 3 / 4, this
  makes PCA/true 0.46 in bin 2 (mostly this bias, not signal loss) and
  negative in bins 3–4, which the log plot drops. To fix in the notebook
  (split-half cross-power, or re-derive the modes per noise realisation)
  with the 12-bin rerun.
- Which bins the data can constrain is now estimated per run: a Fisher
  forecast `sigma_P/P` from the per-mode data-to-prior ratio
  `q = <w> |B|^2 P / N`. With the 1.5 deg beam it gives 0.13 / 0.11 / 0.10 /
  0.20 / 1.04, reproducing the split the start-scale test found (bins 0–2
  constrained, 3–4 prior); the notebook greys out bins above 0.15.

### 2026-09-24 — deflation confirmed, and the PCA comparison settled

- `--deflate` results read. Ground spill is the clean test and confirms the
  hypothesis: 76.4% -> 89.6% recovery against a 90.4% ceiling, contaminated
  bin 15.29 -> 0.12 against a control of 0.13, posterior width 5x smaller,
  runtime 3x shorter (9.14 -> 2.86 s/sample).
- Found that `build_truth` applies `--deflate` to the *injected* signal for
  everything except ground spill, so the leakage and 1/f deflated arms do not
  test the hypothesis. Recorded rather than silently fixed, since the fix
  implies a re-run.
- `scripts/pca_benchmark.py` — the like-for-like PCA comparison STATUS had
  listed as owed, on the sampler's own k-bins, cube, estimator and truth. The
  transfer function is computed exactly rather than by injection; the
  injection estimator with Gaussian mocks is 1.3-1.8x biased, because the PCA
  projector's action depends on phase structure a Gaussian mock does not
  carry.
- `systematics_report.py`: `--pca` overlays that benchmark; `--export-arms` /
  `--import-arms` move one arm between machines as ~5 MB instead of 0.8 GB;
  `box_dims` falls back to the value each run records, so the report no longer
  needs `pyccl` (which is installed nowhere reachable, including ilifu).
- Reporting fixes: the absorbed fraction is a *power* fraction, so the printed
  amplitude ceiling is now its square root (81.6% -> 90.3%); the absorbed
  probe is measured on undeflated templates, where under `--deflate` it had
  been reporting 0.0% by construction; recovery percentages are suppressed
  where the true amplitude is below the posterior width, instead of printing
  -3670896.7%.


### 2026-09-03 — repository restructure

Framework moved from the `Sampling Nb` working directory into this repository.
No numerics changed: `survey_grid` and `kbins_from_crop` reproduce
`S_starting_point_cropped_meta.json` bit for bit, which `tests/` now asserts.

- Geometry, k-binning, the linear system and the covariance samplers packaged as
  `imgibbs`. The grid derivation was triplicated across three notebooks,
  `make_kbins` appeared four times and `bin_it` three times; all are now single
  definitions.
- `scripts/run_gibbs.py` brought onto the current grid. It had been left on the
  old cubic setup — `box_dims = (232, 232, 232)`, `n_k_bins = 14`, `T_sys = 30`,
  `del_nu = 0.2 MHz`, the retired `S_starting_point.npy`, and
  `S[idxs == 0] = 1e30` — so it was silently sampling a different model from the
  notebook. It now shares every operator with `imgibbs` and refuses to start if
  the grid and the loaded `S` disagree.
- `S_trace` is now opt-in (`--save-S`). It is piecewise-constant over the
  k-bins, so `Pk_trace` plus the bin metadata reconstructs it exactly; writing
  it was 13 GB of the 26 GB a 500-sample chain produced.
- `binner` and `k_vecs` deleted. Both were unused but importable, and `k_vecs`
  hardcoded a cubic 2e3 Mpc box and returned integer-index |k| with the physical
  scaling commented out — it would have given silently wrong k on this grid.
- Dead imports removed (`corner`, `psutil`, `construct_Uf`, the unused scipy
  solvers). `#bin_fix` / `#EDIT` / `#xpk_fix` review markers stripped, the prose
  they carried kept.
- Two comments that contradicted their own code fixed: the `T_sys` note said
  30 K was retained when the code reads 16, and the `CROP` comment said
  `(70, 45, 500)` when the slice gives 250 channels.
- MeerKLASS observational cubes removed from the tree and gitignored;
  `imgibbs.data` locates them via `IMGIBBS_DATA`.
- FastBox is a dependency rather than vendored, pinned to a fork.

### FastBox: the non-cubic patch is obsolete

The local FastBox checkout at `/home/geoff/FastBox` sits on the `joss-paper`
branch with the non-cubic patch applied on top, and its `origin/main` ref had
not been fetched since **2022-05-05**. Upstream has moved a long way since:

- **Upstream `main` already supports non-cubic grids.** `CosmoBox` takes
  `nsamp` as an `int` or a 3-tuple and sets `Nx`/`Ny`/`Nz`, with the same
  `boxfactor` correction the local patch made.
- It also fixes non-cubic bugs the patch never touched — `filters.py` was
  building `ky` from `field.shape[0]` and meshgridding without `indexing='ij'`,
  so the *vendored* copy is the more broken one on this grid.
- It adds `meerklass.py`, `power.py`, and a MeerKLASS geometry example.
- `voids` imports cleanly again, so commenting it out of `__init__.py` is no
  longer needed.

Verified against this repository on upstream `883677f`: `CosmoBox` with a
3-tuple `nsamp`, `realise_density`, `lognormal`, `realise_velocity`,
`redshift_space_density`, `HITracer` and `pca_filter` all run end-to-end, and
`signal_amplitude()` returns `Tb_mK = 0.15048796349807` — bit-identical to the
value recorded in `S_starting_point_cropped_meta.json`.

So no patch branch was published. `GeoffMurphy/FastBox` is a plain fork of
upstream `main`, and exists as a **pin** rather than a patch: the simulated
P(k) is the truth curve the sampler is judged against, so an upstream change
should be adopted deliberately. Sync the fork when you want to.

Note also that FastBox's `setup.py` declares `'license': 'MIT'`, even though
the repository has no LICENSE file — so redistribution would have been
permitted after all. The dependency is still the cleaner arrangement.

`scripts/make_paper_figures.py` from that checkout -- untracked, on no upstream
branch, and the thing that generates the two JOSS paper figures -- is preserved
at `GeoffMurphy/FastBox` on `joss-paper` (`50d3b2e`). It was pushed to the fork
rather than to `philbull/FastBox`, which is a shared branch, though push access
to upstream does exist.

**Open:** `/home/geoff/FastBox` still holds the superseded non-cubic patch as
uncommitted changes on `joss-paper`. Nothing depends on it now; discard it or
rebase what is still wanted onto current `main`.

Notebook outputs stripped — the notebooks ship bare. They had not been
regenerated against the refactor, so keeping them would have shown output that
no longer corresponded to the code above it. It also took the three notebooks
from 2.0 MB to 119 KB.

### 2026-08-24/25 — binning and comparison fixes

`kbins_auto.py` added (now `imgibbs/kbins.py`); the `S[idxs == 0]` modelling
change; the `T_gibbs` / `T_pca` injection comparison. See "Why the k-binning
changed" above.

### 2026-08 — non-cubic migration

FastBox patched for non-cubic grids; `Fastbox_Gen_Cropped.ipynb` written
against the real footprint, superseding the cubic `fastbox_gen.ipynb`; the
hardcoded `72`s removed from the sampling notebook.
