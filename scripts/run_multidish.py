#!/usr/bin/env python
"""Joint Gibbs fit of several dishes, or the same mock as one averaged map.

Builds a multi-dish mock (``imgibbs.multidish.make_multidish_mock``): one H I
and foreground sky, seen by ``--n-dish`` dishes each with its own beam
(width offset, standing-wave ripple), systematics (part common to all
dishes, part its own), noise level and flags. The noise is set so that the
COMBINED data have the one-dish sensitivity of ``run_gibbs.py`` at the same
``--mock-del-t``.

Then fits it one of two ways:

``--fit joint`` (default)
    ``imgibbs.multidish.run_multidish_chain``: shared ``s`` and ``f``, a
    beam and a marginalised systematic block per dish.
``--fit average``
    The noise-weighted mean map, fitted by ``imgibbs.run_chain`` with one
    beam (the noise-weighted mean of the model beams) and one systematic
    block -- what a one-dish analysis of the combined map does. The
    baseline the joint fit has to beat.

``--beam-model dish`` gives each dish its own (true) beam in the model;
``mean`` gives every dish the array-mean beam.

The arms for the first ilifu run (``scripts/submit_multidish.sh``)::

    A  --mock-identical --fit joint    vs   --mock-identical --fit average
    B  --fit joint --beam-model dish         (4 chains, S starts x0.5/1/2/flat)
    C  --fit joint --beam-model mean
    D  --fit average

Usage::

    python scripts/run_multidish.py 6 --n-dish 4 --n-samples 20 \\
        --mock-systematic groundspill,onef,leakage,atmosphere,gain \\
        --model-systematic same --out outputs/md_test
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from imgibbs import kbins_from_crop, run_chain                 # noqa: E402
from imgibbs import _fft                                       # noqa: E402
from imgibbs.mock import (                                     # noqa: E402
    DEL_T, MOCK_SHAPE, _systematic_names, binned_power, expected_hi_power,
)
from imgibbs.multidish import (                                # noqa: E402
    COMMON_FRAC, MODEL_BLOCKS, PRIORS, SPILL_SCATTER, average_dishes, make_multidish_mock, mean_beam,
    model_systematics, run_multidish_chain,
)
from imgibbs.sampler import legendre_basis, signal_prior      # noqa: E402
from imgibbs.systematics import beam_project_all             # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('n_modes', type=int, help='foreground (Legendre) modes')
    p.add_argument('--out', default='outputs/multidish')
    p.add_argument('--suffix', default=None)
    p.add_argument('--n-samples', type=int, default=100)
    p.add_argument('--burn', type=int, default=None)
    p.add_argument('--seed', type=int, default=None)
    p.add_argument('--tol', type=float, default=1e-6)
    p.add_argument('--fg-block', choices=('summed', 'effective'),
                   default='summed',
                   help='exact-mask foreground block from every dish '
                        '(summed) or from the effective dish')
    p.add_argument('--maxiter', type=int, default=1000,
                   help='lgmres outer iterations per solve')
    p.add_argument('--solve-log-every', type=int, default=0,
                   help='log the true residual every N outer iterations')
    p.add_argument('--n-kbins', type=int, default=12)
    p.add_argument('--S-start', choices=('expected', 'flat'),
                   default='expected')
    p.add_argument('--S-start-scale', type=float, default=1.0)
    p.add_argument('--fit', choices=('joint', 'average'), default='joint')
    p.add_argument('--beam-model', choices=('dish', 'mean'), default='dish')
    p.add_argument('--model-systematic', default='same',
                   help="systematics in the MODEL: 'same' as the mock, "
                        "'none', or a comma-separated list")
    p.add_argument('--shared-systematic', default='none',
                   help="systematics modelled ONCE for the whole array (one "
                        "set of amplitudes in every dish): 'none' or a "
                        "comma-separated list, e.g. gs_smooth. May also be in "
                        "--model-systematic, as common + per-dish parts")
    p.add_argument('--prior', action='append', default=[],
                   metavar='NAME=STD',
                   help='per-dish prior std for a model block, overriding '
                        'PRIORS (repeatable; gs_smooth in K, gain '
                        'fractional)')
    p.add_argument('--shared-prior', action='append', default=[],
                   metavar='NAME=STD', help='the same for the shared blocks')
    p.add_argument('--spill-scatter', type=float, default=SPILL_SCATTER,
                   help="std of each dish's own smooth spill, K")
    p.add_argument('--fg-dense-modes', type=int, default=3)
    p.add_argument('--beam-threshold', type=float, default=1e-3)
    p.add_argument('--beam-project', choices=('off', 'on'), default='off',
                   help='project B Uf out of every systematic template '
                        '(imgibbs.beam_project_all). Cures the one-map solve '
                        'that stalls with flagged channels and the four '
                        'blocks. Exact with one map: --fit average, or '
                        '--fit joint with --n-dish 1')
    p.add_argument('--save-x-every', type=int, default=0)
    p.add_argument('--save-mock', action='store_true',
                   help='write mock.npz (n_dish x 3 cubes; ~200 MB at 16 '
                        'dishes). The mock is rebuilt exactly from the '
                        'config otherwise.')
    p.add_argument('--fft-workers', type=int, default=None,
                   help='FFT threads (default: IMGIBBS_FFT_WORKERS, else '
                        'SLURM_CPUS_PER_TASK, else all CPUs)')
    m = p.add_argument_group('mock')
    m.add_argument('--n-dish', type=int, default=4)
    m.add_argument('--mock-seed', type=int, default=0)
    m.add_argument('--mock-shape', type=int, nargs=3, default=MOCK_SHAPE)
    m.add_argument('--mock-systematic', default=None)
    m.add_argument('--mock-sys-rms', type=float, default=None)
    m.add_argument('--common-frac', action='append', default=[],
                   metavar='NAME=FRAC',
                   help='variance fraction of a systematic shared by all '
                        'dishes (repeatable; default '
                        + ', '.join(f'{k}={v:g}' for k, v in
                                    COMMON_FRAC.items()) + ')')
    m.add_argument('--mock-del-t', type=float, default=DEL_T,
                   help='integration time of the COMBINED data, s')
    m.add_argument('--mock-identical', action='store_true',
                   help='identical dishes (the exactness control)')
    m.add_argument('--width-scatter', type=float, default=0.01)
    m.add_argument('--tsys-scatter', type=float, default=0.1,
                   help='fractional scatter of each dish\'s noise rms; 0 '
                        'gives a one-dish mock exactly the combined '
                        'sensitivity (with 0.1 and seed 0 a lone dish draws '
                        '0.83, 8 dishes combine to 0.99)')
    m.add_argument('--ripple-scatter', type=float, default=0.5)
    m.add_argument('--channel-frac', type=float, default=0.05)
    m.add_argument('--drop-rows', type=int, default=3)
    m.add_argument('--drop-frac', type=float, default=0.25)
    return p.parse_args()


def _model_names(spec):
    """Model block names: the mock's systematics plus gs_ripple, gs_smooth."""
    names = [n for n in spec.split(',') if n]
    bad = [n for n in names if n not in MODEL_BLOCKS]
    if bad:
        raise SystemExit(f'unknown model block {bad}; choose from '
                         f'{sorted(MODEL_BLOCKS)}')
    return names or None


def _priors(items):
    out = {}
    for item in items:
        k, v = item.split('=')
        if k not in PRIORS:
            raise SystemExit(f'no prior called {k!r}; choose from '
                             f'{sorted(PRIORS)}')
        out[k] = float(v)
    return out


def main():
    args = parse_args()
    if args.fft_workers:
        _fft.set_workers(args.fft_workers)
    os.makedirs(args.out, exist_ok=True)
    suffix = args.suffix if args.suffix is not None else f'_LP{args.n_modes}_'
    sample_dir = os.path.join(args.out, 'samples')

    names = _systematic_names(args.mock_systematic)
    sys_kwargs = ({} if args.mock_sys_rms is None or not names else
                  {n: {'rms': args.mock_sys_rms} for n in names})
    common = {}
    for item in args.common_frac:
        k, v = item.split('=')
        common[k] = float(v)
    t0 = time.time()
    mm = make_multidish_mock(
        n_dish=args.n_dish, shape=tuple(args.mock_shape), seed=args.mock_seed,
        systematic=names, sys_kwargs=sys_kwargs, common_frac=common,
        del_t=args.mock_del_t, width_scatter=args.width_scatter,
        ripple_scatter=args.ripple_scatter, channel_frac=args.channel_frac,
        drop_rows=args.drop_rows, drop_frac=args.drop_frac,
        spill_scatter=args.spill_scatter, tsys_scatter=args.tsys_scatter,
        identical=args.mock_identical)
    print(mm.summary())
    print(f'mock built   : {time.time() - t0:.0f} s; FFT workers '
          f'{_fft.WORKERS}')
    if args.save_mock:
        mm.save(os.path.join(args.out, 'mock.npz'))

    grid = mm.grid
    shape = grid.shape
    evecs = legendre_basis(shape[2], args.n_modes)
    model_names = (names if args.model_systematic == 'same' else
                   None if args.model_systematic == 'none' else
                   _model_names(args.model_systematic))
    shared_names = (None if args.shared_systematic == 'none'
                    else _model_names(args.shared_systematic))
    dish_priors = _priors(args.prior)
    shared_priors = _priors(args.shared_prior)
    if shared_names and model_names:
        both = set(shared_names) & set(model_names)
        if both:
            # Common part + per-dish deviations: the priors split them.
            print(f'note         : {sorted(both)} both shared and per dish '
                  f'(array-common part plus each dish\'s deviation; give '
                  f'the per-dish block a tighter --prior)')

    if args.beam_model == 'dish':
        model_beams = mm.beams
    else:
        mb = mean_beam(mm.beams)
        model_beams = [mb] * mm.n_dish
    dishes = mm.dishes(beams=model_beams)

    # k-bins and S from the mean map: the footprint is the same either way.
    dbar, w_bar, N_bar = average_dishes(dishes)
    sig_k, idxs, meta = kbins_from_crop(dbar, grid.box_dims,
                                        max_bins=args.n_kbins)
    pk0, _ = expected_hi_power(grid, sig_k, idxs)
    if args.S_start == 'flat':
        pk0 = np.full_like(pk0, np.exp(np.mean(np.log(pk0))))
    pk0 = pk0 * args.S_start_scale
    S = signal_prior(pk0, idxs, meta['dc_index'])
    true_pk = binned_power(mm.hi, sig_k, idxs)
    burn = args.burn if args.burn is not None else args.n_samples // 4

    t0 = time.time()
    if args.fit == 'joint':
        if args.beam_project == 'on' and mm.n_dish > 1:
            raise SystemExit('--beam-project on is exact only with one map: '
                             'with several dishes f is shared and each has '
                             'its own beam (docs/STATUS.md, 2026-12-15)')
        for d in dishes:
            d.sys_basis, d.G = model_systematics(model_names, grid, d.cube,
                                                 evecs, priors=dish_priors)
            if args.beam_project == 'on' and d.sys_basis is not None:
                d.sys_basis = beam_project_all(
                    d.sys_basis, d.beam.full_transfer(), evecs)
        shared = (model_systematics(shared_names, grid, dbar, evecs,
                                    priors=shared_priors)
                  if shared_names else None)
        print(f'model        : joint, {args.beam_model} beams, systematics '
              f'{model_names} per dish, {shared_names} shared, built in '
              f'{time.time() - t0:.0f} s')
        chain = run_multidish_chain(
            dishes, evecs, S, sig_k, idxs, meta['dc_index'], args.n_samples,
            tol=args.tol, seed=args.seed, beam_threshold=args.beam_threshold,
            fg_dense_modes=args.fg_dense_modes, mean_from=burn,
            sample_dir=sample_dir, suffix=suffix,
            save_x_every=args.save_x_every, maxiter=args.maxiter,
            solve_log_every=args.solve_log_every,
            fg_block_mode=args.fg_block, shared=shared)
        n_g = [0 if d.sys_basis is None else d.sys_basis.n_params
               for d in dishes]
    else:
        inv = 1 / mm.noise_var
        beam = mean_beam(model_beams, weights=inv)
        # One map: per-dish and shared blocks are the same thing here.
        all_names = (list(dict.fromkeys(list(model_names or [])
                                        + list(shared_names or [])))
                     or None)
        basis, G = model_systematics(all_names, grid, dbar, evecs)
        if args.beam_project == 'on' and basis is not None:
            basis = beam_project_all(basis, beam.full_transfer(), evecs)
        print(f'model        : averaged map, noise-weighted mean beam, '
              f'systematics {all_names}'
              + (', B Uf projected out' if args.beam_project == 'on'
                 else ''))
        chain = run_chain(
            dbar, w_bar, evecs, S, sig_k, idxs, meta['dc_index'], N_bar,
            args.n_samples, tol=args.tol, seed=args.seed, sys_basis=basis,
            G=G, gs_solve='marginal', beam=beam,
            beam_threshold=args.beam_threshold,
            fg_dense_modes=args.fg_dense_modes, f_prior_mean='zero',
            mean_from=burn, sample_dir=sample_dir, suffix=suffix,
            save_x_every=args.save_x_every)
        n_g = [0 if basis is None else basis.n_params]

    # meta (from kbins_from_crop) first: the keys below override its own.
    config = dict(meta)
    config.update(
        args=vars(args), mock=mm.config, model_systematic=model_names,
        shared_systematic=shared_names,
        priors={**PRIORS, **dish_priors},
        shared_priors={**PRIORS, **shared_priors},
        n_modes=args.n_modes, burn=burn,
        sig_k=sig_k.tolist(), S_start_pk=pk0.tolist(),
        true_pk=true_pk.tolist(), n_g_per_dish=n_g,
        dish_g_slices=np.cumsum([0] + n_g).tolist(),
        fft_workers=_fft.WORKERS, elapsed_s=chain.elapsed,
        s_per_sample=chain.elapsed / args.n_samples,
        matvecs=np.asarray(chain.matvecs).tolist(),
        visible_modes=chain.visible_modes)
    with open(os.path.join(args.out, f'run{suffix}config.json'), 'w') as fh:
        json.dump(config, fh, indent=2, default=str)
    np.save(os.path.join(args.out, f'signal_mean{suffix}.npy'),
            chain.signal_mean)
    np.save(os.path.join(args.out, f'fg_mean{suffix}.npy'), chain.fg_mean)
    if args.fit == 'joint' and chain.h:
        np.save(os.path.join(args.out, f'h_trace{suffix}.npy'),
                np.array(chain.h))
    np.save(os.path.join(args.out, f'g_true{suffix}.npy'),
            np.concatenate(mm.g_true) if names else np.zeros(0))
    print(f'\n{args.n_samples} samples in {chain.elapsed:.1f} s '
          f'({chain.elapsed / args.n_samples:.2f} s/sample, median '
          f'{np.median(chain.matvecs):.0f} matvecs/solve)')


if __name__ == '__main__':
    main()
