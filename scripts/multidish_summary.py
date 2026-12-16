#!/usr/bin/env python
"""Summarise multi-dish runs: P(k) over the truth per arm, R-hat, g recovery.

    python scripts/multidish_summary.py OUT_ROOT [--burn 500] [--bins 8]

Groups run directories by arm (the name up to the last ``_``, e.g.
``n16_B`` from ``n16_B_x0.5``), and for each prints the median recovered
P(k) over the injected H I's (all modes; under a beam bins 2-4 differ from
1 even with nothing injected -- compare arms, not to 1), the Gelman-Rubin
R-hat across that arm's chains, and how well the systematic amplitudes
were recovered.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np


def load(run):
    cfgs = glob.glob(os.path.join(run, 'run*config.json'))
    if not cfgs:
        return None
    cfg = json.load(open(cfgs[0]))
    suffix = os.path.basename(cfgs[0])[3:-len('config.json')]
    n = cfg['args']['n_samples']
    sd = os.path.join(run, 'samples')
    pk = [np.load(os.path.join(sd, f'Pk_trace{i}{suffix}.npy'))
          for i in range(n)
          if os.path.exists(os.path.join(sd, f'Pk_trace{i}{suffix}.npy'))]
    g = [np.load(os.path.join(sd, f'g_trace{i}{suffix}.npy')).ravel()
         for i in range(n)
         if os.path.exists(os.path.join(sd, f'g_trace{i}{suffix}.npy'))]
    gt = os.path.join(run, f'g_true{suffix}.npy')
    return dict(cfg=cfg, pk=np.array(pk), g=np.array(g) if g else None,
                g_true=np.load(gt) if os.path.exists(gt) else None)


def rhat(chains):
    """Gelman-Rubin over equal-length chains, ``(m, n, k)`` -> ``(k,)``."""
    c = np.log(np.asarray(chains))
    m, n = c.shape[:2]
    B = n * c.mean(axis=1).var(axis=0, ddof=1)
    W = c.var(axis=1, ddof=1).mean(axis=0)
    return np.sqrt(((n - 1) / n * W + B / n) / W)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root')
    p.add_argument('--burn', type=int, default=None)
    p.add_argument('--bins', type=int, default=8)
    a = p.parse_args()

    arms = defaultdict(list)
    for run in sorted(glob.glob(os.path.join(a.root, '*'))):
        r = load(run)
        if r is None or not len(r['pk']):
            continue
        arms[os.path.basename(run).rsplit('_', 1)[0]].append(
            (os.path.basename(run), r))

    nb = a.bins
    print(f'{"run":16s} {"n":>5s} {"s/smp":>6s}  P(k)/truth, bins 0-{nb - 1}')
    for arm, runs in arms.items():
        kept = []
        for name, r in runs:
            burn = a.burn if a.burn is not None else r['cfg']['burn']
            pk = r['pk'][burn:]
            true = np.array(r['cfg']['true_pk'])
            ratio = np.median(pk, axis=0)[:nb] / true[:nb]
            print(f'{name:16s} {len(pk):5d} {r["cfg"]["s_per_sample"]:6.1f}  '
                  + ' '.join(f'{x:6.2f}' for x in ratio))
            if len(pk):
                kept.append(pk[:, :nb])
        if len(kept) > 1:
            n = min(len(k) for k in kept)
            if n > 10:
                rh = rhat([k[-n:] for k in kept])
                print(f'{"  R-hat":16s} {"":5s} {"":6s}  '
                      + ' '.join(f'{x:6.2f}' for x in rh))
        for name, r in runs[:1]:
            g, gt = r['g'], r['g_true']
            if g is None or gt is None or g.shape[1] != gt.size:
                continue
            burn = a.burn if a.burn is not None else r['cfg']['burn']
            gm = g[burn:].mean(axis=0)
            gs = g[burn:].std(axis=0)
            z = (gm - gt) / np.where(gs > 0, gs, np.nan)
            print(f'  g ({name}): {gt.size} amplitudes, median |z| '
                  f'{np.nanmedian(np.abs(z)):.2f}, |z| > 3 for '
                  f'{np.mean(np.abs(z) > 3):.0%}')


if __name__ == '__main__':
    main()
