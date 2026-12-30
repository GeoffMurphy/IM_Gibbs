#!/usr/bin/env python
"""Summarise multi-dish runs: P(k) over the truth per arm, R-hat, g recovery.

    python scripts/multidish_summary.py OUT_ROOT [--burn 500] [--bins 8]
        [--match 'n8_*'] [--json summary.json]

Groups run directories by arm (the name up to the last ``_``, e.g.
``n16_B`` from ``n16_B_x0.5``), and for each prints the median recovered
P(k) over the injected H I's (all modes; under a beam bins 2-4 differ from
1 even with nothing injected -- compare arms, not to 1), the Gelman-Rubin
R-hat across that arm's chains, and how well the systematic amplitudes
were recovered.

``--json`` also writes, per run, the 2.5/16/50/84/97.5 percentiles of
P(k)/truth in every bin after burn-in, a split-chain R-hat and the bin
centres -- small enough to copy off the cluster and plot locally
(``scripts/multidish_figure.py``). Several roots can share one file: it is
updated, keyed ``<root name>/<run name>``. Works on single-dish
``run_gibbs.py`` output too.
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
    n = cfg.get('args', {}).get('n_samples', cfg.get('n_samples'))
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


def split_rhat(x):
    """R-hat of one chain split in halves, ``(n, k)`` -> ``(k,)``."""
    h = len(x) // 2
    a, b = x[:h], x[h:2 * h]
    W = (a.var(axis=0, ddof=1) + b.var(axis=0, ddof=1)) / 2
    B = h * np.array([a.mean(axis=0), b.mean(axis=0)]).var(axis=0, ddof=1)
    return np.sqrt(((h - 1) / h * W + B / h) / W)


def write_json(path, root, runs, burn_arg):
    out = json.load(open(path)) if os.path.exists(path) else {}
    for name, r in runs:
        burn = burn_arg if burn_arg is not None else r['cfg'].get('burn') or 0
        ratio = r['pk'][burn:] / np.array(r['cfg']['true_pk'])
        if len(ratio) < 10:
            continue
        out[f'{os.path.basename(os.path.normpath(root))}/{name}'] = dict(
            n=len(ratio), burn=burn,
            q=np.percentile(ratio, [2.5, 16, 50, 84, 97.5], axis=0).tolist(),
            rhat=split_rhat(ratio).tolist(), sig_k=r['cfg'].get('sig_k'),
            modes_per_bin=r['cfg'].get('modes_per_bin'),
            args=r['cfg'].get('args', {}))
    with open(path, 'w') as fh:
        json.dump(out, fh, indent=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root')
    p.add_argument('--burn', type=int, default=None)
    p.add_argument('--bins', type=int, default=8)
    p.add_argument('--match', default='*',
                   help='glob for run directories under root')
    p.add_argument('--json', default=None,
                   help='also write per-run percentiles to this file')
    a = p.parse_args()

    arms = defaultdict(list)
    for run in sorted(glob.glob(os.path.join(a.root, a.match))):
        r = load(run)
        if r is None or not len(r['pk']):
            continue
        arms[os.path.basename(run).rsplit('_', 1)[0]].append(
            (os.path.basename(run), r))

    if a.json:
        write_json(a.json, a.root,
                   [nr for runs in arms.values() for nr in runs], a.burn)

    nb = a.bins
    print(f'{"run":16s} {"n":>5s} {"s/smp":>6s}  P(k)/truth, bins 0-{nb - 1}')
    for arm, runs in arms.items():
        kept = []
        for name, r in runs:
            burn = a.burn if a.burn is not None else r['cfg'].get('burn') or 0
            pk = r['pk'][burn:]
            true = np.array(r['cfg']['true_pk'])
            ratio = np.median(pk, axis=0)[:nb] / true[:nb]
            print(f'{name:16s} {len(pk):5d} {r["cfg"].get("s_per_sample", np.nan):6.1f}  '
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
            burn = a.burn if a.burn is not None else r['cfg'].get('burn') or 0
            gm = g[burn:].mean(axis=0)
            gs = g[burn:].std(axis=0)
            z = (gm - gt) / np.where(gs > 0, gs, np.nan)
            print(f'  g ({name}): {gt.size} amplitudes, median |z| '
                  f'{np.nanmedian(np.abs(z)):.2f}, |z| > 3 for '
                  f'{np.mean(np.abs(z) > 3):.0%}')


if __name__ == '__main__':
    main()
