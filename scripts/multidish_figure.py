#!/usr/bin/env python
"""Multi-dish P(k)/truth: joint vs averaged map, and joint vs one dish.

    python scripts/multidish_figure.py summary.json [--prior x1] [--out figures]

Reads the per-run percentiles written by ``multidish_summary.py --json``
(run it once per output root into the same file) and draws two panels, bins
0-7 (bins 8+ are beam-invisible and do not converge):

  left   8 dishes, the same mock with no flags: the joint fit against the
         noise-weighted average map fitted as one dish (arms B and D);
  right  the joint fit without flags, with flags (5% of channels, 3 scan
         rows per dish), and a single-dish 12-bin chain for scale. NOT like
         for like: the default single-dish run (``snr05``) has
         ``del_t`` = 256 s where the multi-dish mocks have 1000 s, so the
         one dish is 2x noisier in rms than the 8 combined, and its mock has
         different systematics (no gain block). Use ``--single-label`` to
         say what the third series is.

Error bars are the 16-84% posterior interval. Writes
``multidish_pk_<prior>.png`` and ``.pdf``.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

# ---- house style: copy from here --------------------------------------------
import os

import matplotlib
import matplotlib.pyplot as plt

SURFACE, INK = "#fcfcfb", "#0b0b0b"
GRID = "#e1e0d9"
MONO = [
    dict(color=INK, marker="o", ls="-"),
    dict(color=INK, marker="^", ls=(0, (5, 2.5))),
    dict(color=INK, marker="s", ls=(0, (1, 1.8))),
]
REFLINE = dict(color=INK, lw=0.9)
RC = {
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 10.9, "axes.labelsize": 13.0, "axes.titlesize": 12.1,
    "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 13.0,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False,
    "lines.linewidth": 2.0, "figure.dpi": 110,
    "pdf.fonttype": 42, "ps.fonttype": 42,
}
SIZE = {"double": (9.0, 3.5)}
plt.rcParams.update(RC)


def tidy(ax):
    ax.set_axisbelow(True)
    ax.tick_params(length=3, width=0.6)
    return ax


def save(fig, outdir, name, dpi=300):
    os.makedirs(outdir, exist_ok=True)
    base = os.path.join(outdir, name)
    fig.savefig(base + ".png", dpi=dpi, bbox_inches="tight")
    fig.savefig(base + ".pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote", base + ".{png,pdf}", flush=True)
    return base
# ---- house style: copy to here ----------------------------------------------

NBINS = 8


def series(ax, run, style, label, filled, shift):
    q = np.asarray(run['q'])[:, :NBINS]
    k = np.asarray(run['sig_k'])[:NBINS] * shift
    lo, med, hi = q[1], q[2], q[3]
    ax.errorbar(k, med, yerr=[med - lo, hi - med], color=style['color'],
                marker=style['marker'], ls=style['ls'], lw=1.2, ms=6,
                mew=1.2, mfc=style['color'] if filled else SURFACE,
                capsize=0, elinewidth=1.2, label=label)


def panel(ax, entries):
    n = len(entries)
    # Small multiplicative offsets in k so the bars at one bin do not overlap.
    shifts = np.exp(0.045 * (np.arange(n) - (n - 1) / 2))
    for (run, style, label, filled), s in zip(entries, shifts):
        series(ax, run, style, label, filled, s)
    ax.axhline(1, **REFLINE)
    ax.set_xscale('log')
    ax.set_yscale('log')
    lo = min(np.asarray(r['q'])[1, :NBINS].min() for r, *_ in entries)
    ax.set_ylim(min(0.15, 0.7 * lo), 2.4)
    ticks = [0.1, 0.2, 0.5, 1, 2] if lo < 0.15 else [0.2, 0.5, 1, 2]
    ax.set_yticks(ticks, [f'{t:g}' for t in ticks])
    ax.set_yticks([], minor=True)
    kt = [0.05, 0.1, 0.2, 0.5]
    ax.set_xticks(kt, [f'{t:g}' for t in kt])
    ax.set_xticks([], minor=True)
    ax.set_xlabel(r'$k$ [Mpc$^{-1}$]')
    tidy(ax)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('summary')
    p.add_argument('--prior', default='x1', help='S prior arm suffix: x1 or flat')
    p.add_argument('--out', default='figures')
    p.add_argument('--noflags-root', default='run2_noflags')
    p.add_argument('--flags-root', default='run1')
    p.add_argument('--single', default='imgibbs_mock/snr05_{prior}')
    p.add_argument('--single-label', default=r'1 dish, 2$\times$ noise')
    a = p.parse_args()

    d = json.load(open(a.summary))
    joint = d[f'{a.noflags_root}/n8_B_{a.prior}']
    avg = d[f'{a.noflags_root}/n8_D_{a.prior}']
    flagged = d[f'{a.flags_root}/n8_B_{a.prior}']
    single = d[a.single.format(prior=a.prior)]

    fig, axes = plt.subplots(1, 2, figsize=SIZE['double'], sharey=True,
                             layout='constrained')
    panel(axes[0], [(joint, MONO[0], 'joint fit', True),
                    (avg, MONO[1], 'average map', False)])
    axes[0].set_title('8 dishes, same mock, no flags')
    axes[0].set_ylabel(r'$P(k)\,/\,P_{\rm true}(k)$')
    panel(axes[1], [(joint, MONO[0], '8 dishes, no flags', True),
                    (flagged, MONO[1], '8 dishes, flagged', False),
                    (single, MONO[2], a.single_label, False)])
    axes[1].set_title('joint fit')
    # sharey: the lower limit is the smaller of the two panels'.
    axes[0].set_ylim(min(axes[0].get_ylim()[0], axes[1].get_ylim()[0]), 2.4)
    axes[0].legend(loc='lower left', fontsize=11, handlelength=2.6)
    # Between the 1-dish bin-0 bar and bin 6, which can sit low.
    axes[1].legend(loc='lower left', bbox_to_anchor=(0.14, 0), fontsize=11,
                   handlelength=2.6)
    save(fig, a.out, f'multidish_pk_{a.prior}')


if __name__ == '__main__':
    main()
