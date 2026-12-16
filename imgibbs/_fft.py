"""FFTs for the sampler: :mod:`scipy.fft` with threads.

NumPy's FFT is single-threaded, and FFTs are ~40% of a beamed sample
(profiled 2026-12-15), so a Slurm job asking for 8 CPUs left most of them
idle. This module is a drop-in for the ``numpy.fft`` calls the package
makes, with ``workers`` set from, in order:

1. ``IMGIBBS_FFT_WORKERS`` in the environment;
2. ``SLURM_CPUS_PER_TASK``;
3. the CPUs this process may run on.

Measured on the (70, 45, 250) grid: a 3D ``rfftn`` 9.9 ms (NumPy) -> 2.7 ms
(8 workers); the beam's 2D transforms 8.3 -> 2.0 ms.

Results agree with NumPy's to rounding, not bit for bit, so a chain run
with a given seed before this module existed will not be reproduced
exactly -- statistically it is the same chain.
"""

from __future__ import annotations

import os

import scipy.fft as _sf

fftfreq = _sf.fftfreq
rfftfreq = _sf.rfftfreq


def _default_workers():
    for key in ('IMGIBBS_FFT_WORKERS', 'SLURM_CPUS_PER_TASK'):
        val = os.environ.get(key)
        if val:
            try:
                return max(1, int(val))
            except ValueError:
                pass
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:                       # not on Linux
        return max(1, os.cpu_count() or 1)


WORKERS = _default_workers()


def set_workers(n):
    """Change the thread count for every later transform."""
    global WORKERS
    WORKERS = max(1, int(n))


def rfftn(x, s=None, axes=None, norm=None):
    return _sf.rfftn(x, s=s, axes=axes, norm=norm, workers=WORKERS)


def irfftn(x, s=None, axes=None, norm=None):
    return _sf.irfftn(x, s=s, axes=axes, norm=norm, workers=WORKERS)


def fftn(x, s=None, axes=None, norm=None):
    return _sf.fftn(x, s=s, axes=axes, norm=norm, workers=WORKERS)


def ifftn(x, s=None, axes=None, norm=None):
    return _sf.ifftn(x, s=s, axes=axes, norm=norm, workers=WORKERS)


def fft2(x, s=None, axes=(-2, -1), norm=None):
    return _sf.fft2(x, s=s, axes=axes, norm=norm, workers=WORKERS)


def ifft2(x, s=None, axes=(-2, -1), norm=None):
    return _sf.ifft2(x, s=s, axes=axes, norm=norm, workers=WORKERS)
