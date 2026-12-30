#!/bin/bash
#SBATCH --job-name=multidish
#SBATCH --output=logs/multidish_%A_%a.out
#SBATCH --error=logs/multidish_%A_%a.err
#SBATCH --partition=Main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32GB
#SBATCH --time=6-00:00:00
#SBATCH --array=0-7

# The first multi-dish run: one mock, four arms, as an array.
#
#   sbatch scripts/submit_multidish.sh
#   N_DISH=8 N_SAMPLES=20 sbatch --time=02:00:00 scripts/submit_multidish.sh   # smoke test
#
#   task  arm        what
#   0     A_joint    identical dishes, joint fit        } must agree: the
#   1     A_avg      identical dishes, averaged map     } exactness control
#                    (no systematics in these two; see A_SYS below)
#   2-5   B_{x0.5,x1,x2,flat}  joint, each dish's own beam (4 chains)
#   6-7   C_{x1,flat}          joint, array-mean beam for every dish
#   8-9   D_{x1,flat}          averaged map, one-dish sampler (the baseline)
#
# D is left out of the default array: it stalls. Each dish's systematics
# differ from the array mean by tens of mK, so the plain average switches
# wherever one dish is flagged (54 mK rms, 250-5000x the HI power in every
# bin), which no template fits; the one-dish solver then diverges. A
# common-mask average is in the templates' span (not in the code; a scratch
# test) and stalled through LGMRES stagnation, since fixed (inner_m 150;
# docs/STATUS.md, 2026-12-30). Without flags D runs: --array=8-9 with
# EXTRA="--channel-frac 0 --drop-rows 0".
#
# Every arm builds the same mock from --mock-seed (the A arms its identical
# variant), so nothing is shared on disk. Environment variables:
#
#   PYTHON     interpreter with imgibbs's dependencies, FastBox included
#              (default: python)
#   OUT_ROOT   where run directories go (default: outputs/multidish)
#   N_DISH     dishes (default 8)
#   N_SAMPLES  samples per chain (default 2000; A arms use min(200, this))
#   SYS        systematics injected (default groundspill,onef,leakage,gain)
#   MODEL      systematics modelled (default: same as injected)
#   EXTRA      anything else for run_multidish.py
#
# Cost: 8 dishes 79 s/sample on the laptop (12 cores). On Ilifu (16 cpus,
# job 14842323) the first 20 samples took 90-190 s each (median 57-158
# matvecs a solve), so 2000 samples can exceed 72 h: 6 days requested (Main
# allows 14). The summed foreground block takes ~2 min to build once.
# Memory peaks at 5.5 GB for 4 dishes and 9.0 GB for 8 (22 amplitudes per
# dish); 32 GB leaves room. 16 dishes would be ~160 s/sample and ~16 GB:
# beyond 72 h at 2000 samples.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
mkdir -p logs

PYTHON=${PYTHON:-python}
OUT_ROOT=${OUT_ROOT:-outputs/multidish}
N_DISH=${N_DISH:-8}
N_SAMPLES=${N_SAMPLES:-2000}
EXTRA=${EXTRA:-}
TASK=${SLURM_ARRAY_TASK_ID:?run as an array job}

# Threads: the FFTs get the cores, BLAS gets ONE. lgmres's many small
# vector operations run ~50x slower with a multi-threaded OpenBLAS
# (oversubscription; measured on a 12-core machine, 2026-12-15), and the
# dense products here are small enough that one thread does them well.
export IMGIBBS_FFT_WORKERS=${SLURM_CPUS_PER_TASK:-8}
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

# Systematics: ground spill, 1/f, leakage and gain, injected and modelled
# per dish. Each dish's smooth spill differs from the array's by ~30 mK
# (--spill-scatter; different ground under each antenna). No atmosphere:
# selfcal's per-receiver time baseline removes it from the data (decided
# 2026-12-16; docs/STATUS.md, "multi-dish joint fit").
# Override with SYS=... and MODEL=... (MODEL=same models what is injected).
SYS=${SYS:-groundspill,onef,leakage,gain}
MODEL=${MODEL:-same}
A_SAMPLES=$(( N_SAMPLES < 200 ? N_SAMPLES : 200 ))
# The A arms carry no systematics. They check the joint machinery (summed
# foreground block, beams, S step) against the averaged map. With systematics
# they do not: per-dish amplitudes on identical dishes are a different model
# (the average of 8 independent priors is 8x tighter) and left 7/8 of the
# amplitudes fixed by the prior alone, which stalled the solve; shared blocks
# are the same model but stall on the shared smooth spill (Ilifu job
# 14842323 and local tests, 2026-12-23). The shared-block algebra is checked
# by tests/test_multidish.py instead.
A_SYS="--mock-systematic= --model-systematic none"
COMMON="6 --n-dish ${N_DISH} --mock-seed 0 --n-kbins 12 --mock-systematic ${SYS} --model-systematic ${MODEL}"

case ${TASK} in
  0) TAG=A_joint;   ARGS="--mock-identical --fit joint   ${A_SYS} --n-samples ${A_SAMPLES} --seed 11" ;;
  1) TAG=A_avg;     ARGS="--mock-identical --fit average ${A_SYS} --n-samples ${A_SAMPLES} --seed 11" ;;
  2) TAG=B_x0.5;    ARGS="--fit joint --beam-model dish --S-start-scale 0.5 --seed 101 --n-samples ${N_SAMPLES}" ;;
  3) TAG=B_x1;      ARGS="--fit joint --beam-model dish --S-start-scale 1   --seed 102 --n-samples ${N_SAMPLES}" ;;
  4) TAG=B_x2;      ARGS="--fit joint --beam-model dish --S-start-scale 2   --seed 103 --n-samples ${N_SAMPLES}" ;;
  5) TAG=B_flat;    ARGS="--fit joint --beam-model dish --S-start flat      --seed 104 --n-samples ${N_SAMPLES}" ;;
  6) TAG=C_x1;      ARGS="--fit joint --beam-model mean --S-start-scale 1   --seed 201 --n-samples ${N_SAMPLES}" ;;
  7) TAG=C_flat;    ARGS="--fit joint --beam-model mean --S-start flat      --seed 202 --n-samples ${N_SAMPLES}" ;;
  8) TAG=D_x1;      ARGS="--fit average --S-start-scale 1 --seed 301 --n-samples ${N_SAMPLES}" ;;
  9) TAG=D_flat;    ARGS="--fit average --S-start flat    --seed 302 --n-samples ${N_SAMPLES}" ;;
  *) echo "no arm for task ${TASK}"; exit 1 ;;
esac

OUT="${OUT_ROOT}/n${N_DISH}_${TAG}"
echo "task ${TASK}: ${TAG} -> ${OUT}"
# shellcheck disable=SC2086
"${PYTHON}" scripts/run_multidish.py ${COMMON} ${ARGS} --out "${OUT}" ${EXTRA}
