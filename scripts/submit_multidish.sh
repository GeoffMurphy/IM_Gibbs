#!/bin/bash
#SBATCH --job-name=multidish
#SBATCH --output=logs/multidish_%A_%a.out
#SBATCH --error=logs/multidish_%A_%a.err
#SBATCH --partition=Main
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64GB
#SBATCH --time=72:00:00
#SBATCH --array=0-9

# The first multi-dish run: one mock, four arms, as an array.
#
#   sbatch scripts/submit_multidish.sh
#   N_DISH=8 N_SAMPLES=20 sbatch --array=0-9 --time=02:00:00 scripts/submit_multidish.sh   # smoke test
#
#   task  arm        what
#   0     A_joint    identical dishes, joint fit        } must agree: the
#   1     A_avg      identical dishes, averaged map     } exactness control
#   2-5   B_{x0.5,x1,x2,flat}  joint, each dish's own beam (4 chains)
#   6-7   C_{x1,flat}          joint, array-mean beam for every dish
#   8-9   D_{x1,flat}          averaged map, one-dish sampler (the baseline)
#
# Every arm builds the same mock from --mock-seed (the A arms its identical
# variant), so nothing is shared on disk. Environment variables:
#
#   PYTHON     interpreter with imgibbs's dependencies, FastBox included
#              (default: python)
#   OUT_ROOT   where run directories go (default: outputs/multidish)
#   N_DISH     dishes (default 16)
#   N_SAMPLES  samples per chain (default 3000; A arms use min(200, this))
#   SYS        systematics injected (default onef,leakage,gain, see below)
#   MODEL      systematics modelled (default: same as injected)
#   EXTRA      anything else for run_multidish.py
#
# Memory at 16 dishes with 1/f, leakage and gain (14 amplitudes per dish):
# ~1.4 GB of marginal-noise templates, ~3 GB for the Woodbury coupling rows
# and their preconditioned copies, ~1.5 GB for the exact-mask foreground
# block; a 4-dish run peaked at ~5 GB. 64 GB leaves room.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
mkdir -p logs

PYTHON=${PYTHON:-python}
OUT_ROOT=${OUT_ROOT:-outputs/multidish}
N_DISH=${N_DISH:-16}
N_SAMPLES=${N_SAMPLES:-3000}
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

# Systematics: 1/f, leakage and gain, injected and modelled per dish. The
# atmosphere and the smooth ground spill are left out of this first run:
# per dish, with their wide priors, they stall the solve (docs/STATUS.md,
# 2026-12-15, "multi-dish joint fit"); they need array-common blocks first.
# Override with SYS=... and MODEL=... (MODEL=same models what is injected).
SYS=${SYS:-onef,leakage,gain}
MODEL=${MODEL:-same}
A_SAMPLES=$(( N_SAMPLES < 200 ? N_SAMPLES : 200 ))
COMMON="6 --n-dish ${N_DISH} --mock-seed 0 --n-kbins 12 --mock-systematic ${SYS} --model-systematic ${MODEL}"

case ${TASK} in
  0) TAG=A_joint;   ARGS="--mock-identical --fit joint   --n-samples ${A_SAMPLES} --seed 11" ;;
  1) TAG=A_avg;     ARGS="--mock-identical --fit average --n-samples ${A_SAMPLES} --seed 11" ;;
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
