#!/bin/bash
#SBATCH --job-name=protein-lm
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --output=slurm-%j.out
# Preemption-safe training. SLURM sends SIGUSR1 two minutes before the time limit or a
# preemption. The trainer saves a checkpoint and exits 75; this script then requeues the job,
# and the next run resumes from that checkpoint (same --out directory).
set -u
OUT="${OUT:-runs/${SLURM_JOB_NAME:-protein-lm}}"
STEPS="${STEPS:-1000}"

python -m protein_mlops.train --out "$OUT" --steps "$STEPS" --amp bf16 "$@" &
PID=$!
trap 'kill -USR1 "$PID" 2>/dev/null' USR1

# `wait` returns above 128 when a trapped signal interrupts it, so keep waiting
# until the trainer has really exited.
wait "$PID"; rc=$?
while [ "$rc" -gt 128 ] && kill -0 "$PID" 2>/dev/null; do
  wait "$PID"; rc=$?
done

if [ "$rc" -eq 75 ]; then
  echo "checkpoint saved, requeueing job ${SLURM_JOB_ID:-unknown}"
  scontrol requeue "${SLURM_JOB_ID:?SLURM_JOB_ID is not set}"
  exit 0
fi
exit "$rc"
