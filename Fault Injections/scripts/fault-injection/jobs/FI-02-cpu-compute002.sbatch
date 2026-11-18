#!/bin/bash
#SBATCH --job-name=FI-02-CPU
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=1G
#SBATCH --time=00:05:00
#SBATCH --nodelist=compute002
#SBATCH --output=/home/ubuntu/fault-injection/logs/FI-02-%j.out
#SBATCH --error=/home/ubuntu/fault-injection/logs/FI-02-%j.err

set -uo pipefail

echo "======================================"
echo "EXPERIMENT: FI-02 CPU CONTENTION"
echo "======================================"

echo "JOB_ID=$SLURM_JOB_ID"
echo "TARGET_NODE=$(hostname)"
echo "CPU_WORKERS=2"
echo "CPU_LOAD_PERCENT=70"
echo "DURATION=120s"
echo "BACKGROUND_WORKLOAD=NONE"

STRESS_NG=$(command -v stress-ng) || {
    echo "ERROR: stress-ng is not installed"
    exit 127
}

date -u +"START_UTC=%Y-%m-%dT%H:%M:%SZ"

"$STRESS_NG" \
    --cpu 2 \
    --cpu-load 70 \
    --timeout 120s \
    --metrics-brief

EXIT_CODE=$?

date -u +"END_UTC=%Y-%m-%dT%H:%M:%SZ"
echo "EXIT_CODE=$EXIT_CODE"
echo "EXPERIMENT_COMPLETE"

exit "$EXIT_CODE"
