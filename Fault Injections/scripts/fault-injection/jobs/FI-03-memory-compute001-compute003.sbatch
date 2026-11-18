#!/bin/bash
#SBATCH --job-name=FI-03-MEM
#SBATCH --partition=debug
#SBATCH --nodes=2
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=9G
#SBATCH --time=00:05:00
#SBATCH --nodelist=compute001,compute003
#SBATCH --output=/home/ubuntu/fault-injection/logs/FI-03-%j.out
#SBATCH --error=/home/ubuntu/fault-injection/logs/FI-03-%j.err

set -uo pipefail

echo "========================================"
echo "EXPERIMENT: FI-03 MEMORY PRESSURE"
echo "========================================"
echo "JOB_ID=$SLURM_JOB_ID"
echo "TARGET_NODES=compute001,compute003"
echo "MEMORY_PER_NODE=8G"
echo "MEMORY_WORKERS_PER_NODE=1"
echo "DURATION=120s"
echo "COMPARISON_NODE=compute002"
echo "BACKGROUND_WORKLOAD=NONE"

date -u +"JOB_START_UTC=%Y-%m-%dT%H:%M:%SZ"

srun \
    --nodes=2 \
    --ntasks=2 \
    --ntasks-per-node=1 \
    --kill-on-bad-exit=1 \
    --label \
    bash -c '
        echo "NODE=$(hostname)"
        date -u +"NODE_START_UTC=%Y-%m-%dT%H:%M:%SZ"

        stress-ng \
            --vm 1 \
            --vm-bytes 8G \
            --vm-keep \
            --timeout 120s \
            --metrics-brief

        RC=$?

        date -u +"NODE_END_UTC=%Y-%m-%dT%H:%M:%SZ"
        echo "NODE_EXIT_CODE=$RC"

        exit "$RC"
    '

RC=$?

date -u +"JOB_END_UTC=%Y-%m-%dT%H:%M:%SZ"

echo "JOB_EXIT_CODE=$RC"
echo "EXPERIMENT_COMPLETE"

exit "$RC"
