#!/bin/bash

#SBATCH --job-name=INJ-001-CPU
#SBATCH --partition=debug
#SBATCH --nodelist=compute003
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=1G
#SBATCH --time=00:10:00
#SBATCH --exclusive
#SBATCH --output=INJ-001-CPU-%j.out

set -uo pipefail

echo "======================================"
echo "EVENT_ID=INJ-001"
echo "EVENT_TYPE=CPU_STRESS"
echo "NODE=$(hostname)"
echo "START_UTC=$(date -u --iso-8601=seconds)"
echo "ALLOCATED_CPUS=${SLURM_CPUS_PER_TASK}"
echo "======================================"

# Apply controlled CPU stress using two workers.
srun --ntasks=1 \
     --cpus-per-task=2 \
     --cpu-bind=cores \
     stress-ng --cpu 2 --timeout 360s --metrics-brief

EXIT_CODE=$?

echo "======================================"
echo "END_UTC=$(date -u --iso-8601=seconds)"
echo "EXIT_CODE=$EXIT_CODE"
echo "======================================"

exit "$EXIT_CODE"
