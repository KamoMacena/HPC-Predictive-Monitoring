#!/bin/bash
#SBATCH --job-name=ANOM-01-CPU
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=2G
#SBATCH --time=00:05:00
#SBATCH --nodelist=compute002
#SBATCH --exclusive
#SBATCH --output=/home/ubuntu/fault-injection/logs/ANOM-01-%j.out
#SBATCH --error=/home/ubuntu/fault-injection/logs/ANOM-01-%j.err

set -uo pipefail

echo "EXPERIMENT=ANOM-01"
echo "TYPE=cpu_burst_anomaly"
echo "FAILURE_INJECTION=false"
echo "NODE=$(hostname)"
echo "CPU_WORKERS=4"
echo "CPU_LOAD=80%"
echo "DURATION_PER_BURST=20s"

timestamp() {
    date -u +"%Y-%m-%dT%H:%M:%SZ"
}

echo "JOB_START_UTC=$(timestamp)"

echo "PHASE=BASELINE"
echo "BASELINE_START_UTC=$(timestamp)"
sleep 30
echo "BASELINE_END_UTC=$(timestamp)"

for burst in 1 2; do
    echo "PHASE=CPU_ANOMALY_BURST"
    echo "BURST_NUMBER=$burst"
    echo "BURST_START_UTC=$(timestamp)"

    stress-ng \
        --cpu 4 \
        --cpu-load 80 \
        --timeout 20s \
        --metrics-brief

    RC=$?

    echo "BURST_END_UTC=$(timestamp)"
    echo "BURST_EXIT_CODE=$RC"

    if [ "$RC" -ne 0 ]; then
        echo "EXPERIMENT_ERROR"
        exit "$RC"
    fi

    echo "PHASE=RECOVERY"
    echo "RECOVERY_START_UTC=$(timestamp)"
    sleep 30
    echo "RECOVERY_END_UTC=$(timestamp)"
done

echo "JOB_END_UTC=$(timestamp)"
echo "EXPERIMENT_STATUS=COMPLETED"

exit 0
