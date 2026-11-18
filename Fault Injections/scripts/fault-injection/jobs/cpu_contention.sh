#!/bin/bash
set -euo pipefail

JOB_ID=185
NODE=compute001
WORKERS=2
LOAD=70
DURATION=120s

LOG_DIR="$HOME/fault-injection/logs"
mkdir -p "$LOG_DIR"

LOG_FILE="$LOG_DIR/cpu-contention-job${JOB_ID}-$(date -u +%Y%m%dT%H%M%SZ).log"

{
    echo "Experiment: CPU Contention"
    echo "Parent Slurm Job: $JOB_ID"
    echo "Target Node: $NODE"
    echo "CPU Workers: $WORKERS"
    echo "CPU Load: ${LOAD}%"
    echo "Duration: $DURATION"

    date -u +"START_UTC=%Y-%m-%dT%H:%M:%SZ"

    if srun --jobid="$JOB_ID" \
            --overlap \
            --exact \
            --nodes=1 \
            --ntasks=1 \
            --nodelist="$NODE" \
            --cpus-per-task="$WORKERS" \
            --cpu-bind=none \
            stress-ng \
                --cpu "$WORKERS" \
                --cpu-load "$LOAD" \
                --timeout "$DURATION" \
                --metrics-brief
    then
        RC=0
    else
        RC=$?
    fi

    date -u +"END_UTC=%Y-%m-%dT%H:%M:%SZ"
    echo "EXIT_CODE=$RC"

    exit "$RC"
} 2>&1 | tee "$LOG_FILE"
