#!/bin/bash

# =====================================================
# HPC FAILURE INJECTION SUITE
# Experiment: CPU_STRESS_001
# Target: compute001
# =====================================================

set -euo pipefail

NODE="compute001"
EXPERIMENT="CPU_STRESS_001"

BASELINE=600
STRESS=1200
RECOVERY=600

LOG_DIR="$HOME/failure-injection/logs"
META_DIR="$HOME/failure-injection/metadata"

mkdir -p "$LOG_DIR" "$META_DIR"

LOG="$LOG_DIR/${EXPERIMENT}.log"
META="$META_DIR/${EXPERIMENT}.csv"

if [[ -f "$LOG" || -f "$META" ]]; then
    echo "Experiment files already exist."
    echo "Preserve them and choose a new experiment ID."
    exit 1
fi

echo "experiment,node,phase,start_epoch,end_epoch,start_time,end_time" > "$META"

record_phase() {
    local phase="$1"
    local duration="$2"

    local start_epoch
    local start_time
    local end_epoch
    local end_time

    start_epoch=$(date +%s)
    start_time=$(date -Is)

    echo "[$start_time] STARTING: $phase" | tee -a "$LOG"

    if [[ "$phase" == "CPU_STRESS" ]]; then

        ssh -o BatchMode=yes "$NODE" \
          "timeout --signal=TERM --kill-after=30s 21m \
          stress-ng --cpu 8 --cpu-load 80 \
          --timeout 20m --metrics-brief" \
          >> "$LOG" 2>&1 || {
              echo "WARNING: CPU stress command returned an error." \
              | tee -a "$LOG"
          }

    else
        sleep "$duration"
    fi

    end_epoch=$(date +%s)
    end_time=$(date -Is)

    echo "$EXPERIMENT,$NODE,$phase,$start_epoch,$end_epoch,$start_time,$end_time" >> "$META"

    echo "[$end_time] COMPLETED: $phase" | tee -a "$LOG"
}

echo "========================================" | tee -a "$LOG"
echo "EXPERIMENT: $EXPERIMENT" | tee -a "$LOG"
echo "TARGET: $NODE" | tee -a "$LOG"
echo "========================================" | tee -a "$LOG"

record_phase "BASELINE" "$BASELINE"

record_phase "CPU_STRESS" "$STRESS"

record_phase "RECOVERY" "$RECOVERY"

echo "========================================" | tee -a "$LOG"
echo "EXPERIMENT COMPLETED" | tee -a "$LOG"
echo "========================================" | tee -a "$LOG"

echo "Log: $LOG"
echo "Metadata: $META"
