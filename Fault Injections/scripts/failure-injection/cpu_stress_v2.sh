mkdir -p ~/failure-injection/remote

cat > ~/failure-injection/remote/cpu_worker.sh <<'EOF'
#!/usr/bin/env bash
set -Eeuo pipefail

EXPERIMENT="${1:?Experiment ID required}"
NODE="$(hostname -s)"
BASELINE=600
STRESS=1200
RECOVERY=600

ROOT="$HOME/failure-injection"
LOG_DIR="$ROOT/logs"
META_DIR="$ROOT/metadata"

mkdir -p "$LOG_DIR" "$META_DIR"

LOG="$LOG_DIR/${EXPERIMENT}.log"
META="$META_DIR/${EXPERIMENT}.csv"
STATUS="$ROOT/${EXPERIMENT}.status"

if [[ -e "$LOG" || -e "$META" || -e "$STATUS" ]]; then
    echo "Experiment files already exist. Refusing to overwrite."
    exit 1
fi

echo "experiment,node,phase,start_epoch,end_epoch,start_time,end_time,result" > "$META"
echo "RUNNING" > "$STATUS"

log() {
    echo "[$(date -Is)] $*" | tee -a "$LOG"
}

record_phase() {
    local phase="$1"
    local duration="$2"
    local start_epoch start_time end_epoch end_time result

    start_epoch=$(date +%s)
    start_time=$(date -Is)
    log "STARTING: $phase"

    if [[ "$phase" == "CPU_STRESS" ]]; then
        set +e
        timeout --signal=TERM --kill-after=30s 21m \
            stress-ng --cpu 8 --cpu-load 80 --timeout 20m --metrics-brief \
            >> "$LOG" 2>&1
        result=$?
        set -e

        if [[ "$result" -ne 0 ]]; then
            log "ERROR: stress-ng exited with status $result"
            end_epoch=$(date +%s)
            end_time=$(date -Is)
            echo "$EXPERIMENT,$NODE,$phase,$start_epoch,$end_epoch,$start_time,$end_time,FAILED_$result" >> "$META"
            return 1
        fi
    else
        sleep "$duration"
        result=0
    fi

    end_epoch=$(date +%s)
    end_time=$(date -Is)
    echo "$EXPERIMENT,$NODE,$phase,$start_epoch,$end_epoch,$start_time,$end_time,SUCCESS" >> "$META"
    log "COMPLETED: $phase"
}

on_error() {
    echo "FAILED" > "$STATUS"
    log "EXPERIMENT FAILED. Check the log and metadata."
}
trap on_error ERR

log "EXPERIMENT: $EXPERIMENT"
log "TARGET NODE: $NODE"
record_phase "BASELINE" "$BASELINE"
record_phase "CPU_STRESS" "$STRESS"
record_phase "RECOVERY" "$RECOVERY"

echo "COMPLETED" > "$STATUS"
log "EXPERIMENT COMPLETED SUCCESSFULLY"
EOF

chmod +x ~/failure-injection/remote/cpu_worker.sh
