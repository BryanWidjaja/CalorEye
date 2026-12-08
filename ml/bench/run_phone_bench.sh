#!/usr/bin/env bash
set -euo pipefail
export MSYS_NO_PATHCONV=1
export MSYS2_ARG_CONV_EXCL="*"

BUNDLE_DIR="${1:-}"
SERIAL="${2:-}"
DEVICE_DIR="/data/local/tmp/caloreye_bench"
WARMUP_RUNS=10
TIMED_RUNS=200
TOTAL_RUNS=$((WARMUP_RUNS + TIMED_RUNS))
THREADS=4
REPEATS=2
COOLDOWN_SECONDS=60
POLL_SECONDS=1
STAGES="stage_one stage_two"

if [ -z "$BUNDLE_DIR" ] || [ ! -f "$BUNDLE_DIR/stage_one.pte" ] || [ ! -f "$BUNDLE_DIR/stage_two.pte" ]; then
    echo "usage: ml/bench/run_phone_bench.sh BUNDLE_DIR [SERIAL]" >&2
    echo "expected BUNDLE_DIR to hold stage_one.pte and stage_two.pte, found '$BUNDLE_DIR'" >&2
    exit 2
fi

if [ -z "${EXECUTOR_RUNNER:-}" ] || [ ! -f "$EXECUTOR_RUNNER" ]; then
    echo "expected EXECUTOR_RUNNER to point at a prebuilt arm64 executor_runner, found '${EXECUTOR_RUNNER:-unset}'" >&2
    echo "build it first, see ml/bench/README.md step 1" >&2
    exit 2
fi

if ! command -v adb > /dev/null 2>&1; then
    echo "expected adb on PATH, found none; install Android platform-tools" >&2
    exit 2
fi

ADB="adb"
if [ -n "$SERIAL" ]; then
    ADB="adb -s $SERIAL"
fi

STATE="$($ADB get-state 2>/dev/null | tr -d '\r' || true)"
if [ "$STATE" != "device" ]; then
    echo "expected one authorised device in state 'device', found '$STATE'; enable USB debugging and accept the prompt" >&2
    exit 2
fi

OUT_DIR="$BUNDLE_DIR/phone_bench_raw"
mkdir -p "$OUT_DIR"
DEVICE_SCRIPT="$OUT_DIR/bench_one.sh"

cat > "$DEVICE_SCRIPT" <<'DEVICE_EOF'
#!/system/bin/sh
cd "$1"
MODEL="$2"
STEM="$3"
EXECUTIONS="$4"
THREADS="$5"
POLL="$6"
LD_LIBRARY_PATH="$1" ./executor_runner --model_path "$MODEL" --num_executions "$EXECUTIONS" --cpu_threads "$THREADS" > "$STEM.log" 2>&1 &
PID=$!
MAX_PSS=0
HWM_LINE="VmHWM: 0 kB"
while kill -0 "$PID" 2>/dev/null; do
    LINE=$(grep VmHWM "/proc/$PID/status" 2>/dev/null)
    if [ -n "$LINE" ]; then
        HWM_LINE="$LINE"
    fi
    PSS=$(dumpsys meminfo "$PID" 2>/dev/null | grep -m1 "TOTAL PSS" | sed 's/.*TOTAL PSS: *\([0-9]*\).*/\1/')
    if [ -n "$PSS" ] && [ "$PSS" -gt "$MAX_PSS" ] 2>/dev/null; then
        MAX_PSS="$PSS"
    fi
    sleep "$POLL"
done
wait "$PID"
echo "$HWM_LINE" > "$STEM.mem"
echo "TOTAL PSS: $MAX_PSS" >> "$STEM.mem"
DEVICE_EOF

$ADB shell "rm -rf $DEVICE_DIR && mkdir -p $DEVICE_DIR"
$ADB push "$EXECUTOR_RUNNER" "$DEVICE_DIR/executor_runner" > /dev/null
$ADB push "$BUNDLE_DIR/stage_one.pte" "$DEVICE_DIR/stage_one.pte" > /dev/null
$ADB push "$BUNDLE_DIR/stage_two.pte" "$DEVICE_DIR/stage_two.pte" > /dev/null
$ADB push "$DEVICE_SCRIPT" "$DEVICE_DIR/bench_one.sh" > /dev/null
$ADB shell "chmod 755 $DEVICE_DIR/executor_runner $DEVICE_DIR/bench_one.sh"

{
    echo "model=$($ADB shell getprop ro.product.model | tr -d '\r')"
    echo "android=$($ADB shell getprop ro.build.version.release | tr -d '\r')"
    echo "soc=$($ADB shell getprop ro.board.platform | tr -d '\r')"
    echo "threads=$THREADS"
    echo "warmup=$WARMUP_RUNS"
    echo "timed=$TIMED_RUNS"
} > "$OUT_DIR/device.txt"

for REPEAT in $(seq 1 "$REPEATS"); do
    for STAGE in $STAGES; do
        echo "repeat $REPEAT of $REPEATS: $STAGE, $TOTAL_RUNS executions on $THREADS threads"
        $ADB shell "sh $DEVICE_DIR/bench_one.sh $DEVICE_DIR $STAGE.pte ${STAGE}_run$REPEAT $TOTAL_RUNS $THREADS $POLL_SECONDS"
        $ADB pull "$DEVICE_DIR/${STAGE}_run$REPEAT.log" "$OUT_DIR/" > /dev/null
        $ADB pull "$DEVICE_DIR/${STAGE}_run$REPEAT.mem" "$OUT_DIR/" > /dev/null
    done

    if [ "$REPEAT" -lt "$REPEATS" ]; then
        echo "cooling down for $COOLDOWN_SECONDS seconds"
        sleep "$COOLDOWN_SECONDS"
    fi
done

$ADB shell "rm -rf $DEVICE_DIR"

if ! grep -qi "Iteration" "$OUT_DIR/stage_one_run1.log"; then
    echo "warning: no per-iteration lines in the runner log; p50 and p95 will equal the mean (see README)" >&2
fi

"${PYTHON:-python}" -m caloreye.export.bench --bench-dir "$OUT_DIR" --warmup-runs "$WARMUP_RUNS"
echo "raw logs and phone_bench.json are in $OUT_DIR"
