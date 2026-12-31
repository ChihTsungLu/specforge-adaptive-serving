#!/usr/bin/env bash
# One paid GPU session, inside the pod: setup, smoke test, go / no-go, baseline,
# optional reasoning supplement, archive, cleanup. Rerun the same command to resume.
#
#   scripts/gpu_session.sh --hourly-rate 0.59 [--budget 3] [--billed-min 15]
#                          [--with-reasoning] [--conservative-memory] [--mock]
#
# --billed-min is pod time already paid for when this first starts. The budget
# clock then keeps running between reruns, as billing does. This script never
# creates, stops or terminates a pod: terminate it yourself when it finishes.
set -euo pipefail
cd "$(dirname "$0")/.."

rate="" budget=3 billed=15 reasoning=0 mock=0 memory=()
while [ $# -gt 0 ]; do
  case "$1" in
    --hourly-rate) rate="${2:?}"; shift 2 ;;
    --budget) budget="${2:?}"; shift 2 ;;
    --billed-min) billed="${2:?}"; shift 2 ;;
    --with-reasoning) reasoning=1; shift ;;
    --conservative-memory) memory=(--conservative-memory); shift ;;
    --mock) mock=1; shift ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
[ -n "$rate" ] || { echo "--hourly-rate is required" >&2; exit 2; }

PYTHON="${PYTHON:-python3}"
suffix="" run_flags=(${memory[@]+"${memory[@]}"})
[ ${#memory[@]} -eq 0 ] || suffix="-conservative"
root="results/session$suffix"
if [ "$mock" = 1 ]; then root="${MOCK_ROOT:-results/session-mock}"; run_flags+=(--mock); fi
mkdir -p "$root"
exec > >(tee -a "$root/session.log") 2>&1
cli() { "$PYTHON" -m adaptive_serving.cli "$@"; }
step() { echo; echo "=== $(date -u +%FT%TZ) $*"; }

# Stop only servers this session started: the runner leaves server.pid behind only
# if it was killed, and the process must still be an SGLang or mock server.
cleanup() {
  local file pid
  while IFS= read -r file; do
    pid="$(cat "$file")"
    if ps -o args= -p "$pid" 2>/dev/null | grep -qE "sglang.launch_server|adaptive_serving.mock_server"; then
      echo "stopping leftover server $pid"
      kill -TERM -- "-$pid" 2>/dev/null || true
      sleep 10
      kill -KILL -- "-$pid" 2>/dev/null || true
    fi
    rm -f "$file"
  done < <(find "$root" -name server.pid)
}
finish() {
  status=$?
  trap - EXIT
  step "H. cleanup"
  cleanup
  [ "$mock" = 1 ] || nvidia-smi --query-gpu=memory.used,memory.total --format=csv || true
  echo "session exit status $status"
  [ "$mock" = 1 ] || echo "The pod is still billing. Copy the archive off, then TERMINATE it."
  exit "$status"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
cleanup  # from an earlier session that was killed

[ -f "$root/clock" ] || "$PYTHON" -c "import time; print(time.time() - 60 * $billed)" > "$root/clock"
deadline="$("$PYTHON" -c "print($(cat "$root/clock") + 3600 * $budget / $rate)")"
echo "$rate USD/h, budget $budget USD; no new work after $("$PYTHON" -c "
import datetime as d; print(d.datetime.fromtimestamp($deadline, d.UTC).isoformat('T', 'minutes'))")"

run() { cli run --config "configs/$1.yaml" --out "$root/$1" --deadline "$deadline" ${run_flags[@]+"${run_flags[@]}"}; }
# A partial run is still worth keeping, so report and archive whatever finished.
collect() { PYTHON="$PYTHON" scripts/collect_results.sh "$root" "$@"; }

if [ "$mock" = 0 ]; then
  step "A, B. environment, models at pinned revisions, datasets"
  PYTHON="$PYTHON" scripts/gpu_setup.sh
fi

step "C. smoke test"
run smoke || { status=$?; collect smoke || true; exit "$status"; }
step "D. smoke validation"
cli report "$root/smoke"
cli validate "$root/smoke" || { collect smoke; echo "NO-GO: the baseline was not started" >&2; exit 1; }

step "E. baseline"
# On a rerun the finished cells are skipped, so only the per-cell deadline applies.
if [ ! -d "$root/baseline" ]; then
  cli estimate --config configs/baseline.yaml --hourly-rate "$rate" --smoke "$root/smoke" \
    --deadline "$deadline" || { collect smoke; echo "STOP: the baseline would exceed the budget" >&2; exit 3; }
fi
run baseline || { status=$?; collect smoke baseline || true; exit "$status"; }

ran=(smoke baseline)
if [ "$reasoning" = 1 ]; then
  step "F. reasoning supplement"
  if [ -d "$root/reasoning" ] || cli estimate --config configs/reasoning.yaml \
      --hourly-rate "$rate" --smoke "$root/smoke" --deadline "$deadline"; then
    run reasoning || echo "the reasoning supplement did not finish; the baseline is unaffected"
    ran+=(reasoning)
  else
    echo "skipped: it would exceed the budget"
  fi
fi

step "G. validation and archive"
collect "${ran[@]}"
cli validate "$root/baseline"
