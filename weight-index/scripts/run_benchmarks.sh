#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/remote.sh
source "$PROJECT_DIR/../scripts/remote.sh"
configure_remote "${WIDX_SSH_HOST:?Set WIDX_SSH_HOST}" "${WIDX_REMOTE_ROOT:?Set WIDX_REMOTE_ROOT}"

SUITE="${1:-full}"
case "$SUITE" in
  quick|full) ;;
  *) echo "Expected quick or full." >&2; exit 2 ;;
esac

echo "Checking the index and running the $SUITE suite on $SSH_HOST..."
remote "bash -seu -- '$REMOTE_ROOT' '$SUITE'" <<'REMOTE'
umask 077
cd "$1"
export WIDX_ROOT="$PWD" OMP_NUM_THREADS=2
python="${WIDX_PYTHON:-$WIDX_ROOT/.venv/bin/python}"
index="$WIDX_ROOT/index/deepseek_v41_l0_l7.widx"
mkdir -p index benchmarks
if [ ! -f "$index" ]; then
  "$python" src/python/worker_cli.py build-index --index "$index"
fi
./bin/widx --root "$WIDX_ROOT" --index "$index" verify
"$python" src/python/worker_cli.py bench --index "$index" \
  --args-json "{\"suite\":\"$2\"}" > benchmarks/last_run_stdout.json
REMOTE

# Keep local measurements separate from the checked-in reference data.
output="$PROJECT_DIR/benchmarks/local"
mkdir -p "$output"
scp -q -o BatchMode=yes \
  "$SSH_HOST:$REMOTE_ROOT/benchmarks/bench_${SUITE}.json" \
  "$SSH_HOST:$REMOTE_ROOT/benchmarks/workload3_cache_tiers_${SUITE}.csv" \
  "$SSH_HOST:$REMOTE_ROOT/benchmarks/functional_fidelity_${SUITE}.csv" \
  "$SSH_HOST:$REMOTE_ROOT/benchmarks/workload4_prefetch_ladder_${SUITE}.csv" \
  "$output/"
echo "Saved results to $output"
