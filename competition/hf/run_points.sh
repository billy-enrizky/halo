#!/usr/bin/env bash
# Paired Muse Glimmer comparison on an HF Jobs node, one SEQ:BATCH point at a time, with every finished
# point uploaded to the Hub so a lost node leaves the paid-for launches behind.
#
#   bash competition/hf/run_points.sh 1024:20,2048:8 3 4
#
# Arguments: points, repeats (default 3), steps (default 4).
# Environment: BASE_COMMIT, RESULTS_REPO (dataset repo), NPROC (default 8), REPO (default /repo),
# WORK (default /tmp/halo-muse).
set -uo pipefail

points="${1:?usage: run_points.sh SEQ:BATCH[,SEQ:BATCH...] [repeats] [steps]}"
repeats="${2:-3}"
steps="${3:-4}"
: "${BASE_COMMIT:?set BASE_COMMIT to the Halo competition commit}"
: "${RESULTS_REPO:?set RESULTS_REPO to the dataset repo that keeps the records}"
repo="${REPO:-/repo}"
work="${WORK:-/tmp/halo-muse}"
nproc="${NPROC:-8}"
mkdir -p "$work"

# The mount is owned by another uid inside the job, which git refuses as dubious ownership.
git config --global --add safe.directory '*'

# A previous node's records, so a re-run resumes inside a half-finished point instead of repeating it.
hf download "$RESULTS_REPO" --repo-type=dataset --local-dir "$work/prior" >/dev/null 2>&1 || true

status=0
IFS=',' read -r -a list <<< "$points"
for point in "${list[@]}"; do
  seq="${point%%:*}"
  batch="${point##*:}"
  out="$work/max-s${seq}-b${batch}.json"
  prior="$work/prior/bench/$(basename "$out")"
  [ -f "$prior" ] && cp "$prior" "$out"
  python "$repo/competition/bench/compare_muse.py" \
    --base "$BASE_COMMIT" \
    --seq "$seq" \
    --batch "$batch" \
    --repeats "$repeats" \
    --steps "$steps" \
    --nproc "$nproc" \
    --work-root "$work/work-s${seq}-b${batch}" \
    --out "$out"
  [ "$?" -ne 0 ] && status=1
  hf upload "$RESULTS_REPO" "$out" "bench/$(basename "$out")" --repo-type=dataset >/dev/null
done
exit "$status"
