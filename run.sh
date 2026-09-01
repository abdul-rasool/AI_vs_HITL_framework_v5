#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIPELINE="$ROOT/pipeline"
cd "$ROOT"

if [[ -z "${PYTHON:-}" ]]; then
    if [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
        PYTHON="$VIRTUAL_ENV/bin/python"
    elif [[ -x "$ROOT/.venv/bin/python" ]]; then
        PYTHON="$ROOT/.venv/bin/python"
    else
        PYTHON="$(command -v python3 || command -v python)"
    fi
fi

STAGE=1
OUTPUT="results"

help() {
cat <<EOF
Reproduce the analysis from authorized inputs and preserved feature matrices.
The default workflow does not retrieve or package restricted participant data.

Usage:
  ./run.sh [stage] [--output DIR]

Examples:
  ./run.sh                    Run everything, write to results/
  ./run.sh 3                  Start from stage 3
  ./run.sh --output rerun     Write results to rerun/ instead of results/
  ./run.sh 4 -o /tmp/out      Start at stage 4, write to /tmp/out
  ./run.sh -h                 Show this help

Options:
  -o, --output DIR  Directory for all generated results (default: results).

Stages:
  1  Build feature sets                 -> features/
  2  Cross-validation experiments       -> OUTPUT/
  3  Confidence threshold sweep         -> OUTPUT/
  4  Statistical analysis               -> OUTPUT/tables/
  5  Generate paper figures             -> OUTPUT/
  6  Generate results manifest          -> OUTPUT/
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help) help; exit 0 ;;
        -o|--output)
            [[ $# -ge 2 ]] || { echo "Missing directory after $1"; exit 1; }
            OUTPUT="$2"; shift 2 ;;
        --output=*) OUTPUT="${1#*=}"; shift ;;
        [1-6]) STAGE="$1"; shift ;;
        *) echo "Invalid argument: $1"; help; exit 1 ;;
    esac
done

export RESULTS_DIR="$OUTPUT"

"$PYTHON" -c "import numpy, pandas, sklearn, scipy, matplotlib, torch, cv2, mediapipe, fer" >/dev/null \
    || { echo "Missing dependencies. Run: python -m pip install -r requirements.txt"; exit 1; }

scripts=(
    build_feature_sets.py
    cross_validate_experiments.py
    confidence_threshold_sweep.py
    statistical_analysis.py
    paper_figures.py
    results_manifest.py
)

titles=(
    "Build feature sets"
    "Cross-validation"
    "Confidence sweep"
    "Statistical analysis"
    "Generate figures"
    "Generate manifest"
)

start=$SECONDS

echo "== Reproducing paper results =="
echo "    results       -> $RESULTS_DIR"
echo "    features      -> features/"
echo "    authorized inputs -> data/ (excluded from this repository)"

for ((i=STAGE-1; i<${#scripts[@]}; i++)); do
    printf "\n[%d/%d] %s\n" "$((i+1))" "${#scripts[@]}" "${titles[i]}"
    "$PYTHON" "$PIPELINE/${scripts[i]}"
done

echo
echo "Done in $((SECONDS-start)) seconds."
echo "Results written under: $RESULTS_DIR"
