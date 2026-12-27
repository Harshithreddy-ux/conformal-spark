#!/usr/bin/env bash
set -euo pipefail

# Resumable plan collection driver (ARCHITECTURE.md §1.3, ENV_AND_HW_SETUP.md §6).
# Usage:
#   bash scripts/collect.sh --pilot [--hw configs/hw_source.yaml --alloc S1]
#   bash scripts/collect.sh [--hw configs/hw_source.yaml --alloc S1]

PILOT=0
HW="configs/hw_source.yaml"
ALLOC="S1"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --pilot) PILOT=1; shift ;;
    --hw) HW="$2"; shift 2 ;;
    --alloc) ALLOC="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

if [ "$PILOT" -eq 1 ]; then
  echo "Running PILOT collection (TPC-H SF1, 5 queries: q1,q3,q5,q6,q10) on $HW ($ALLOC)..."
  python -m bd04.plan_extractor \
    --dataset tpch --sf 1 --hw "$HW" --alloc "$ALLOC" --queries q1,q3,q5,q6,q10
else
  echo "Running full resumable collection on $HW ($ALLOC)..."
  for ds in tpch tpcds job; do
    if [ "$ds" = "job" ]; then
      SFS="50 100"
    else
      SFS="1 10"
    fi
    for sf in $SFS; do
      python -m bd04.plan_extractor --dataset "$ds" --sf "$sf" --hw "$HW" --alloc "$ALLOC"
    done
  done
fi
