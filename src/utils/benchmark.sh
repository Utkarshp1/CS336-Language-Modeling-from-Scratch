#!/usr/bin/env bash
# General-purpose benchmark: run a command N times and report wall-clock stats.
#
# Usage: ./benchmark.sh [-o csv_file] [-l label] [-w warmup] <runs> <command...>
#
#   -o csv_file  append one result row to this CSV (a header is written if the
#                file is new or empty). Without -o, nothing is written to disk.
#   -l label     label for the CSV row (default: the command line itself)
#   -w warmup    untimed warm-up runs before measuring (default: 1)
#
# Example:
#   ./benchmark.sh -o results.csv -l baseline 5 python src/tokeniser/train_bpe.py
# File generated using Claude.

set -u

usage() {
  echo "usage: $0 [-o csv_file] [-l label] [-w warmup] <runs> <command...>"
}

csv=""
label=""
warmup=1

while getopts ":o:l:w:h" opt; do
  case $opt in
    o) csv=$OPTARG ;;
    l) label=$OPTARG ;;
    w) warmup=$OPTARG ;;
    h) usage; exit 0 ;;
    \?) echo "unknown option: -$OPTARG" >&2; usage >&2; exit 2 ;;
    :)  echo "option -$OPTARG needs an argument" >&2; usage >&2; exit 2 ;;
  esac
done
shift $((OPTIND - 1))

if [ $# -lt 2 ] || ! [[ $1 =~ ^[1-9][0-9]*$ ]]; then
  usage >&2
  exit 2
fi
if ! [[ $warmup =~ ^[0-9]+$ ]]; then
  echo "warmup must be a non-negative integer" >&2
  exit 2
fi

runs=$1; shift
[ -z "$label" ] && label="$*"
TIMEFORMAT=%R   # bash's `time` prints wall-clock seconds only

for ((w = 1; w <= warmup; w++)); do
  "$@" >/dev/null 2>&1 || { echo "warm-up run $w failed" >&2; exit 1; }
done

times=()
for ((i = 1; i <= runs; i++)); do
  # the command's own output is discarded; only `time`'s report is captured
  t=$( { time "$@" >/dev/null 2>&1; } 2>&1 ) || { echo "run $i failed" >&2; exit 1; }
  echo "run $i: ${t}s"
  times+=("$t")
done

stats=$(printf '%s\n' "${times[@]}" | awk '
  { s += $1; ss += $1 * $1
    if (NR == 1 || $1 < mn) mn = $1
    if (NR == 1 || $1 > mx) mx = $1 }
  END { m = s / NR; v = ss / NR - m * m; if (v < 0) v = 0
        printf "%.3f %.3f %.3f %.3f", m, sqrt(v), mn, mx }')
read -r mean std mn mx <<< "$stats"

echo "mean ${mean}s  std ${std}s  min ${mn}s  max ${mx}s  (n=${runs})"

if [ -n "$csv" ]; then
  [ -s "$csv" ] || echo "label,mean_s,std_s,min_s,max_s,runs" >> "$csv"
  esc=${label//\"/\"\"}   # CSV-escape embedded double quotes
  echo "\"${esc}\",${mean},${std},${mn},${mx},${runs}" >> "$csv"
fi
