#!/bin/sh
# Runs the program and packs the evidence into artifacts.tar.gz.
set -eu
BIN=build/mini_attention
OUT=artifacts
rm -rf "$OUT" artifacts.tar.gz
mkdir -p "$OUT"

# Runs a command, saving its output to a log. Stops if the command fails.
# (A pipe into tee would hide the failure.)
run() {
  log="$OUT/$1"
  shift
  echo "\$ $*" >>"$log"
  if "$@" >>"$log" 2>&1; then
    cat "$log"
  else
    cat "$log"
    echo "FAILED: $*" >&2
    exit 1
  fi
}

{
  date
  uname -a
  nvidia-smi || echo "nvidia-smi not available"
  nvcc --version || echo "nvcc not on PATH"
} >"$OUT/01_system.txt" 2>&1

run 02_tests.log sh scripts/test.sh

for n in 512 1024 2048 4096; do
  run 03_matmul.log "$BIN" --mode matmul --n "$n" --csv "$OUT/results.csv"
done
for tile in 8 16 32; do
  run 04_tile_study.log "$BIN" --mode matmul --n 2048 --tile "$tile" \
    --cpu-limit 0 --csv "$OUT/tile_study.csv"
done
for n in 1024 4096 8192; do
  run 05_attention.log "$BIN" --mode attention --n "$n" \
    --csv "$OUT/results.csv"
done
# Large inputs: CPU skipped. Streaming still runs if the weights do not fit.
for n in 16384 32768 65536; do
  run 06_large.log "$BIN" --mode attention --n "$n" --cpu-limit 0 \
    --repeats 3 --csv "$OUT/results.csv"
done
run 07_heatmap.log "$BIN" --mode attention --n 64 --period 8 \
  --heatmap "$OUT/heatmap_causal.bmp"
run 07_heatmap.log "$BIN" --mode attention --n 64 --period 8 --no-causal \
  --heatmap "$OUT/heatmap_not_causal.bmp"

tar -czf artifacts.tar.gz "$OUT"
echo "Created artifacts.tar.gz"
