#!/bin/sh
# Correctness tests, including sizes that do not divide evenly into tiles.
set -eu
BIN=build/mini_attention

for n in 1 7 8 33 100 512; do
  for tile in 8 16 32; do
    echo "== n=$n tile=$tile"
    "$BIN" --n "$n" --tile "$tile" --repeats 1
  done
done
for d in 32 64 96 128; do
  echo "== d=$d"
  "$BIN" --mode attention --n 261 --d "$d" --repeats 1
  "$BIN" --mode attention --n 261 --d "$d" --repeats 1 --no-causal
done
echo "ALL TESTS PASSED"
