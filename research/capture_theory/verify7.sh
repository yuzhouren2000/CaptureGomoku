#!/usr/bin/env bash
# Reconstruct and verify all strategy branches. Any failed group stops the run.
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp)
trap 'rm -f -- "$tmp"' EXIT
g++ -O3 -march=native -std=c++17 pair7.cpp -o "$tmp"
for pair in A1E4 A2E4 B2E4 A3D3 B3E4 C3D3 A4C4 B4E4 C4D3 D4D3
do
    "$tmp" "${pair:0:2}" - "${pair:2:2}" 8 17 2000000 14 128 8
done
for a in A1 A2 B2 A3 B3 C3 A4 B4 C4
do
    reply=-
    if [[ "$a" == A4 ]]; then reply=C4; fi
    "$tmp" "$a" D4 "$reply" 8 16 1500000 14 128 8
done
echo "Verified 10 white and 9 black strategy roots."
