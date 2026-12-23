#!/usr/bin/env bash
set -euo pipefail
g++ -O3 -march=native -std=c++17 -shared -fPIC -pthread -I. cg_engine_capi.cpp -o libcg_engine.so
echo "Built libcg_engine.so ($(du -h libcg_engine.so | cut -f1))"
