#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"/../..
python cpp/build.py
dir=research/capture_theory
suffix=$(python -c 'import sysconfig;print(sysconfig.get_config_var("EXT_SUFFIX"))')
read -r -a includes <<< "$(python -m pybind11 --includes)"
build_extension() {
  local name=$1 src=$2
  shift 2
  g++ -O3 -march=native -std=c++17 -fPIC -shared "${includes[@]}" "$@" \
    "$dir/$src.cpp" -o "$dir/_$name$suffix"
}
build_extension theory batch
build_extension choices batch -DCG_CHOICES
for module in exact sweep checkturn quiet verifyquiet checkthird triplepack checkgrowth; do
  build_extension "$module" "$module"
done
