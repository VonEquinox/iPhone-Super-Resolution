#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p bin
common=(-std=c++17 -O3 -fobjc-arc -fno-fast-math -ffp-contract=off -mmacosx-version-min=27.0 -framework Foundation -framework Metal)
xcrun --sdk macosx clang++ "${common[@]}" -I native/product/include -framework MetalPerformanceShadersGraph \
    native/product/n7v5_{weights,graph,metal}.mm native/product/n7v5_cli.mm -o bin/n7v5-metal
xcrun --sdk macosx clang++ "${common[@]}" -I native/research/include \
    native/research/export.mm native/research/f5_curvature{,_registration,_source,_output}.mm -o bin/f5-front-end
