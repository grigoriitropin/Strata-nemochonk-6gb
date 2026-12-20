#!/bin/sh
# Build the NemoChonk CUDA engine (strata-nemochonk + ncx) for an NVIDIA DGX Spark (GB10, sm_121, arm64 Linux) into a ready-made folder.
#
# Runs on arm64 Linux with a CUDA 13 toolkit (13.0 is the release toolkit), on the Spark itself.
#
#   engine/spark/build_engine.sh                    # -> ./out-spark/engine
#   ARCHS="121" OUT=/tmp/eng JOBS=8 engine/spark/build_engine.sh
#   STRATA_CMAKE_EXTRA="-DCMAKE_CUDA_ARCHITECTURES=..."   more configure arguments for the engine build
#
# The flags are the release build's, for arm64: both programs find the CUDA libraries beside themselves
# ($ORIGIN), never the toolkit they were built with.
set -eu
repo=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd -P)
archs=${ARCHS:-121a}
out=${OUT:-$repo/out-spark/engine}
build=${BUILD:-$repo/build-spark}
jobs=${JOBS:-$(nproc)}
py=${PYTHON:-python3}
cmake=${CMAKE:-cmake}

case "${SHAPE:-nemochonk}" in
  nemochonk) ;;
  *) echo "build_engine.sh: this tree builds the NemoChonk engine only (SHAPE=nemochonk)" >&2; exit 2 ;;
esac

case "$(uname -s)-$(uname -m)" in
  Linux-aarch64|Linux-arm64) ;;
  *) echo "build_engine.sh: this builds on arm64 Linux (the DGX Spark)" >&2; exit 2 ;;
esac
# DGX OS keeps the toolkit outside PATH for a plain user; the release build's toolkit is 13.0
if ! command -v nvcc >/dev/null 2>&1 && [ -x /usr/local/cuda/bin/nvcc ]; then
  PATH=/usr/local/cuda/bin:$PATH
  export PATH
fi
cudafull=$(nvcc --version | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -1)
case "$cudafull" in
  13.0|13.1) ;;
  13.2) echo "build_engine.sh: warning: CUDA 13.2.0 / 13.2.1 miscompiled the engine for sm_120 (13.2.2 is fixed;" \
             "13.0 is the release toolkit)" >&2 ;;
  13.*) echo "build_engine.sh: note: CUDA $cudafull has not been tried for this build; 13.0 is the release toolkit" >&2 ;;
  *) echo "build_engine.sh: needs the CUDA 13 toolkit (nvcc here: ${cudafull:-missing})" >&2; exit 2 ;;
esac

ver=$(sed -n 's/^[[:space:]]*project([^)]*VERSION[[:space:]]*\([0-9][0-9.]*\).*/\1/p' "$repo/engine/CMakeLists.txt" | head -1)

# NemoChonk-Nano-95B-A7B standalone CUDA engine (`strata-nemochonk`, `ncx`) for DGX Spark (sm_121, Linux-aarch64).
# The GB10 needs 121a (the family-specific "a" target: block-scaled MMA, mxf8f6f4). ARCHS=121 builds the plain sm_121 target.
cd "$repo"
nc_archs=${archs}
"$cmake" -G Ninja -S engine/src/nemochonk -B "$build" -DCMAKE_BUILD_TYPE=Release \
    "-DCMAKE_CUDA_ARCHITECTURES=$nc_archs" \
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_SKIP_BUILD_RPATH=OFF '-DCMAKE_INSTALL_RPATH=$ORIGIN' \
    ${STRATA_CMAKE_EXTRA:-}
# strata-nemochonk: the --serve / HTTP engine; ncx: the .strata v3.1 pack runtime (loader, tiers, codec-aware experts)
"$cmake" --build "$build" --target strata-nemochonk ncx -j "$jobs"

rm -rf "$out"
mkdir -p "$out"
cp "$build/strata-nemochonk" "$build/ncx" "$out/"
# The CUDA libraries the engine loads (cuBLAS, cuBLASLt, cudart) go beside it: the Spark needs only its driver.
# (The full Strata tree copied them with collect_libs.py; here the toolkit's own libs are taken directly.)
cuda_bin_dir=$(dirname "$(command -v nvcc)")
for lib in libcublas libcublasLt libcudart; do
  for dir in "$cuda_bin_dir/../lib64" /usr/local/cuda/lib64; do
    copied=0
    for f in "$dir/$lib".so*; do
      if [ -f "$f" ]; then
        cp -L "$f" "$out/"
        copied=1
      fi
    done
    if [ "$copied" = 1 ]; then break; fi
  done
done
echo "{\"version\": \"$ver\", \"shape\": \"nemochonk\", \"binary\": \"strata-nemochonk\", \"binaries\": [\"strata-nemochonk\", \"ncx\"], \"source\": \"engine/spark/build_engine.sh\", \"platform\": \"linux-aarch64\", \"archs\": \"$nc_archs\", \"cuda\": \"$cudafull\"}" > "$out/BUILD.json"
"$out/strata-nemochonk" --version
echo "built: $out"
