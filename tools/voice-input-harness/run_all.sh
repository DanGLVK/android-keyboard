#!/bin/sh
# Reproduce the full voice-input benchmark.  Run from the repository root.
# Large assets (models, Piper, LibriSpeech) are expected under
# build/voice-input-harness/; see README.md.
set -eu

HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$HERE/../.."

BUILD=build/voice-input-harness
mkdir -p "$BUILD"

if [ ! -f "$BUILD/models/voice-input-english-244.bin" ]; then
    echo "missing $BUILD/models/voice-input-english-244.bin (see README.md)" >&2
    exit 1
fi

# Build both variants if needed.
if [ ! -x "$BUILD/cmake/voice-input-harness" ]; then
    cmake -S tools/voice-input-harness -B "$BUILD/cmake" -DCMAKE_BUILD_TYPE=Release
    cmake --build "$BUILD/cmake" -j"$(nproc)"
fi
if [ ! -x "$BUILD/cmake-native/voice-input-harness" ]; then
    cmake -S tools/voice-input-harness -B "$BUILD/cmake-native" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_FLAGS='-march=native' -DCMAKE_CXX_FLAGS='-march=native'
    cmake --build "$BUILD/cmake-native" -j"$(nproc)"
fi

python3 tools/voice-input-harness/gen_corpus.py
if [ -d "$BUILD/data/LibriSpeech/dev-clean" ]; then
    python3 tools/voice-input-harness/gen_libri.py --limit 120
fi

python3 tools/voice-input-harness/run_bench.py --suite en-libri
python3 tools/voice-input-harness/run_bench.py --suite en
if [ -f "$BUILD/models/voice-input-multilingual-244.bin" ]; then
    python3 tools/voice-input-harness/run_bench.py --suite ml
    if [ -d "$BUILD/data/fleurs" ]; then
        python3 tools/voice-input-harness/gen_fleurs.py --per-lang 8
        python3 tools/voice-input-harness/run_bench.py --suite ml-fleurs
    fi
fi

echo "done; see $BUILD/results/"
