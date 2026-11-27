#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 || ! -f include/llama.h ]]; then
    printf 'From the llama.cpp source root, run: bash %s BUILD_DIR\n' "$0" >&2
    exit 2
fi

bin="$1/bin"
kit="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
for library in libllama.so libggml.so libggml-base.so; do
    if [[ ! -f "$bin/$library" ]]; then
        printf 'Missing %s. Build llama.cpp with shared libraries first.\n' "$bin/$library" >&2
        exit 2
    fi
done

stage="$(mktemp -d -- "$bin/.inkling-qualification.XXXXXX")"
trap 'rm -rf -- "$stage"' EXIT
corpus_files=(
    README.md
    docs/build.md
    tools/server/README.md
    docs/development/HOWTO-add-model.md
    src/models/inkling2.cpp
    src/llama-context.cpp
    src/llama-graph.cpp
)
{
    cat -- "${corpus_files[0]}"
    for file in "${corpus_files[@]:1}"; do
        printf '\n\n'
        cat -- "$file"
    done
} > "$stage/corpus.txt"

"${CXX:-c++}" -std=c++17 -O2 -Iinclude -Iggml/include -Ivendor/nlohmann \
    "$kit/probe.cpp" -L"$bin" -lllama -lggml -lggml-base \
    -o "$stage/inkling-vulkan-qualification-probe"

install -m 0755 -- "$kit/round2.py" "$bin/inkling-v110-round2.py"
mv -- "$stage/corpus.txt" "$bin/inkling-vulkan-qualification-corpus.txt"
mv -- "$stage/inkling-vulkan-qualification-probe" "$bin/"
printf 'Probe: %s\nCorpus: %s\n' "$bin/inkling-vulkan-qualification-probe" "$bin/inkling-vulkan-qualification-corpus.txt"
