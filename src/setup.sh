#!/usr/bin/env bash
# Run from the repository root on a CUDA 12.8 machine with an A100, a C++ compiler and CMake.
set -euo pipefail
ENGINE=7d58ebd90fb169f49ef5c55c953ef8c8e1413096
BENCH=fd2c1cd7d2201ef71db4c5f4e455008f017967bf
mkdir -p external/llama.cpp models data
curl -fsSL --retry 3 "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$ENGINE" -o external/llama.tar.gz
tar xf external/llama.tar.gz -C external/llama.cpp --strip-components=1
cmake -S external/llama.cpp -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80 \
    -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_WEBUI=OFF
cmake --build build --target llama-server -j "${JOBS:-8}"
for size in 0.8B 4B; do
    name="Qwen3.5-${size}-BF16.gguf"
    curl -fL --retry 3 "https://www.modelscope.cn/models/unsloth/Qwen3.5-${size}-GGUF/resolve/master/$name" -o "models/$name"
done
curl -fL --retry 3 "https://raw.githubusercontent.com/hemingkx/Spec-Bench/$BENCH/data/spec_bench/question.jsonl" -o data/questions.jsonl
sha256sum --check data/checksums.txt
