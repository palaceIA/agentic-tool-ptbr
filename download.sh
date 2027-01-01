#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

# Configurações
MODEL_ID="${MODEL_ID:-Polygl0t/Tucano2-qwen-1.5B-Instruct}"
DATASET_ID="${DATASET_ID:-jgalego/function-calling-pt-pt}"

MODEL_DIR="./model/Tucano2-qwen-1.5B-Instruct"
DATASET_DIR="./dataset/function-calling-pt-pt"

BENCHMARK_ID="${BENCHMARK_ID:-jgalego/bfcl-pt-pt}"
BENCHMARK_DIR="./dataset/bfcl-pt-pt"

mkdir -p "$MODEL_DIR" "$DATASET_DIR" "$BENCHMARK_DIR"

echo "==> Baixando modelo: $MODEL_ID -> $MODEL_DIR"
hf download "$MODEL_ID" \
  --repo-type model \
  --local-dir "$MODEL_DIR"


echo "==> Baixando dataset: $DATASET_ID -> $DATASET_DIR"
hf download "$DATASET_ID" \
  --repo-type dataset \
  --include "data/*.jsonl" \
  --local-dir "$DATASET_DIR"


echo "==> Baixando benchmark: $BENCHMARK_ID -> $BENCHMARK_DIR"
hf download "$BENCHMARK_ID" \
  --repo-type dataset \
  --local-dir "$BENCHMARK_DIR"


echo "Download concluído!"
echo "Modelos: $MODEL_DIR "
echo "Datasets: $DATASET_DIR"
echo "Benchmark: $BENCHMARK_DIR"
