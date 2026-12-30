#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

# Configurações
MODEL_ID="${MODEL_ID:-maritaca-ai/S5-nano}"
DATASET_ID="${DATASET_ID:-Polygl0t/gigaverbo-v3-preferences}"
SUBSET_ID="${SUBSET_ID:-tool_call-reasoning}"
# No repositório, o subset tool_call-reasoning fica em tool_call/reasoning/
SUBSET_PATH="${SUBSET_ID/-//}"

MODEL_DIR="./model/S5-nano"
DATASET_DIR="./dataset/tool_call_reasoning"

BENCHMARK_ID="${BENCHMARK_ID:-jgalego/bfcl-pt-pt}"
BENCHMARK_DIR="./dataset/bfcl-pt-pt"

mkdir -p "$MODEL_DIR" "$DATASET_DIR" "$BENCHMARK_DIR"

echo "==> Baixando modelo: $MODEL_ID -> $MODEL_DIR"
hf download "$MODEL_ID" \
  --repo-type model \
  --local-dir "$MODEL_DIR"


echo "==> Baixando subset: $DATASET_ID ($SUBSET_ID) -> $DATASET_DIR"
hf download "$DATASET_ID" \
  --repo-type dataset \
  --include "$SUBSET_PATH/*.parquet" \
  --local-dir "$DATASET_DIR"


echo "==> Baixando benchmark: $BENCHMARK_ID -> $BENCHMARK_DIR"
hf download "$BENCHMARK_ID" \
  --repo-type dataset \
  --local-dir "$BENCHMARK_DIR"


echo "Download concluído!"
echo "Modelos: $MODEL_DIR "
echo "Datasets: $DATASET_DIR"
echo "Benchmark: $BENCHMARK_DIR"
