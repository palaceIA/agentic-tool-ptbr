#!/usr/bin/env bash
# Prepara o Colab para a avaliação de texto para SQL.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

# Versões fixas, para todos os modelos rodarem nas mesmas condições
AGENT_REPO="https://github.com/Boakpe/distilled-slms-for-text-to-sql-pt-br"
AGENT_COMMIT="e646785b5f4a2b09720d16f59eb267819f2c1d08"
LLAMA_VERSION="b13839"
CUDA_VERSION="12.8"

AGENT_DIR="./external/text-to-sql"
LLAMA_DIR="./external/llama.cpp"
LLAMA_URL="https://github.com/ggml-org/llama.cpp/releases/download"
LLAMA_FILE="llama-$LLAMA_VERSION-bin-ubuntu-cuda-$CUDA_VERSION-x64.tar.gz"

echo "==> Instalando o PostgreSQL"
apt-get -qq update
apt-get -qq install -y postgresql > /dev/null
service postgresql start
# Usuário e senha locais que o agente do autor espera
su postgres -c \
  "psql -qc \"ALTER USER postgres PASSWORD 'postgre'\""

echo "==> Instalando as dependências do agente"
python -m pip install -q \
  openai psycopg2-binary prompt-toolkit rich

echo "==> Baixando o agente do autor -> $AGENT_DIR"
if [ ! -d "$AGENT_DIR/.git" ]; then
  git clone -q "$AGENT_REPO" "$AGENT_DIR"
fi
git -C "$AGENT_DIR" checkout -q "$AGENT_COMMIT"

echo "==> Baixando o llama.cpp $LLAMA_VERSION -> $LLAMA_DIR"
if [ ! -x "$LLAMA_DIR/llama-server" ]; then
  mkdir -p "$LLAMA_DIR"
  for file in "$LLAMA_FILE" "cudart-$LLAMA_FILE"; do
    curl -fsSL "$LLAMA_URL/$LLAMA_VERSION/$file" \
      | tar xz -C "$LLAMA_DIR" --strip-components=1
  done
fi

echo "==> Criando o banco rede_saude_publica"
(
  cd "$AGENT_DIR"
  python -m agent.cli.init_db \
    --database rede_saude_publica --recreate
)

echo "Pronto!"
