#!/usr/bin/env bash
# Colab Path 1 setup: install vLLM + ngrok, verify auth tokens.
# Run once per Colab session.
#
# Usage (in Colab cell):
#   import os
#   os.environ["HF_TOKEN"] = "hf_xxx"
#   os.environ["NGROK_AUTH_TOKEN"] = "xxx"
#   !bash scripts/colab_setup.sh

set -euo pipefail

echo "==> [1/4] Verify GPU"
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found. Runtime → Change runtime type → T4 GPU"
  exit 1
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

echo "==> [2/4] Verify auth tokens"
: "${HF_TOKEN:?HF_TOKEN env var not set. Llama-3.2-3B is gated; get token at huggingface.co/settings/tokens}"
: "${NGROK_AUTH_TOKEN:?NGROK_AUTH_TOKEN env var not set. Get from dashboard.ngrok.com/get-started/your-authtoken}"

echo "==> [3/4] Install dependencies (~2 min)"
pip install -q vllm==0.7.0 pyngrok openai huggingface_hub

echo "==> [4/4] HF login (skips if already cached)"
python -c "from huggingface_hub import login; import os; login(token=os.environ['HF_TOKEN'], add_to_git_credential=False)"

echo ""
echo "Setup complete. Next:"
echo "  python scripts/colab_serve.py"
