#!/usr/bin/env bash
set -euo pipefail
# Direct server use accepts native vLLM 0.28.0 CLI arguments.
exec "${VLLM_PYTHON:-python}" -m vllm.entrypoints.openai.api_server "$@"
