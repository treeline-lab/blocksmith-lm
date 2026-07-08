#!/usr/bin/env bash
# Smoke-test the CLI on the committed microstories sample (no full TinyStories download).
set -euo pipefail
cd "$(dirname "$0")/.."

uv run python -m blocksmith_lm.llm \
  --demo \
  --build-vocab \
  --encode \
  --train \
  --max-iters 50
