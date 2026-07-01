#!/usr/bin/env bash
set -e

mkdir -p /workspace/data/gi-endoscopy-megabank-stage2

hf download Sahibnoor1/gi-endoscopy-megabank-stage2 \
  --repo-type dataset \
  --local-dir /workspace/data/gi-endoscopy-megabank-stage2 \
  --max-workers 1
