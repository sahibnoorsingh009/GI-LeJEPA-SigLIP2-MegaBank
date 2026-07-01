#!/usr/bin/env bash
set -euo pipefail
python -m src.train_lejepa --config configs/lejepa_siglip2_base_224.yaml
