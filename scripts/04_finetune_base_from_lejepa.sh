#!/usr/bin/env bash
set -euo pipefail
python -m src.finetune_hyperkvasir --config configs/finetune_hyperkvasir_23class.yaml
