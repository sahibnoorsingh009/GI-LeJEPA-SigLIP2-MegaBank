#!/usr/bin/env bash
set -euo pipefail
pip install -U pip
pip install -U -r requirements.txt
python - <<'PY'
import torch
print('torch:', torch.__version__)
print('cuda available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('gpu:', torch.cuda.get_device_name(0))
PY
