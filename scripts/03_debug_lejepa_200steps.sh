#!/usr/bin/env bash
set -euo pipefail
python - <<'PY'
import yaml
cfg=yaml.safe_load(open('configs/lejepa_siglip2_base_224.yaml'))
cfg['optim']['max_steps']=200
cfg['optim']['batch_size']=16
cfg['optim']['num_workers']=2
cfg['paths']['out_dir']='checkpoints/debug_lejepa_200steps'
yaml.safe_dump(cfg, open('/tmp/debug_lejepa.yaml','w'))
PY
python -m src.train_lejepa --config /tmp/debug_lejepa.yaml --max_rows 5000
