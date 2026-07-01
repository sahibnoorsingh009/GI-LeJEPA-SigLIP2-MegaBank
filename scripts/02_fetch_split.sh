#!/usr/bin/env bash
set -euo pipefail
mkdir -p metadata
python - <<'PY'
from pathlib import Path
from urllib.request import urlretrieve
url = 'https://raw.githubusercontent.com/sahibnoorsingh009/GI-SigLIP2-DINO-HyperKvasir/main/metadata/hyperkvasir_23class_official_70_15_15_split.csv'
out = Path('metadata/hyperkvasir_23class_official_70_15_15_split.csv')
urlretrieve(url, out)
print('saved', out, out.stat().st_size, 'bytes')
PY
python - <<'PY'
import pandas as pd
p='metadata/hyperkvasir_23class_official_70_15_15_split.csv'
df=pd.read_csv(p)
print(df.shape)
print(df['split'].value_counts())
print('classes:', df['label'].nunique())
PY
