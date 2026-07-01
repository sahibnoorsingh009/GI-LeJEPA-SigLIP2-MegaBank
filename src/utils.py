import json
import math
import os
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def save_json(obj: Any, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cosine_scheduler(base_lr, final_lr, total_steps, warmup_steps=0):
    def fn(step):
        if step < warmup_steps:
            return base_lr * float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return final_lr + 0.5 * (base_lr - final_lr) * (1.0 + math.cos(math.pi * progress))
    return fn


def autocast_context(precision: str):
    if not torch.cuda.is_available():
        return torch.autocast(device_type='cpu', enabled=False)
    if precision == 'bf16':
        return torch.autocast(device_type='cuda', dtype=torch.bfloat16)
    if precision == 'fp16':
        return torch.autocast(device_type='cuda', dtype=torch.float16)
    return torch.autocast(device_type='cuda', enabled=False)


def unwrap_state_dict_for_save(model):
    return model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
