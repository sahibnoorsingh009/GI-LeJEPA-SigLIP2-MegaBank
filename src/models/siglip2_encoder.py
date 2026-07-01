import torch
from torch import nn
from transformers import AutoModel


class SigLIP2ImageEncoder(nn.Module):
    def __init__(self, model_name: str):
        super().__init__()
        self.model_name = model_name
        base = AutoModel.from_pretrained(model_name)
        if not hasattr(base, 'vision_model'):
            raise ValueError(f'{model_name} does not expose .vision_model')
        self.vision_model = base.vision_model
        self.config = base.config

    @property
    def hidden_size(self):
        vc = getattr(self.config, 'vision_config', None)
        return getattr(vc, 'hidden_size', None) or getattr(self.config, 'hidden_size')

    def forward(self, pixel_values):
        out = self.vision_model(pixel_values=pixel_values)
        if hasattr(out, 'pooler_output') and out.pooler_output is not None:
            z = out.pooler_output
        else:
            z = out.last_hidden_state.mean(dim=1)
        return z


class MLPredictor(nn.Module):
    def __init__(self, dim: int, hidden_dim: int = 2048, layers: int = 2, dropout: float = 0.0):
        super().__init__()
        blocks = []
        in_dim = dim
        for _ in range(max(1, layers - 1)):
            blocks += [nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout)]
            in_dim = hidden_dim
        blocks += [nn.Linear(in_dim, dim)]
        self.net = nn.Sequential(*blocks)

    def forward(self, x):
        return self.net(x)
