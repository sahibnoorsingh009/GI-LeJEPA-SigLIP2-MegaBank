import torch
from torch import nn
from .siglip2_encoder import SigLIP2ImageEncoder


class SigLIP2Classifier(nn.Module):
    def __init__(self, model_name: str, num_classes: int, dropout: float = 0.2):
        super().__init__()
        self.encoder = SigLIP2ImageEncoder(model_name)
        dim = self.encoder.hidden_size
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(dropout), nn.Linear(dim, num_classes))

    def forward(self, pixel_values):
        z = self.encoder(pixel_values)
        return self.head(z)

    def load_lejepa_encoder(self, checkpoint_path: str, strict: bool = False):
        ckpt = torch.load(checkpoint_path, map_location='cpu')
        sd = ckpt.get('encoder', ckpt.get('model', ckpt))
        missing, unexpected = self.encoder.load_state_dict(sd, strict=strict)
        return missing, unexpected
