import math
import torch
from torch import nn


class SIGRegLoss(nn.Module):
    """Sketched Isotropic Gaussian Regularization.

    Practical differentiable implementation: project batch embeddings onto random
    unit directions and match the empirical characteristic function of each 1D
    projection to a standard normal characteristic function exp(-t^2/2).
    """
    def __init__(self, num_directions=64, num_frequencies=16, min_freq=0.25, max_freq=5.0):
        super().__init__()
        self.num_directions = num_directions
        self.num_frequencies = num_frequencies
        self.min_freq = min_freq
        self.max_freq = max_freq

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z = z.float()
        b, d = z.shape
        # Centering stabilizes the test but still lets the loss penalize mean through projections.
        # Scale is not normalized away; target is N(0,1) per projection.
        dirs = torch.randn(self.num_directions, d, device=z.device, dtype=z.dtype)
        dirs = dirs / (dirs.norm(dim=1, keepdim=True) + 1e-8)
        proj = z @ dirs.t()  # [B, M]
        ts = torch.linspace(self.min_freq, self.max_freq, self.num_frequencies, device=z.device, dtype=z.dtype)
        u = proj.unsqueeze(-1) * ts.view(1, 1, -1)
        emp_real = torch.cos(u).mean(dim=0)
        emp_imag = torch.sin(u).mean(dim=0)
        target = torch.exp(-0.5 * ts.pow(2)).view(1, -1)
        loss = (emp_real - target).pow(2).mean() + emp_imag.pow(2).mean()
        return loss
