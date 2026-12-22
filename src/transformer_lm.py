import torch
import torch.nn as nn

from einops import einsum

class Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int,
                 device: torch.device | None = None,
                 dtype: torch.dtype | None = None):
        super().__init__()
        self.w = nn.Parameter(
            torch.empty(out_features, in_features, dtype = dtype, device = device))
        std = (2 / (in_features + out_features)) ** 0.5
        nn.init.trunc_normal_(self.w, mean = 0, std = std, a = -3 * std, b = 3 * std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return einsum(self.w, x, "dout din, ... din -> ... dout")