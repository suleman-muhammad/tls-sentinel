from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

DEFAULT_HIDDEN_DIMS: tuple[int, ...] = (48, 24)
DEFAULT_BOTTLENECK_DIM = 8
DEFAULT_HUBER_BETA = 0.5


def _build_mlp_stack(dims: list[int], *, activate_last: bool) -> nn.Sequential:
    """Assemble linear layers interleaved with GELU activations for encoder/decoder stacks."""
    layers: list[nn.Module] = []
    last_idx = len(dims) - 2
    for idx in range(len(dims) - 1):
        layers.append(nn.Linear(dims[idx], dims[idx + 1]))
        if activate_last or idx < last_idx:
            layers.append(nn.GELU())
    return nn.Sequential(*layers)


class FlowAutoencoder(nn.Module):
    """Symmetric deep-funnel tabular autoencoder for unsupervised encrypted flow anomaly detection."""

    def __init__(
        self,
        input_dim: int = 64,
        hidden_dims: tuple[int, ...] = DEFAULT_HIDDEN_DIMS,
        bottleneck_dim: int = DEFAULT_BOTTLENECK_DIM,
    ) -> None:
        super().__init__()
        if input_dim <= 0 or bottleneck_dim <= 0:
            raise ValueError("input_dim and bottleneck_dim must be positive.")
        if any(d <= 0 for d in hidden_dims):
            raise ValueError("All hidden_dims must be positive.")

        self.input_dim = input_dim
        self.hidden_dims = tuple(hidden_dims)
        self.bottleneck_dim = bottleneck_dim

        enc_dims = [input_dim, *self.hidden_dims, bottleneck_dim]
        dec_dims = [bottleneck_dim, *reversed(self.hidden_dims), input_dim]

        self.encoder = _build_mlp_stack(enc_dims, activate_last=False)
        self.decoder = _build_mlp_stack(dec_dims, activate_last=False)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Project standardized input tensor `x` into the bottleneck latent space."""
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Reconstruct standardized input features from bottleneck representation `z`."""
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run full encoder-decoder reconstruction pass."""
        return self.decoder(self.encoder(x))

    def reconstruction_error(
        self,
        x: torch.Tensor,
        *,
        huber_beta: float = DEFAULT_HUBER_BETA,
    ) -> torch.Tensor:
        """Compute per-sample mean Huber (`SmoothL1`) reconstruction error across features."""
        recon = self.forward(x)
        elem_loss = F.smooth_l1_loss(recon, x, reduction="none", beta=huber_beta)
        return elem_loss.mean(dim=-1)
