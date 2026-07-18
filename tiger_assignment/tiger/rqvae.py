"""Residual-Quantized VAE with EMA codebook updates + dead-code restart.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    def __init__(self, input_dim, hidden_dims, latent_dim):
        super().__init__()
        dims = [input_dim, *hidden_dims, latent_dim]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.ReLU())
        # LayerNorm instead of a final activation, keeps encoder output well-scaled so VQ distances are meaningful
        layers.append(nn.LayerNorm(latent_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Decoder(nn.Module):
    def __init__(self, latent_dim, hidden_dims, output_dim):
        super().__init__()
        dims = [latent_dim, *reversed(list(hidden_dims)), output_dim]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z)


class VectorQuantizer(nn.Module):
    """VQ layer with EMA codebook updates and dead-code restart."""

    def __init__(
        self,
        num_codes,
        dim,
        commitment_beta=0.25,
        decay=0.95,
        eps=1e-5,
    ):
        super().__init__()
        self.K = num_codes
        self.dim = dim
        self.beta = commitment_beta
        self.decay = decay
        self.eps = eps

        # all three are non-trainable buffers...EMA handles updates
        self.register_buffer("codebook", torch.zeros(num_codes, dim))
        self.register_buffer("ema_cluster_size", torch.zeros(num_codes))
        self.register_buffer("ema_embed_sum", torch.zeros(num_codes, dim))
        self.register_buffer("initialized", torch.zeros(1, dtype=torch.bool))

    def _init_codebook(self, z):
        """Seed codebook from a random subset of encoder outputs."""
        n = z.shape[0]
        if n >= self.K:
            idx = torch.randperm(n, device=z.device)[: self.K]
            init = z[idx].detach() + 0.001 * torch.randn(
                self.K, self.dim, device=z.device
            )
        else:
            repeat = (self.K // n) + 1
            z_rep = z.detach().repeat(repeat, 1)[: self.K]
            init = z_rep + 0.001 * torch.randn(self.K, self.dim, device=z.device)
        self.codebook.data.copy_(init)
        self.ema_embed_sum.data.copy_(init)
        self.ema_cluster_size.fill_(1.0)
        self.initialized.fill_(True)

    def _nearest(self, z):
        d = (
            z.pow(2).sum(1, keepdim=True)
            - 2 * z @ self.codebook.t()
            + self.codebook.pow(2).sum(1)
        )
        idx = d.argmin(dim=1)
        return self.codebook[idx], idx

    def forward(self, z):
        """Returns (quantized_STE, indices, commitment_loss).
        """
        if not self.initialized.item():
            self._init_codebook(z)

        e, idx = self._nearest(z)

        if self.training:
            one_hot = F.one_hot(idx, self.K).float()  # (B, K)

            # EMA cluster size
            new_cs = one_hot.sum(0)
            self.ema_cluster_size.mul_(self.decay).add_(new_cs, alpha=1 - self.decay)

            # EMA embed sum
            new_es = one_hot.t() @ z.detach()
            self.ema_embed_sum.mul_(self.decay).add_(new_es, alpha=1 - self.decay)

            # Laplacian-smoothed codebook update
            n = self.ema_cluster_size.sum()
            smoothed = (
                (self.ema_cluster_size + self.eps) / (n + self.K * self.eps) * n
            )
            self.codebook.data.copy_(self.ema_embed_sum / smoothed.unsqueeze(1))

            # Dead-code restart, reset unused entries to random inputs
            dead = self.ema_cluster_size < 1.0
            if dead.any():
                n_dead = int(dead.sum().item())
                ri = torch.randint(0, z.shape[0], (n_dead,), device=z.device)
                self.codebook.data[dead] = z[ri].detach() + 0.001 * torch.randn(
                    n_dead, self.dim, device=z.device
                )
                self.ema_cluster_size[dead] = 1.0

        # Only commitment loss flows to the encoder (cb_loss = 0 with EMA)
        commitment_loss = self.beta * F.mse_loss(z, e.detach())
        quantized = z + (e - z).detach()  # straight-through estimator
        return quantized, idx, commitment_loss


# Residual VQ
class ResidualVectorQuantizer(nn.Module):
    def __init__(
        self,
        num_levels,
        num_codes,
        dim,
        commitment_beta=0.25,
        decay=0.95,
    ):
        super().__init__()
        self.num_levels = num_levels
        self.layers = nn.ModuleList(
            [
                VectorQuantizer(num_codes, dim, commitment_beta, decay=decay)
                for _ in range(num_levels)
            ]
        )

    def forward(self, z):
        """Returns (sum_of_quantized, codes (L, B), total_commitment_loss)."""
        residual = z
        quantized_sum = torch.zeros_like(z)
        codes = []
        total_loss = z.new_zeros(())
        for layer in self.layers:
            q, idx, cm_loss = layer(residual)
            quantized_sum = quantized_sum + q
            residual = residual - q.detach()
            codes.append(idx)
            total_loss = total_loss + cm_loss
        return quantized_sum, torch.stack(codes, dim=0), total_loss


class RQVAE(nn.Module):
    def __init__(
        self,
        input_dim=768,
        hidden_dims=(256, 128),
        latent_dim=64,
        num_levels=3,
        codebook_size=256,
        commitment_beta=0.25,
        decay=0.95,
    ):
        super().__init__()
        self.encoder = Encoder(input_dim, hidden_dims, latent_dim)
        self.rvq = ResidualVectorQuantizer(
            num_levels, codebook_size, latent_dim, commitment_beta, decay
        )
        self.decoder = Decoder(latent_dim, hidden_dims, input_dim)
        self.num_levels = num_levels
        self.codebook_size = codebook_size

    def forward(self, x):
        z = self.encoder(x)
        zq, codes, vq_loss = self.rvq(z)
        x_hat = self.decoder(zq)
        recon = F.mse_loss(x_hat, x)
        return x_hat, codes, recon, vq_loss

    @torch.no_grad()
    def encode_to_codes(self, x):
        """Frozen inference — returns (L, B) code matrix."""
        self.eval()
        z = self.encoder(x)
        _, codes, _ = self.rvq(z)
        return codes
