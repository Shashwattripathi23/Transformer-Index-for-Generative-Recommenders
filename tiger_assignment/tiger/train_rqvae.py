"""Train the RQ-VAE on cached content embeddings, then extract Semantic IDs."""
import os
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .rqvae import RQVAE
from .utils import load_checkpoint, save_checkpoint, set_seed


def _codebook_usage(codes, codebook_size):
    stats = {}
    for l in range(codes.shape[0]):
        used = torch.unique(codes[l]).numel()
        stats[f"usage_l{l}"] = used / codebook_size
    return stats


def train_rqvae(
    embeddings,
    cfg,
    ckpt_dir,
    device="cuda",
    seed=42,
    log_every=10,
    resume=True,
    verbose=True,
):
    set_seed(seed)
    device = torch.device(device)
    embeddings_t = torch.from_numpy(np.asarray(embeddings, dtype=np.float32))

    dataset = TensorDataset(embeddings_t)
    loader = DataLoader(
        dataset, batch_size=cfg.batch_size, shuffle=True, drop_last=False,
        num_workers=0, pin_memory=(device.type == "cuda"),
    )

    model = RQVAE(
        input_dim=cfg.input_dim,
        hidden_dims=cfg.encoder_hidden,
        latent_dim=cfg.latent_dim,
        num_levels=cfg.num_levels,
        codebook_size=cfg.codebook_size,
        commitment_beta=cfg.commitment_beta,
        decay=cfg.decay,
    ).to(device)

    # EMA-based VQ initialises its codebook on the first forward pass
    # automatically,  no external k-means warmup needed.
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    last_path = os.path.join(ckpt_dir, "rqvae_last.pt")
    best_path = os.path.join(ckpt_dir, "rqvae_best.pt")
    os.makedirs(ckpt_dir, exist_ok=True)

    start_epoch = 0
    best_recon = float("inf")
    if resume and os.path.exists(last_path):
        ckpt = load_checkpoint(last_path, model, optimizer, map_location=device)
        start_epoch = ckpt["epoch"] + 1
        best_recon = -ckpt.get("val_metric", -float("inf"))
        if verbose:
            print(f"  resumed from epoch {start_epoch}, best_recon={best_recon:.6f}")

    epochs_since_improved = 0
    for epoch in range(start_epoch, cfg.num_epochs):
        model.train()
        recon_sum, cm_sum, n_batches = 0.0, 0.0, 0
        all_codes = []

        for (batch,) in loader:
            batch = batch.to(device, non_blocking=True)
            x_hat, codes, recon, vq_loss = model(batch)
            loss = recon + vq_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            recon_sum += recon.item()
            cm_sum += vq_loss.item()
            n_batches += 1
            all_codes.append(codes.detach().cpu())

        recon_mean = recon_sum / max(1, n_batches)
        improved = recon_mean < best_recon - 1e-7
        if improved:
            best_recon = recon_mean
            epochs_since_improved = 0
            save_checkpoint(best_path, model, optimizer, epoch=epoch, val_metric=-recon_mean)
        else:
            epochs_since_improved += 1
        save_checkpoint(last_path, model, optimizer, epoch=epoch, val_metric=-recon_mean)

        if verbose and epoch % log_every == 0:
            codes_cat = torch.cat(all_codes, dim=1)  # (L, N)
            usage = _codebook_usage(codes_cat, cfg.codebook_size)
            usage_str = " ".join(
                f"usage_l{l}={v:.2f}" for l, v in enumerate(usage.values())
            )
            print(
                f"epoch {epoch:4d}  recon={recon_mean:.5f}  cm={cm_sum/max(1,n_batches):.5f}"
                f"  {usage_str}  best={best_recon:.5f}  noimp={epochs_since_improved}"
            )

        if epochs_since_improved >= cfg.patience:
            if verbose:
                print(f"early stop at epoch {epoch} (patience={cfg.patience})")
            break

    load_checkpoint(best_path, model, map_location=device)
    return model


# Semantic-ID extraction + collision disambiguation
@torch.no_grad()
def extract_semantic_ids(model, embeddings, device="cuda", batch_size=2048):
    device = torch.device(device)
    model.eval().to(device)
    n = embeddings.shape[0]
    L = model.num_levels

    codes_all = np.empty((n, L), dtype=np.int64)
    embeddings_t = torch.from_numpy(np.asarray(embeddings, dtype=np.float32))
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        batch = embeddings_t[start:end].to(device)
        codes = model.encode_to_codes(batch)  # (L, B)
        codes_all[start:end] = codes.t().cpu().numpy()

    # Collision disambiguation
    suffix = np.zeros(n, dtype=np.int64)
    groups = defaultdict(int)
    for i in range(n):
        key = tuple(codes_all[i].tolist())
        suffix[i] = groups[key]
        groups[key] += 1

    semantic_ids = np.concatenate([codes_all, suffix[:, None]], axis=1)

    counts = np.array(list(groups.values()))
    stats = {
        "n_items": n,
        "n_unique_tuples": len(groups),
        "collision_rate": float((counts > 1).sum() / max(1, len(counts))),
        "items_in_collisions": int(counts[counts > 1].sum()),
        "max_collisions": int(counts.max()),
    }
    return semantic_ids, stats
