"""Training loop for the TIGER seq2seq Transformer."""
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .eval_seq2seq import evaluate
from .transformer import (
    PAD_ID,
    TigerEvalDataset,
    TigerTrainDataset,
    TigerTransformer,
    collate_eval,
    collate_train,
)
from .utils import load_checkpoint, save_checkpoint, set_seed, warmup_inverse_sqrt


def _make_loaders(train_examples, val_examples, vocab, cfg, pin_memory, num_workers):
    train_ds = TigerTrainDataset(train_examples, vocab)
    val_ds = TigerEvalDataset(val_examples, vocab)
    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=False,
        num_workers=num_workers, pin_memory=pin_memory,
        collate_fn=lambda b: collate_train(b, vocab),
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.eval_batch_size, shuffle=False, drop_last=False,
        num_workers=num_workers, pin_memory=pin_memory,
        collate_fn=lambda b: collate_eval(b, vocab),
    )
    return train_loader, val_loader


def train_transformer(
    train_examples,
    val_examples,
    vocab,
    cfg,
    ckpt_dir,
    device="cuda",
    seed=42,
    log_every=100,
    resume=True,
    verbose=True,
    num_workers=0,
    eval_beam_size=None,
    eval_every=1,
):
    """Train and return (model loaded from best ckpt, list of epoch metric dicts)."""
    set_seed(seed)
    device = torch.device(device)
    pin_memory = device.type == "cuda"

    train_loader, val_loader = _make_loaders(
        train_examples, val_examples, vocab, cfg, pin_memory=pin_memory, num_workers=num_workers,
    )

    model = TigerTransformer(
        vocab=vocab,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        ffn_dim=cfg.ffn_dim,
        num_encoder_layers=cfg.num_encoder_layers,
        num_decoder_layers=cfg.num_decoder_layers,
        dropout=cfg.dropout,
        max_history_items=cfg.max_history_items,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        betas=cfg.betas,
        eps=cfg.eps,
    )
    scheduler = warmup_inverse_sqrt(optimizer, cfg.warmup_steps)

    last_path = os.path.join(ckpt_dir, "transformer_last.pt")
    best_path = os.path.join(ckpt_dir, "transformer_best.pt")
    os.makedirs(ckpt_dir, exist_ok=True)

    start_epoch = 0
    best_metric = -float("inf")
    if resume and os.path.exists(last_path):
        ckpt = load_checkpoint(last_path, model, optimizer, scheduler, map_location=device)
        start_epoch = ckpt["epoch"] + 1
        best_metric = ckpt.get("val_metric", -float("inf"))
        if verbose:
            print(f"  resumed from epoch {start_epoch}, best ndcg@10 = {best_metric:.4f}")

    beam_size = eval_beam_size if eval_beam_size is not None else cfg.beam_size
    epoch_history = []
    epochs_since_improved = 0
    global_step = 0

    for epoch in range(start_epoch, cfg.num_epochs):
        model.train()
        epoch_loss = 0.0
        epoch_steps = 0
        epoch_t0 = time.time()
        running_loss = 0.0
        running_steps = 0

        for batch in train_loader:
            src = batch["src"].to(device, non_blocking=True)
            src_pad = batch["src_key_padding"].to(device, non_blocking=True)
            dec_in = batch["decoder_input"].to(device, non_blocking=True)
            dec_tgt = batch["decoder_target"].to(device, non_blocking=True)

            logits = model(src, dec_in, src_pad)  # (B, L+1, V)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                dec_tgt.reshape(-1),
                ignore_index=PAD_ID,
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.grad_clip is not None and cfg.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            scheduler.step()

            epoch_loss += loss.item()
            epoch_steps += 1
            running_loss += loss.item()
            running_steps += 1
            global_step += 1

            if verbose and global_step % log_every == 0:
                lr = scheduler.get_last_lr()[0]
                avg = running_loss / max(1, running_steps)
                print(f"  step {global_step:6d}  loss={avg:.4f}  lr={lr:.2e}")
                running_loss = 0.0
                running_steps = 0

        epoch_metrics = {
            "epoch": epoch,
            "train_loss": epoch_loss / max(1, epoch_steps),
            "epoch_seconds": time.time() - epoch_t0,
        }

        if (epoch + 1) % eval_every == 0:
            val_metrics = evaluate(
                model, val_loader, vocab, device=device, beam_size=beam_size,
            )
            epoch_metrics.update({f"val_{k}": v for k, v in val_metrics.items()})
            primary = val_metrics["ndcg@10"]
        else:
            primary = -float("inf")

        epoch_history.append(epoch_metrics)
        save_checkpoint(last_path, model, optimizer, scheduler, epoch=epoch, step=global_step, val_metric=primary)

        if primary > best_metric:
            best_metric = primary
            epochs_since_improved = 0
            save_checkpoint(best_path, model, optimizer, scheduler, epoch=epoch, step=global_step, val_metric=primary)
        else:
            epochs_since_improved += 1

        if verbose:
            msg = (
                f"epoch {epoch:3d}  loss={epoch_metrics['train_loss']:.4f}  "
                f"sec={epoch_metrics['epoch_seconds']:.1f}"
            )
            if (epoch + 1) % eval_every == 0:
                msg += (
                    f"  ndcg@10={val_metrics['ndcg@10']:.4f}  recall@10={val_metrics['recall@10']:.4f}"
                    f"  ndcg@5={val_metrics['ndcg@5']:.4f}  recall@5={val_metrics['recall@5']:.4f}"
                    f"  inv={val_metrics['invalid_rate']:.3f}"
                )
            msg += f"  best={best_metric:.4f}  noimp={epochs_since_improved}"
            print(msg)

        if epochs_since_improved >= cfg.patience:
            if verbose:
                print(f"early stop at epoch {epoch} (patience={cfg.patience})")
            break

    if os.path.exists(best_path):
        load_checkpoint(best_path, model, map_location=device)

    return model, epoch_history
