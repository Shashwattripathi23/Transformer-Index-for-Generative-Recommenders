"""Beam-search-driven evaluation: Recall@K and NDCG@K with full-item ranking.
"""
import math

import torch


def recall_at_k(predictions, target, k):
    return 1.0 if target in predictions[:k] else 0.0


def ndcg_at_k(predictions, target, k):
    for rank, item in enumerate(predictions[:k], start=1):
        if item == target:
            return 1.0 / math.log2(rank + 1)
    return 0.0


@torch.no_grad()
def evaluate(
    model,
    loader,
    vocab,
    device,
    beam_size=10,
    k_list=(5, 10),
):
    model.eval()
    tuple_to_item = vocab.make_tuple_to_item()

    sums = {f"recall@{k}": 0.0 for k in k_list}
    sums.update({f"ndcg@{k}": 0.0 for k in k_list})
    n_examples = 0
    total_beams = 0
    invalid_beams = 0

    for batch in loader:
        src = batch["src"].to(device)
        src_key_padding = batch["src_key_padding"].to(device)
        targets = batch["target_items"].tolist()

        preds_list, invalid_counts = model.predict_items(
            src, src_key_padding, beam_size=beam_size, tuple_to_item=tuple_to_item,
        )
        total_beams += beam_size * len(preds_list)
        invalid_beams += sum(invalid_counts)

        for preds, target in zip(preds_list, targets):
            n_examples += 1
            for k in k_list:
                sums[f"recall@{k}"] += recall_at_k(preds, target, k)
                sums[f"ndcg@{k}"] += ndcg_at_k(preds, target, k)

    metrics = {key: (val / max(1, n_examples)) for key, val in sums.items()}
    metrics["invalid_rate"] = invalid_beams / max(1, total_beams)
    metrics["n_examples"] = n_examples
    return metrics
