""" Data Preprocessing: Dataset loading, 5-core filtering, sequence construction, leave-one-out split.
"""
import ast
import gzip
import json

import pandas as pd


# Load data
def _read_jsonl_gz(path):
    records = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                records.append(ast.literal_eval(line))
    return records


def load_reviews(path):
    """Load the reviews file and normalise column names."""
    records = _read_jsonl_gz(path)
    df = pd.DataFrame(records)
    df = df.rename(
        columns={
            "reviewerID": "userId",
            "asin": "itemId",
            "overall": "rating",
            "unixReviewTime": "timestamp",
        }
    )
    keep = ["userId", "itemId", "rating", "timestamp"]
    df = df[keep].dropna(subset=["userId", "itemId", "timestamp"]).reset_index(drop=True)
    df["timestamp"] = df["timestamp"].astype("int64")
    return df


def load_metadata(path):
    """Load the item metadata file."""
    records = _read_jsonl_gz(path)
    return pd.DataFrame(records)


# 5-core filtering
def iterative_5core(reviews, min_count=5):
    """Drop users/items with fewer than min_count interactions, iteratively
    until the row count stops shrinking."""
    prev = -1
    df = reviews.copy()
    while len(df) != prev:
        prev = len(df)
        user_counts = df["userId"].value_counts()
        df = df[df["userId"].isin(user_counts[user_counts >= min_count].index)]
        item_counts = df["itemId"].value_counts()
        df = df[df["itemId"].isin(item_counts[item_counts >= min_count].index)]
    return df.reset_index(drop=True)


# Sequences and split
def build_id_maps(items):
    """Stable contiguous integer ids for items sorted alphabetically"""
    sorted_items = sorted(set(items))
    item2idx = {a: i for i, a in enumerate(sorted_items)}
    idx2item = {i: a for a, i in item2idx.items()}
    return item2idx, idx2item


def build_sequences(reviews, item2idx, max_len=20):
    """Per user: chronologically sorted list of item indices, left-truncated to
    the last max_len items"""
    # Sort once, group, drop duplicates
    df = reviews.copy()
    df["item_idx"] = df["itemId"].map(item2idx)
    df = df.dropna(subset=["item_idx"])
    df["item_idx"] = df["item_idx"].astype("int64")
    df = df.sort_values(["userId", "timestamp", "item_idx"], kind="mergesort")

    seqs = {}
    for user_id, group in df.groupby("userId", sort=False):
        items = group["item_idx"].tolist()
        # de-dup while preserving order (a user can review the same item twice)
        seen = set()
        deduped = []
        for it in items:
            if it not in seen:
                deduped.append(it)
                seen.add(it)
        if len(deduped) > max_len:
            deduped = deduped[-max_len:]
        seqs[user_id] = deduped
    return seqs


def leave_one_out_split(seqs):
    train = {}
    val = {}
    test = {}
    for user_id, seq in seqs.items():
        if len(seq) < 3:
            continue
        train[user_id] = seq[:-2]
        val[user_id] = seq[-2]
        test[user_id] = seq[-1]
    return train, val, test


def make_training_examples(train_seqs, max_history=20):
    """Expand each user's training sequence into (history, next_item) pairs by
    sliding the prediction target over every position i >= 1 in seq[:-2]."""
    examples = []
    for seq in train_seqs.values():
        for i in range(1, len(seq)):
            history = seq[max(0, i - max_history):i]
            target = seq[i]
            examples.append((history, target))
    return examples


def make_eval_examples(train_seqs, targets, max_history=20):
    examples = []
    for user_id, seq in train_seqs.items():
        if user_id not in targets:
            continue
        history = seq[-max_history:]
        if not history:
            continue
        examples.append((user_id, history, targets[user_id]))
    return examples


def make_test_examples(train_seqs, val_targets, test_targets, max_history=20):
    examples = []
    for user_id, seq in train_seqs.items():
        if user_id not in test_targets:
            continue
        full = seq + [val_targets[user_id]] if user_id in val_targets else list(seq)
        history = full[-max_history:]
        if not history:
            continue
        examples.append((user_id, history, test_targets[user_id]))
    return examples


def preprocess(reviews_path, min_count=5, max_seq_len=20, subset_users=None):
    """Preprocessing pipeline"""
    reviews = load_reviews(reviews_path)
    reviews = iterative_5core(reviews, min_count=min_count)
    if subset_users is not None:
        keep_users = reviews["userId"].drop_duplicates().head(subset_users)
        reviews = reviews[reviews["userId"].isin(keep_users)].reset_index(drop=True)
        # The subset can break 5-core; re-apply.
        reviews = iterative_5core(reviews, min_count=min_count)

    item2idx, idx2item = build_id_maps(reviews["itemId"].tolist())
    seqs = build_sequences(reviews, item2idx, max_len=max_seq_len)
    train_seqs, val_targets, test_targets = leave_one_out_split(seqs)

    return {
        "reviews": reviews,
        "item2idx": item2idx,
        "idx2item": idx2item,
        "n_users": len(train_seqs),
        "n_items": len(item2idx),
        "train_seqs": train_seqs,
        "val_targets": val_targets,
        "test_targets": test_targets,
    }
