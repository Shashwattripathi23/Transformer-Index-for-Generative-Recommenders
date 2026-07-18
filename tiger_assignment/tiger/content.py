"""Content feature extraction: build text from metadata and embed with Sentence-T5."""
import os

import numpy as np
import pandas as pd


# Text construction
def build_content_text(row):
    """Concatenates title, categories, brand, price, and description into one sentence."""
    parts = []
    title = row.get("title")
    if isinstance(title, str) and title.strip():
        parts.append(f"Title: {title.strip()}")
    cats = row.get("categories")
    if isinstance(cats, list) and cats:
        flat = cats[0] if isinstance(cats[0], list) else cats
        flat = [str(c) for c in flat if isinstance(c, (str, int, float))]
        if flat:
            parts.append(f"Categories: {' > '.join(flat)}")
    brand = row.get("brand")
    if isinstance(brand, str) and brand.strip():
        parts.append(f"Brand: {brand.strip()}")
    price = row.get("price")
    if price is not None and not (isinstance(price, float) and np.isnan(price)):
        parts.append(f"Price: {price}")
    desc = row.get("description")
    if isinstance(desc, str) and desc.strip():
        parts.append(f"Description: {desc.strip()}")
    return " | ".join(parts) if parts else "Unknown item"


def build_content_table(meta, item2idx):
    """Keep only items in item2idx, add idx and content_text columns, fill missing items with a placeholder."""
    meta = meta.copy()
    if "asin" not in meta.columns:
        raise KeyError("metadata DataFrame must have an 'asin' column")
    meta = meta[meta["asin"].isin(item2idx.keys())].drop_duplicates(subset=["asin"])
    meta["idx"] = meta["asin"].map(item2idx).astype("int64")
    meta = meta.sort_values("idx").reset_index(drop=True)

    # Build text for items we have metadata for
    meta["content_text"] = meta.apply(build_content_text, axis=1)

    # Some items in the reviews file have no metadata row get a placeholder text so the embedding matrix stays aligned with item2idx
    have_idx = set(meta["idx"].tolist())
    missing = [(asin, idx) for asin, idx in item2idx.items() if idx not in have_idx]
    if missing:
        miss_df = pd.DataFrame({
            "asin": [a for a, _ in missing],
            "idx": [i for _, i in missing],
            "content_text": [f"Unknown item {a}" for a, _ in missing],
        })
        meta = pd.concat([meta[["asin", "idx", "content_text"]], miss_df], ignore_index=True)
        meta = meta.sort_values("idx").reset_index(drop=True)
    else:
        meta = meta[["asin", "idx", "content_text"]]

    assert (meta["idx"].values == np.arange(len(item2idx))).all(), (
        "content table is not aligned with item2idx after merging"
    )
    return meta


# Sentence-T5 encoding
def compute_or_load_embeddings(
    content_table,
    cache_path,
    model_name="sentence-transformers/sentence-t5-base",
    batch_size=32,
    device=None,
    normalize_embeddings=False,
):
    """Returns (asins, embeddings) in `idx` order"""
    cache_key = f"{model_name}|normalize={normalize_embeddings}"
    if os.path.exists(cache_path):
        cached = np.load(cache_path, allow_pickle=True)
        cached_key = str(cached.get("cache_key", cached.get("model_name", "")))
        if cached_key == cache_key and len(cached["asins"]) == len(content_table):
            print(f"Loading cached embeddings from {cache_path}")
            return cached["asins"], cached["embeddings"]
        else:
            print("Cache key mismatch, recomputing embeddings.")

    from sentence_transformers import SentenceTransformer
    import torch

    if device is None:
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    model = SentenceTransformer(model_name, device=device)
    texts = content_table["content_text"].tolist()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=normalize_embeddings,
    ).astype(np.float32)

    asins = content_table["asin"].to_numpy()
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    np.savez_compressed(
        cache_path, asins=asins, embeddings=embeddings, cache_key=np.array(cache_key)
    )
    print(f"Saved embeddings to {cache_path}  shape={embeddings.shape}")
    return asins, embeddings
