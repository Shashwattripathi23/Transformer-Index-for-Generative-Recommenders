"""Encoder-decoder Transformer that operates over Semantic-ID tokens."""
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset


# Vocab
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
NUM_SPECIAL = 3


@dataclass
class Vocab:

    codebook_size: int           # K
    num_levels: int              # L (codebook levels only, not including suffix)
    max_collisions: int          # number of distinct collision suffix tokens we need
    n_items: int
    item_tokens: np.ndarray      # (n_items, L+1)

    @property
    def total_codebook_tokens(self):
        return self.num_levels * self.codebook_size + self.max_collisions

    @property
    def vocab_size(self):
        return NUM_SPECIAL + self.total_codebook_tokens

    @property
    def tokens_per_item(self):
        return self.num_levels + 1  # codebook tokens + suffix

    def level_range(self, position):
        if 0 <= position < self.num_levels:
            lo = NUM_SPECIAL + position * self.codebook_size
            hi = lo + self.codebook_size
        elif position == self.num_levels:
            lo = NUM_SPECIAL + self.num_levels * self.codebook_size
            hi = lo + self.max_collisions
        else:
            raise ValueError(f"position {position} out of range for L={self.num_levels}")
        return lo, hi

    def make_tuple_to_item(self):
        return {tuple(self.item_tokens[i].tolist()): i for i in range(self.n_items)}


def build_vocab(semantic_ids, codebook_size):
    """Returns a fully populated Vocab where each codebook-level and the collision suffix occupy disjoint token ranges."""
    n_items, tokens_per_item = semantic_ids.shape
    num_levels = tokens_per_item - 1
    max_collisions = int(semantic_ids[:, -1].max()) + 1

    offsets = np.array(
        [NUM_SPECIAL + l * codebook_size for l in range(num_levels)]
        + [NUM_SPECIAL + num_levels * codebook_size],
        dtype=np.int64,
    )
    item_tokens = semantic_ids.astype(np.int64) + offsets[None, :]
    return Vocab(
        codebook_size=codebook_size,
        num_levels=num_levels,
        max_collisions=max_collisions,
        n_items=n_items,
        item_tokens=item_tokens,
    )


# Datasets and collators
class TigerTrainDataset(Dataset):
    """Training dataset with random-window augmentation"""

    def __init__(self, examples, vocab, augment=True, min_history=1):
        self.examples = examples
        self.vocab = vocab
        self.augment = augment
        self.min_history = max(1, min_history)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        history, target = self.examples[idx]
        if self.augment and len(history) > self.min_history:
            # Random left-truncation: pick a new start uniformly so that remaining length is within [min_history, len(history)].
            new_len = np.random.randint(self.min_history, len(history) + 1)
            history = history[-new_len:]
        return history, target


class TigerEvalDataset(Dataset):
    """One example per user (history, target)."""

    def __init__(self, examples, vocab):
        self.examples = examples
        self.vocab = vocab

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        user_id, history, target = self.examples[idx]
        return user_id, history, target


def _history_to_tokens(history, vocab):
    """Flatten a history of item indices into a 1-D token array of length len(history) * (L+1)."""
    if not history:
        return np.array([], dtype=np.int64)
    return vocab.item_tokens[np.asarray(history, dtype=np.int64)].reshape(-1)


def _target_to_tokens(target, vocab):
    """Returns the (L+1,)-token Semantic ID for the target item."""
    return vocab.item_tokens[int(target)]


def collate_train(batch, vocab):
    """Pad encoder inputs to batch-max length; the decoder length is fixed at L+1 so we predict every Semantic-ID position with one CE term."""
    src_lists = [_history_to_tokens(h, vocab) for h, _ in batch]
    max_src = max(1, max(len(s) for s in src_lists))
    src = np.zeros((len(batch), max_src), dtype=np.int64)  # PAD_ID=0
    src_key_padding = np.ones((len(batch), max_src), dtype=bool)  # True = pad
    for i, s in enumerate(src_lists):
        src[i, : len(s)] = s
        src_key_padding[i, : len(s)] = False

    tgt_tokens = np.stack([_target_to_tokens(t, vocab) for _, t in batch], axis=0)
    # Decoder input: [BOS, t0, t1, ..., t_{L-1}]  (length L+1)
    # Decoder target: [t0, t1, ..., t_L]           (length L+1)
    bos_col = np.full((tgt_tokens.shape[0], 1), BOS_ID, dtype=np.int64)
    decoder_input = np.concatenate([bos_col, tgt_tokens[:, :-1]], axis=1)
    decoder_target = tgt_tokens

    return {
        "src": torch.from_numpy(src),
        "src_key_padding": torch.from_numpy(src_key_padding),
        "decoder_input": torch.from_numpy(decoder_input),
        "decoder_target": torch.from_numpy(decoder_target),
    }


def collate_eval(batch, vocab):
    user_ids = [u for u, _, _ in batch]
    histories = [(h, t) for _, h, t in batch]

    src_lists = [_history_to_tokens(h, vocab) for h, _ in histories]
    max_src = max(1, max(len(s) for s in src_lists))
    src = np.zeros((len(batch), max_src), dtype=np.int64)
    src_key_padding = np.ones((len(batch), max_src), dtype=bool)
    for i, s in enumerate(src_lists):
        src[i, : len(s)] = s
        src_key_padding[i, : len(s)] = False

    targets = np.array([t for _, _, t in batch], dtype=np.int64)
    return {
        "user_ids": user_ids,
        "src": torch.from_numpy(src),
        "src_key_padding": torch.from_numpy(src_key_padding),
        "target_items": torch.from_numpy(targets),
    }


# Model
class TigerTransformer(nn.Module):
    def __init__(
        self,
        vocab,
        d_model=384,
        n_heads=6,
        ffn_dim=1024,
        num_encoder_layers=4,
        num_decoder_layers=4,
        dropout=0.1,
        max_history_items=20,
    ):
        super().__init__()
        self.vocab = vocab
        self.d_model = d_model
        self.max_src_len = max_history_items * vocab.tokens_per_item
        self.max_tgt_len = vocab.tokens_per_item

        self.token_embedding = nn.Embedding(vocab.vocab_size, d_model, padding_idx=PAD_ID)
        self.src_pos_embedding = nn.Embedding(self.max_src_len, d_model)
        self.tgt_pos_embedding = nn.Embedding(self.max_tgt_len, d_model)
        self.dropout = nn.Dropout(dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=ffn_dim,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_encoder_layers, norm=nn.LayerNorm(d_model))

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=ffn_dim,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_decoder_layers, norm=nn.LayerNorm(d_model))

        self.output_proj = nn.Linear(d_model, vocab.vocab_size)
        self._init_weights()

        # Precompute the per-position validity mask used for invalid-token
        # masking at inference time. Shape: (L+1, vocab_size), True = valid.
        valid = torch.zeros(vocab.tokens_per_item, vocab.vocab_size, dtype=torch.bool)
        for p in range(vocab.tokens_per_item):
            lo, hi = vocab.level_range(p)
            valid[p, lo:hi] = True
        self.register_buffer("valid_token_mask", valid, persistent=False)

    def _init_weights(self):
        for module in [self.token_embedding, self.src_pos_embedding, self.tgt_pos_embedding]:
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.token_embedding.weight[PAD_ID])
        nn.init.normal_(self.output_proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.output_proj.bias)

    def _embed_src(self, src):
        L = src.size(1)
        if L > self.max_src_len:
            src = src[:, -self.max_src_len:]
            L = self.max_src_len
        positions = torch.arange(L, device=src.device).unsqueeze(0).expand_as(src)
        x = self.token_embedding(src) * math.sqrt(self.d_model)
        x = x + self.src_pos_embedding(positions)
        return self.dropout(x)

    def _embed_tgt(self, tgt):
        L = tgt.size(1)
        positions = torch.arange(L, device=tgt.device).unsqueeze(0).expand_as(tgt)
        x = self.token_embedding(tgt) * math.sqrt(self.d_model)
        x = x + self.tgt_pos_embedding(positions)
        return self.dropout(x)

    def encode(self, src, src_key_padding_mask):
        x = self._embed_src(src)
        # Encoder ignores padded positions but should not error on rows that are
        # fully padded - make sure each row has at least one non-padded token.
        return self.encoder(x, src_key_padding_mask=src_key_padding_mask)

    def forward(self, src, decoder_input, src_key_padding_mask):
        memory = self.encode(src, src_key_padding_mask)
        tgt_x = self._embed_tgt(decoder_input)
        causal = nn.Transformer.generate_square_subsequent_mask(
            decoder_input.size(1), device=decoder_input.device
        )
        out = self.decoder(
            tgt_x, memory,
            tgt_mask=causal,
            memory_key_padding_mask=src_key_padding_mask,
        )
        return self.output_proj(out)  # (B, L+1, vocab_size)

    # Beam search
    @torch.no_grad()
    def beam_search(self, src, src_key_padding_mask, beam_size):
        """Position-constrained beam search.
        """
        self.eval()
        device = src.device
        B = src.size(0)
        L_plus_1 = self.vocab.tokens_per_item

        memory = self.encode(src, src_key_padding_mask)  # (B, S, d)

        # Start with a single beam per batch containing just BOS.
        beam_tokens = torch.full((B, 1, 1), BOS_ID, dtype=torch.long, device=device)
        beam_scores = torch.zeros(B, 1, device=device)

        for step in range(L_plus_1):
            n_beams = beam_tokens.size(1)
            # Flatten (B, n_beams, step+1) -> (B*n_beams, step+1)
            flat_tokens = beam_tokens.reshape(B * n_beams, step + 1)
            flat_memory = memory.unsqueeze(1).expand(B, n_beams, *memory.shape[1:]).reshape(
                B * n_beams, *memory.shape[1:]
            )
            flat_mem_pad = src_key_padding_mask.unsqueeze(1).expand(
                B, n_beams, src_key_padding_mask.size(1)
            ).reshape(B * n_beams, src_key_padding_mask.size(1))

            tgt_x = self._embed_tgt(flat_tokens)
            causal = nn.Transformer.generate_square_subsequent_mask(
                flat_tokens.size(1), device=device
            )
            out = self.decoder(
                tgt_x, flat_memory,
                tgt_mask=causal,
                memory_key_padding_mask=flat_mem_pad,
            )
            logits = self.output_proj(out[:, -1, :])  # (B*n_beams, V)
            # Constrain to valid tokens for this decoding position.
            valid_mask = self.valid_token_mask[step]   # (V,)
            logits = logits.masked_fill(~valid_mask.unsqueeze(0), float("-inf"))
            log_probs = F.log_softmax(logits, dim=-1)  # (B*n_beams, V)
            log_probs = log_probs.view(B, n_beams, -1)  # (B, n_beams, V)

            # Add beam scores: (B, n_beams, V)
            total = beam_scores.unsqueeze(-1) + log_probs
            # On step 0 only the first (and only) beam is real, so we can flatten
            # straightforwardly.
            V = total.size(-1)
            flat = total.view(B, n_beams * V)
            top_scores, top_idx = flat.topk(beam_size, dim=-1)
            beam_idx = top_idx // V          # which previous beam each new candidate came from
            token_idx = top_idx % V          # the chosen token id

            # Gather previous tokens for these beams.
            prev = beam_tokens.gather(
                1, beam_idx.unsqueeze(-1).expand(B, beam_size, beam_tokens.size(-1))
            )                                                # (B, beam_size, step+1)
            beam_tokens = torch.cat([prev, token_idx.unsqueeze(-1)], dim=-1)
            beam_scores = top_scores

        # Drop the BOS column → return tokens of length L+1
        return beam_tokens[:, :, 1:], beam_scores

    @torch.no_grad()
    def predict_items(self, src, src_key_padding_mask, beam_size, tuple_to_item):
        """Beam-search and convert each beam to an item index using tuple_to_item"""
        beams, _ = self.beam_search(src, src_key_padding_mask, beam_size=beam_size)
        beams_np = beams.cpu().numpy()
        predictions = []
        invalid_counts = []
        for b in range(beams_np.shape[0]):
            seen = set()
            preds = []
            invalid = 0
            for k in range(beams_np.shape[1]):
                key = tuple(int(x) for x in beams_np[b, k])
                if key in tuple_to_item:
                    item = tuple_to_item[key]
                    if item not in seen:
                        preds.append(item)
                        seen.add(item)
                else:
                    invalid += 1
            predictions.append(preds)
            invalid_counts.append(invalid)
        return predictions, invalid_counts
