"""Configuration for the TIGER pipeline.
"""
import os
from dataclasses import dataclass, field

import torch

# Default to the local repo layout.
# set this to '/content/drive/MyDrive/tiger_assignment' before importing anything.
PROJECT_DIR = os.environ.get(
    "TIGER_PROJECT_DIR",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..")),
)
DATA_DIR = os.path.join(PROJECT_DIR, "data")
EMB_DIR = os.path.join(PROJECT_DIR, "embeddings")
CKPT_DIR = os.path.join(PROJECT_DIR, "checkpoints")

REVIEWS_FILE = os.path.join(DATA_DIR, "reviews_Toys_and_Games_5.json.gz")
META_FILE = os.path.join(DATA_DIR, "meta_Toys_and_Games.json.gz")
EMB_FILE = os.path.join(EMB_DIR, "sentence_t5_embeddings.npz")
SEMID_FILE = os.path.join(EMB_DIR, "semantic_ids.npz")

for _d in (DATA_DIR, EMB_DIR, CKPT_DIR):
    os.makedirs(_d, exist_ok=True)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# Hyperparameter dataclasses
@dataclass
class DataConfig:
    min_count: int = 5
    max_seq_len: int = 20
    subset_users: int = None # Just for testing


@dataclass
class ContentConfig:
    model_name: str = "sentence-transformers/sentence-t5-base"
    batch_size: int = 32
    embedding_dim: int = 768


@dataclass
class RQVAEConfig:
    input_dim: int = 768
    encoder_hidden: tuple = (512, 256, 128)
    latent_dim: int = 32
    num_levels: int = 3
    codebook_size: int = 256
    commitment_beta: float = 0.25
    decay: float = 0.95        # EMA decay for codebook updates
    # Optimization
    lr: float = 1e-3
    weight_decay: float = 0.0
    batch_size: int = 1024
    num_epochs: int = 2000
    patience: int = 200


@dataclass
class TransformerConfig:
    d_model: int = 384
    n_heads: int = 6
    ffn_dim: int = 1024
    num_encoder_layers: int = 4
    num_decoder_layers: int = 4
    dropout: float = 0.1
    max_history_items: int = 20  # encoder sees up to this many items
    # Optimization
    lr: float = 5e-3
    weight_decay: float = 0.035
    betas: tuple = (0.9, 0.98)
    eps: float = 1e-6
    warmup_steps: int = 2000
    grad_clip: float = 1.0
    batch_size: int = 256
    eval_batch_size: int = 128
    num_epochs: int = 200
    patience: int = 10
    # Inference
    beam_size: int = 10


@dataclass
class Config:
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    content: ContentConfig = field(default_factory=ContentConfig)
    rqvae: RQVAEConfig = field(default_factory=RQVAEConfig)
    transformer: TransformerConfig = field(default_factory=TransformerConfig)
