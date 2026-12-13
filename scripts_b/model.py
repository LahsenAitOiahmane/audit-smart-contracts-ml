"""
scripts_b/model.py — Briques communes du Bi-LSTM (Personne B).

Aucune dépendance à un notebook : ce module est importé par l'entraînement,
la fusion hybride et la démo Streamlit.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

PAD_ID = 0
UNK_ID = 1


def build_vocab(token_lists, min_freq: int = 1) -> dict[str, int]:
    """Vocabulaire construit sur le train uniquement."""
    counter: Counter[str] = Counter()
    for tokens in token_lists:
        counter.update(tokens)
    vocab = {"<pad>": PAD_ID, "<unk>": UNK_ID}
    for token, freq in counter.most_common():
        if freq >= min_freq and token not in vocab:
            vocab[token] = len(vocab)
    return vocab


def encode_tokens(tokens, vocab: dict[str, int], max_len: int) -> list[int]:
    """Encode et échantillonne uniformément si la séquence dépasse max_len.

    L'échantillonnage uniforme conserve le début, la fin et la répartition
    globale des opcodes, contrairement à une troncature des seuls premiers
    tokens.
    """
    ids = [vocab.get(t, UNK_ID) for t in tokens]
    if len(ids) > max_len:
        idx = np.linspace(0, len(ids) - 1, max_len).round().astype(int)
        ids = [ids[i] for i in idx]
    return ids


class BiLSTMClassifier(nn.Module):
    """Bi-LSTM + pooling moyen/max + tête linéaire.

    `num_classes = 1` : sortie binaire (logit).
    `num_classes > 1` : sortie multi-label (logits indépendants).
    """

    def __init__(
        self,
        vocab_size: int,
        emb_dim: int = 64,
        hidden_size: int = 128,
        num_layers: int = 2,
        num_classes: int = 1,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_ID)
        self.lstm = nn.LSTM(
            input_size=emb_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 4, num_classes)
        self.num_classes = num_classes

    def _pool(self, out, mask):
        mean = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        maxv = out.masked_fill(~mask, -1e9).max(dim=1).values
        return torch.cat([mean, maxv], dim=1)

    def encode(self, x, lengths=None):
        if lengths is None:
            lengths = (x != PAD_ID).sum(dim=1)
        lengths = lengths.clamp(min=1).cpu()
        emb = self.embedding(x)
        packed = pack_padded_sequence(
            emb, lengths, batch_first=True, enforce_sorted=False
        )
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True)
        # pad_packed_sequence s'arrête à la longueur réellement présente dans
        # le batch ; le tenseur d'entrée peut avoir davantage de padding.
        mask = (x[:, : out.size(1)] != PAD_ID).unsqueeze(-1)
        return self.dropout(self._pool(out, mask))

    def forward(self, x, lengths=None):
        logits = self.fc(self.encode(x, lengths))
        return logits.squeeze(-1) if self.num_classes == 1 else logits
