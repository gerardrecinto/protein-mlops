"""A small masked-residue language model. A toy stand-in for a protein language model."""
import math

import torch
from torch import nn

AA = "ACDEFGHIKLMNPQRSTVWY"
PAD, MASK = 20, 21
VOCAB = 22


def encode(seq):
    idx = {a: i for i, a in enumerate(AA)}
    return [idx[a] for a in seq]


class TinyProteinLM(nn.Module):
    def __init__(self, d=64, layers=2, heads=4, max_len=64):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, d)
        self.pos = nn.Embedding(max_len, d)
        block = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.2, batch_first=True,
                                           norm_first=True)
        self.enc = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.out = nn.Linear(d, 20)
        self.scale = math.sqrt(d)

    def forward(self, x):
        pos = torch.arange(x.shape[1], device=x.device)
        h = self.tok(x) * self.scale + self.pos(pos)
        h = self.enc(h, src_key_padding_mask=(x == PAD))
        return self.out(h)
