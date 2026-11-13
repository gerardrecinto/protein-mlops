"""Batch sampling. A batch depends only on (seed, step), never on earlier batches.

That makes resume exact: a run restored at step N draws the same batches as a
run that never stopped.
"""
import torch

from .model import MASK, PAD, encode

MASK_FRAC = 0.15


def sequences(records, split):
    return [torch.tensor(encode(r["seq"])) for r in records if r["split"] == split]


def make_batch(seqs, seed, step, batch_size, max_len):
    g = torch.Generator().manual_seed(seed * 1_000_003 + step)
    x = torch.full((batch_size, max_len), PAD, dtype=torch.long)
    for i in range(batch_size):
        s = seqs[int(torch.randint(len(seqs), (1,), generator=g))]
        start = int(torch.randint(max(1, len(s) - max_len + 1), (1,), generator=g))
        w = s[start:start + max_len]
        x[i, :len(w)] = w
    target = x.clone()
    real = x != PAD
    mask = (torch.rand(x.shape, generator=g) < MASK_FRAC) & real
    mask[:, 0] |= real[:, 0] & ~mask.any(dim=1)  # at least one masked residue per row
    x = x.masked_fill(mask, MASK)
    target = target.masked_fill(~mask, -100)
    return x, target
